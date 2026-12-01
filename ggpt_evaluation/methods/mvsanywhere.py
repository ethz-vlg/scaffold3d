from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

from ggpt_evaluation.utils.geometry import closed_form_inverse_se3
from ggpt_evaluation.utils.mvsanywhere_official import get_shared_mvsanywhere_model

from .abstract import ModelRunner
from .common import _assert_batch_intrinsics_centered


class MvsAnywhereRunner(ModelRunner):
    _MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    _STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    def __init__(
            self,
            *,
            name: str,
            device: torch.device,
            prior_runner: ModelRunner | None = None,
            target_hw: tuple[int, int] | None = (480, 640),
            repo_root: str | Path | None = None,
            cache_dir: str | Path | None = None,
            num_refinement_steps: int = 1,
    ):
        self.name = str(name)
        self.device = torch.device(device)
        self.prior_runner = prior_runner
        self.target_hw = None if target_hw is None else (int(target_hw[0]), int(target_hw[1]))
        self.num_refinement_steps = int(num_refinement_steps)

        if repo_root is None:
            env_repo_root = os.environ.get("MVSANYWHERE_REPO_ROOT", "").strip()
            if env_repo_root:
                repo_root = Path(env_repo_root)
            else:
                sibling_repo_root = Path(__file__).resolve().parents[3] / "mvsanywhere"
                legacy_repo_root = Path(__file__).resolve().parents[2] / "third_party" / "mvsanywhere"
                repo_root = sibling_repo_root if sibling_repo_root.is_dir() else legacy_repo_root
        self.repo_root = Path(repo_root).resolve()
        if self.repo_root.is_dir() is False:
            raise FileNotFoundError(
                f"MVSAnywhere repo not found at {self.repo_root}. "
                "Set MVSANYWHERE_REPO_ROOT, pass repo_root explicitly, or place the repo at "
                "../mvsanywhere relative to this repo root."
            )

        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "mvsanywhere"
        self.cache_dir = Path(cache_dir).resolve()
        self._mvs_model = get_shared_mvsanywhere_model(
            repo_root=self.repo_root,
            cache_dir=self.cache_dir,
            device=self.device,
            dot_model=False,
        )

    @staticmethod
    def _build_k44(intrinsics: torch.Tensor) -> torch.Tensor:
        if intrinsics.ndim != 3 or intrinsics.shape[-2:] != (3, 3):
            raise ValueError(f"intrinsics must be [V,3,3], got {tuple(intrinsics.shape)}")
        out = torch.eye(4, dtype=intrinsics.dtype, device=intrinsics.device).unsqueeze(0).repeat(intrinsics.shape[0], 1, 1)
        out[:, :3, :3] = intrinsics
        return out

    @staticmethod
    def _scale_intrinsics_rows(intrinsics: torch.Tensor, src_h: int, src_w: int, dst_h: int, dst_w: int) -> torch.Tensor:
        sx = float(dst_w) / float(src_w)
        sy = float(dst_h) / float(src_h)
        out = intrinsics.clone()
        out[:, 0, :] *= sx
        out[:, 1, :] *= sy
        return out

    @staticmethod
    def _quantile_depth_range(depth_values: torch.Tensor) -> torch.Tensor:
        depth_values = depth_values.detach().float().reshape(-1)
        depth_values = depth_values[torch.isfinite(depth_values) & (depth_values > 1e-4)]
        # Thresholded GGPT-DLT ablations can leave only a small surviving support
        # set in camera space. For explicit depth windows we still only need a
        # coarse-but-sane quantile estimate, so keep the minimum aligned with the
        # outer support gate instead of hard-requiring a dense cloud here.
        if int(depth_values.numel()) < 8:
            raise ValueError(
                f"MVSAnywhere explicit depth range needs >=8 valid depths, got {int(depth_values.numel())}"
            )
        if int(depth_values.numel()) > 1_000_000:
            stride = max(1, int(math.ceil(int(depth_values.numel()) / 1_000_000)))
            depth_values = depth_values[::stride]
        near = torch.quantile(depth_values, 0.02)
        far = torch.quantile(depth_values, 0.98)
        near = torch.clamp(near * 0.75, min=1e-3)
        far = torch.clamp(far * 1.25, min=float(near) * 1.1)
        return torch.stack((near, far), dim=0)

    def _normalize_images(self, images: torch.Tensor) -> torch.Tensor:
        images = images.clamp(0.0, 1.0)
        mean = self._MEAN.to(images.device, dtype=images.dtype)
        std = self._STD.to(images.device, dtype=images.dtype)
        return (images - mean) / std

    @staticmethod
    def _unproject_depth_pixel_center(
            depth_map: torch.Tensor,
            extrinsics_cam: torch.Tensor,
            intrinsics_cam: torch.Tensor,
    ) -> torch.Tensor:
        if depth_map.ndim == 2:
            depth_map = depth_map.unsqueeze(0)
        if depth_map.ndim != 3:
            raise ValueError(f"depth_map must be [H,W] or [V,H,W], got {tuple(depth_map.shape)}")
        if extrinsics_cam.ndim != 3 or extrinsics_cam.shape[-2:] not in {(3, 4), (4, 4)}:
            raise ValueError(f"extrinsics_cam must be [V,3,4] or [V,4,4], got {tuple(extrinsics_cam.shape)}")
        if intrinsics_cam.ndim != 3 or intrinsics_cam.shape[-2:] != (3, 3):
            raise ValueError(f"intrinsics_cam must be [V,3,3], got {tuple(intrinsics_cam.shape)}")

        num_views, height, width = depth_map.shape
        if extrinsics_cam.shape[0] != num_views or intrinsics_cam.shape[0] != num_views:
            raise ValueError(
                "depth/extrinsics/intrinsics batch mismatch: "
                f"{tuple(depth_map.shape)} vs {tuple(extrinsics_cam.shape)} vs {tuple(intrinsics_cam.shape)}"
            )

        point_mask = depth_map > 1e-4
        u, v = torch.meshgrid(
            torch.arange(width, device=depth_map.device, dtype=depth_map.dtype) + 0.5,
            torch.arange(height, device=depth_map.device, dtype=depth_map.dtype) + 0.5,
            indexing="xy",
        )
        uv_h = torch.stack((u, v, torch.ones_like(u)), dim=-1).unsqueeze(0).expand(num_views, -1, -1, -1)
        k_inv = torch.linalg.inv(intrinsics_cam)
        ray_d = torch.einsum("vij,vhwj->vhwi", k_inv, uv_h)
        cam_pts = depth_map.unsqueeze(-1) * ray_d
        c2w = closed_form_inverse_se3(extrinsics_cam)
        world_pts = torch.einsum(
            "vij,vhwj->vhwi",
            c2w,
            torch.cat((cam_pts, torch.ones_like(depth_map.unsqueeze(-1))), dim=-1),
        )[..., :3]
        world_pts[~point_mask] = 0
        return world_pts

    def _camera_prediction(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor] | None:
        if self.prior_runner is None:
            return None
        return self.prior_runner.predict(batch)

    @staticmethod
    def _camera_inputs(
            batch: Dict[str, torch.Tensor],
            camera_pred: Dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if camera_pred is None:
            extrinsics = batch["extrinsics"].detach().cpu().float().contiguous()
            intrinsics = batch["intrinsics"].detach().cpu().float().contiguous()
        else:
            extrinsics = camera_pred["camera_extrinsics"].detach().cpu().float().contiguous()
            intrinsics = camera_pred["camera_intrinsics"].detach().cpu().float().contiguous()
        if extrinsics.ndim != 3 or extrinsics.shape[-2:] not in {(3, 4), (4, 4)}:
            raise ValueError(f"MVSAnywhere extrinsics must be [V,3,4] or [V,4,4], got {tuple(extrinsics.shape)}")
        if intrinsics.ndim != 3 or intrinsics.shape[-2:] != (3, 3):
            raise ValueError(f"MVSAnywhere intrinsics must be [V,3,3], got {tuple(intrinsics.shape)}")
        return extrinsics, intrinsics

    def _depth_ranges_eval(
            self,
            batch: Dict[str, torch.Tensor],
            *,
            extrinsics_w2c_eval: torch.Tensor,
            camera_pred: Dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        if camera_pred is None:
            gt_depths = batch["depths"].detach().cpu().float()
            if gt_depths.ndim != 3:
                raise ValueError(f"MVSAnywhere GT depths must be [V,H,W], got {tuple(gt_depths.shape)}")
            return torch.stack(
                [self._quantile_depth_range(gt_depths[v]) for v in range(int(gt_depths.shape[0]))],
                dim=0,
            )

        dlt_points = camera_pred.get("dlt_points")
        dlt_mask = camera_pred.get("dlt_mask")
        if dlt_points is None or dlt_mask is None:
            raise ValueError(
                "MVSAnywhere explicit depth range for predicted cameras requires GGPT DLT points and mask."
            )
        dlt_points = dlt_points.detach().cpu().float()
        dlt_mask = dlt_mask.detach().cpu().bool()
        if dlt_points.ndim != 4 or dlt_points.shape[-1] != 3:
            raise ValueError(f"MVSAnywhere GGPT DLT points must be [V,H,W,3], got {tuple(dlt_points.shape)}")
        if dlt_mask.ndim != 3 or dlt_mask.shape != dlt_points.shape[:3]:
            raise ValueError(
                f"MVSAnywhere GGPT DLT mask must match [V,H,W], got {tuple(dlt_mask.shape)} "
                f"for points {tuple(dlt_points.shape)}"
            )

        ranges = []
        for v in range(int(dlt_points.shape[0])):
            pts_world = dlt_points[v][dlt_mask[v]]
            pts_world = pts_world[torch.isfinite(pts_world).all(dim=1)]
            # Thresholded GGPT-DLT variants can legitimately leave only a small
            # but still usable support set in a view. We only need enough depth
            # samples to form a sane quantile window, not a dense cloud.
            if int(pts_world.shape[0]) < 8:
                # A view can have no GT-valid support even when the shared
                # scaffold contains useful geometry in other views. Estimate
                # its range from that same scene scaffold, without adding
                # observations or consulting unsupported ground-truth depth.
                pts_world = dlt_points[dlt_mask]
                pts_world = pts_world[torch.isfinite(pts_world).all(dim=1)]
                print(f"MVSAnywhere view {v}: depth-range fallback to shared scaffold")
                if int(pts_world.shape[0]) < 8:
                    raise ValueError("MVSAnywhere needs >=8 valid scaffold points to estimate depth ranges")
            cam = extrinsics_w2c_eval[v].detach().cpu().float()
            if cam.shape == (3, 4):
                pts_cam = (cam[:, :3] @ pts_world.T + cam[:, 3:4]).T
            else:
                pts_h = torch.cat((pts_world, torch.ones((pts_world.shape[0], 1), dtype=pts_world.dtype)), dim=1)
                pts_cam = (cam @ pts_h.T).T[:, :3]
            ranges.append(self._quantile_depth_range(pts_cam[:, 2]))
        return torch.stack(ranges, dim=0)

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        _assert_batch_intrinsics_centered(batch)
        images_eval = batch["images"].detach().cpu().float().permute(0, 3, 1, 2).contiguous()
        num_views, _c, eval_h, eval_w = images_eval.shape
        if num_views < 2:
            raise ValueError(f"MVSAnywhere requires at least 2 views, got {num_views}")

        camera_pred = self._camera_prediction(batch)
        extrinsics_w2c_eval, intrinsics_eval = self._camera_inputs(batch, camera_pred)
        extrinsics_c2w_eval = closed_form_inverse_se3(extrinsics_w2c_eval).detach().cpu().float().contiguous()
        # The official heuristic depth range can catastrophically over-scale
        # some reference views. Use explicit ranges from available geometry
        # instead of letting the model silently guess its own scale window.
        depth_ranges_eval = self._depth_ranges_eval(
            batch,
            extrinsics_w2c_eval=extrinsics_w2c_eval,
            camera_pred=camera_pred,
        )

        if self.target_hw is None:
            if (eval_h % 16) != 0 or (eval_w % 16) != 0:
                raise ValueError(
                    f"MVSAnywhere without resize requires eval image size divisible by 16, got {(eval_h, eval_w)}"
                )
            images_proc = images_eval
            intrinsics_proc = intrinsics_eval
        else:
            proc_h, proc_w = self.target_hw
            images_proc = F.interpolate(images_eval, size=(proc_h, proc_w), mode="bilinear", align_corners=False)
            intrinsics_proc = self._scale_intrinsics_rows(intrinsics_eval, eval_h, eval_w, proc_h, proc_w)
        intrinsics_proc_44 = self._build_k44(intrinsics_proc)

        pred_points = []
        pred_masks = []
        for ref_idx in range(num_views):
            src_indices = [i for i in range(num_views) if i != ref_idx]
            cur_image = self._normalize_images(images_proc[ref_idx: ref_idx + 1]).to(self.device)
            src_image = self._normalize_images(images_proc[src_indices]).unsqueeze(0).to(self.device)
            cur_pose = extrinsics_c2w_eval[ref_idx: ref_idx + 1].to(self.device)
            src_pose = extrinsics_c2w_eval[src_indices].unsqueeze(0).to(self.device)
            cur_intr = intrinsics_proc_44[ref_idx: ref_idx + 1].to(self.device)
            src_intr = intrinsics_proc_44[src_indices].unsqueeze(0).to(self.device)
            depth_range = depth_ranges_eval[ref_idx: ref_idx + 1].to(self.device)

            outputs = self._mvs_model(
                cur_image=cur_image,
                src_image=src_image,
                cur_pose=cur_pose,
                src_pose=src_pose,
                cur_intrinsics=cur_intr,
                src_intrinsics=src_intr,
                depth_range=depth_range,
                num_refinement_steps=self.num_refinement_steps,
            )
            depth_proc = outputs["depth_pred_s0_b1hw"][0, 0].detach().float()
            if depth_proc.ndim != 2:
                raise AssertionError(f"MVSAnywhere depth must be [H,W], got {tuple(depth_proc.shape)}")
            if depth_proc.shape != (eval_h, eval_w):
                depth_eval = F.interpolate(
                    depth_proc.unsqueeze(0).unsqueeze(0),
                    size=(eval_h, eval_w),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
            else:
                depth_eval = depth_proc
            points_eval = self._unproject_depth_pixel_center(
                depth_eval.unsqueeze(0),
                extrinsics_w2c_eval[ref_idx: ref_idx + 1].to(self.device),
                intrinsics_eval[ref_idx: ref_idx + 1].to(self.device),
            )[0].detach().cpu().float()
            mask_eval = torch.isfinite(depth_eval).cpu() & (depth_eval.cpu() > 1e-4) & torch.isfinite(points_eval).all(dim=-1)
            points_eval[~mask_eval] = 0
            pred_points.append(points_eval)
            pred_masks.append(mask_eval)

        return {
            "points": torch.stack(pred_points, dim=0),
            "mask": torch.stack(pred_masks, dim=0),
            "camera_extrinsics": extrinsics_w2c_eval,
            "camera_intrinsics": intrinsics_eval,
        }

    def close(self) -> None:
        if self.prior_runner is not None:
            self.prior_runner.close()

#!/usr/bin/env python3
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from croco.utils.misc import get_rank
from dust3r.utils.camera_intrinsics import (
    assert_centered_principal_point,
    normalize_centered_intrinsics_to_opencv,
)
from dust3r.utils.image import rgb
from ggpt_evaluation.utils.ggptsfm_cache import build_dlt_cache, build_sparse_cache


class _RecordDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_dir: Path, records: List[Dict[str, Any]]):
        self.manifest_dir = manifest_dir
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        rec = self.records[idx]
        sample_path = self.manifest_dir / rec["sample_path"]
        sample = torch.load(sample_path, map_location="cpu", weights_only=False)
        return rec, sample


def _collate_one(batch: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return batch[0]


def _load_index(index_path: Path) -> List[Dict[str, Any]]:
    records = []
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _resolve_shard(
    index_path: Path,
    shards_dir: Optional[Path],
    shard_id: int,
    shard_path: Optional[Path],
) -> Tuple[Path, List[Dict[str, Any]], int]:
    if shard_path is None:
        if shards_dir is None:
            return index_path, _load_index(index_path), -1
        if shard_id < 0:
            raise ValueError("Provide --shard_id when using --shards_dir.")
        shard_path = shards_dir / f"shard_{shard_id:05d}.jsonl"
    records = _load_index(shard_path)
    shard_idx = shard_id
    if shard_idx < 0 and shard_path.name.startswith("shard_"):
        try:
            shard_idx = int(shard_path.stem.split("_")[1])
        except Exception:
            shard_idx = -1
    return shard_path, records, shard_idx


def _assert_landscape_hw(true_h: int, true_w: int, *, context: str) -> None:
    if true_w < true_h:
        raise AssertionError(f"{context} expects landscape input, got true_hw={(true_h, true_w)}")


def _assert_landscape_true_shapes(true_shapes: torch.Tensor, *, context: str) -> None:
    if true_shapes.ndim != 2 or true_shapes.shape[1] != 2:
        raise AssertionError(f"{context} bad true_shapes shape: {tuple(true_shapes.shape)}")
    portrait = true_shapes[:, 1] < true_shapes[:, 0]
    if bool(portrait.any()):
        bad = true_shapes[portrait].detach().cpu().tolist()
        raise AssertionError(f"{context} expects landscape true_shapes, got portrait entries: {bad}")


def _assert_uniform_true_shapes(
        true_shapes: torch.Tensor,
        images: torch.Tensor,
        *,
        context: str,
) -> None:
    _assert_landscape_true_shapes(true_shapes, context=context)
    if images.ndim != 4:
        raise AssertionError(f"{context} bad images shape: {tuple(images.shape)}")
    image_hw = torch.as_tensor(
        [[int(images.shape[1]), int(images.shape[2])]] * int(images.shape[0]),
        dtype=torch.int64,
        device=true_shapes.device,
    )
    if bool((true_shapes != image_hw).any()):
        raise AssertionError(
            f"{context} expects true_shapes to match batch image shape exactly, "
            f"got true_shapes={true_shapes.detach().cpu().tolist()} image_hw={tuple(images.shape[1:3])}"
        )


def _target_14_multiple(h: int, w: int) -> Tuple[int, int]:
    return ((int(h) + 13) // 14) * 14, ((int(w) + 13) // 14) * 14


def _is_no_ba_tracks_error(exc: BaseException) -> bool:
    return str(exc).startswith("No BA tracks selected after score/cycle filtering; ")


def _skip_sample(
    *,
    sample_id: str,
    out_paths: Dict[str, Path],
    reason: str,
    pbar: tqdm,
) -> None:
    for out_path in out_paths.values():
        out_path.unlink(missing_ok=True)
    if get_rank() == 0:
        print(f"[skip] GGPT-SfM {reason} for {sample_id}")
    pbar.update(1)


def _atomic_torch_save(obj: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.tmp.",
        suffix=".pt",
        dir=str(out_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _resize_rgb_hw_last_lanczos(x: torch.Tensor, dst_h: int, dst_w: int) -> torch.Tensor:
    if x.ndim != 4 or x.shape[-1] != 3:
        raise AssertionError(f"_resize_rgb_hw_last_lanczos expects (V,H,W,3), got {tuple(x.shape)}")
    if not torch.isfinite(x).all():
        raise AssertionError("_resize_rgb_hw_last_lanczos got non-finite RGB input")
    x_min = float(x.min().item())
    x_max = float(x.max().item())
    if x_min < 0.0 or x_max > 1.0:
        raise AssertionError(
            f"_resize_rgb_hw_last_lanczos expects RGB input in [0,1], got [{x_min:.6f}, {x_max:.6f}]"
        )
    src_device = x.device
    arr = x.detach().cpu().numpy().astype(np.float32, copy=False)
    out = []
    for img in arr:
        out.append(np.clip(cv2.resize(img, (int(dst_w), int(dst_h)), interpolation=cv2.INTER_LANCZOS4), 0.0, 1.0))
    out_t = torch.from_numpy(np.stack(out, axis=0)).to(device=src_device, dtype=x.dtype)
    return out_t.contiguous()


def _resize_intrinsics(
    intrinsics: torch.Tensor,
    src_h: int,
    src_w: int,
    dst_h: int,
    dst_w: int,
) -> torch.Tensor:
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    out = intrinsics.clone()
    out[:, 0, :] = out[:, 0, :] * sx
    out[:, 1, :] = out[:, 1, :] * sy
    out[:, 0, 2] = out[:, 0, 2] + 0.5 * (sx - 1.0)
    out[:, 1, 2] = out[:, 1, 2] + 0.5 * (sy - 1.0)
    return out


def _sample_to_batch(sample: Dict[str, Any]) -> Dict[str, Any]:
    views = sample["views"]
    images = []
    intrinsics = []
    extrinsics = []
    true_shapes = []
    for view_idx, view in enumerate(views):
        img = torch.from_numpy(np.asarray(rgb(view["img"]), dtype=np.float32))
        if img.ndim != 3 or img.shape[-1] != 3:
            raise AssertionError(f"bad image shape for view={view_idx}: {tuple(img.shape)}")
        true_shape = torch.as_tensor(view["true_shape"]).to(dtype=torch.int64).reshape(-1)
        if true_shape.numel() != 2:
            raise AssertionError(f"bad true_shape for view={view_idx}: {tuple(true_shape.shape)}")
        true_h = int(true_shape[0].item())
        true_w = int(true_shape[1].item())
        _assert_landscape_hw(true_h, true_w, context=f"precompute_ggptsfm sample[{view_idx}]")
        if tuple(img.shape[:2]) != (true_h, true_w):
            raise AssertionError(
                f"image shape/true_shape mismatch for view={view_idx}: "
                f"img_hw={tuple(img.shape[:2])} true_hw={(true_h, true_w)}"
            )
        K = torch.as_tensor(view["camera_intrinsics"]).float()
        if K.ndim == 3 and K.shape[0] == 1:
            K = K[0]
        if K.shape != (3, 3):
            raise AssertionError(f"bad intrinsics shape for view={view_idx}: {tuple(K.shape)}")
        cam2world = torch.as_tensor(view["camera_pose"]).float()
        if cam2world.ndim == 3 and cam2world.shape[0] == 1:
            cam2world = cam2world[0]
        if cam2world.shape != (4, 4):
            raise AssertionError(f"bad camera_pose shape for view={view_idx}: {tuple(cam2world.shape)}")
        images.append(img.contiguous())
        intrinsics.append(K.contiguous())
        extrinsics.append(torch.linalg.inv(cam2world).float())
        true_shapes.append(torch.tensor([true_h, true_w], dtype=torch.int64))
    return {
        "images": torch.stack(images, dim=0).contiguous(),
        "intrinsics": torch.stack(intrinsics, dim=0).contiguous(),
        "extrinsics": torch.stack(extrinsics, dim=0).contiguous(),
        "true_shapes": torch.stack(true_shapes, dim=0).contiguous(),
    }


def _load_ggpt_sfm_modules(
        repo_root: Path,
        device: torch.device,
        feedforward_model: str,
        match_models: List[str],
        *,
        known_intrinsics: bool,
        camera_type: str,
):
    repo_root_str = str(repo_root)
    vggt_root_str = str(repo_root / "vggt")
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    if vggt_root_str not in sys.path:
        sys.path.insert(0, vggt_root_str)

    from omegaconf import OmegaConf
    from feedforward import FeedForward_Model
    from matching import init_match_models
    from sfm.sfm_func import run_sfm

    if str(feedforward_model) != "vggt-point":
        raise AssertionError(
            f"Only feedforward_model='vggt-point' is supported in GGPT-SfM precompute, got {feedforward_model!r}"
        )

    torch.set_float32_matmul_precision("highest")
    cfg_sfm = OmegaConf.load(str(repo_root / "configs" / "benchmark_sfm.yaml"))
    cfg_sfm.feedforward_config.model = str(feedforward_model)
    cfg_sfm.match_config.models = list(match_models)
    cfg_sfm.match_config.save_vis = False
    cfg_sfm.common_config.save_vis = False
    cfg_sfm.common_config.save_outputs = False
    cfg_sfm.common_config.run_sfm = True
    cfg_sfm.ba_config.camera_type = str(camera_type)
    # Train/precompute uses per-view cameras; the eval path may opt into shared cameras explicitly.
    cfg_sfm.ba_config.shared_camera = False
    cfg_sfm.ba_config.calibrated = bool(known_intrinsics)

    ff_model = FeedForward_Model(cfg_sfm.feedforward_config).to(device).eval()
    matcher = init_match_models(cfg_sfm.match_config.models, device=device)
    return cfg_sfm, ff_model, matcher, run_sfm


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute GGPT-SfM sparse and dense-DLT caches from manifest samples.")
    parser.add_argument("--manifest_dir", required=True)
    parser.add_argument("--index", default=None)
    parser.add_argument("--shards_dir", default=None)
    parser.add_argument("--shard_id", type=int, default=-1)
    parser.add_argument("--shard_path", default=None)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--feedforward_model", default="vggt-point")
    parser.add_argument("--match_models", default="romav2-base")
    parser.add_argument("--camera_type", default="PINHOLE", choices=["PINHOLE", "SIMPLE_PINHOLE"])
    parser.add_argument("--variants", default="sparse,dlt")
    parser.add_argument("--known_intrinsics", action="store_true")
    parser.add_argument("--sparse_cache_subdir", default=None)
    parser.add_argument("--dlt_cache_subdir", default=None)
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir)
    index_path = Path(args.index) if args.index else (manifest_dir / "index.jsonl")
    shard_path = Path(args.shard_path) if args.shard_path else None
    shards_dir = Path(args.shards_dir) if args.shards_dir else None
    shard_path, records, shard_idx = _resolve_shard(index_path, shards_dir, int(args.shard_id), shard_path)

    out_root = Path(args.out_root)
    shard_name = f"shard_{shard_idx:05d}" if shard_idx >= 0 else "shard_all"
    variants = [v.strip() for v in str(args.variants).split(",") if v.strip()]
    allowed_variants = {"sparse", "dlt"}
    if not variants or any(v not in allowed_variants for v in variants):
        raise AssertionError(f"--variants must be subset of {sorted(allowed_variants)}, got {variants}")
    known_intrinsics = bool(args.known_intrinsics)
    sparse_cache_subdir = (
        str(args.sparse_cache_subdir)
        if args.sparse_cache_subdir is not None
        else ("ggptsfm_sparse_known_intr" if known_intrinsics else "ggptsfm_sparse")
    )
    dlt_cache_subdir = (
        str(args.dlt_cache_subdir)
        if args.dlt_cache_subdir is not None
        else ("ggptsfm_dlt_known_intr" if known_intrinsics else "ggptsfm_dlt")
    )

    out_dirs: Dict[str, Path] = {}
    if "sparse" in variants:
        out_dirs["sparse"] = out_root / shard_name / sparse_cache_subdir
        out_dirs["sparse"].mkdir(parents=True, exist_ok=True)
    if "dlt" in variants:
        out_dirs["dlt"] = out_root / shard_name / dlt_cache_subdir
        out_dirs["dlt"].mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type != "cuda":
        raise AssertionError(f"precompute_ggptsfm requires CUDA, got device={device}")
    if torch.cuda.is_available() is False:
        raise AssertionError("precompute_ggptsfm requires CUDA, but torch.cuda.is_available() is False")
    repo_root = Path(__file__).resolve().parents[2] / "third_party" / "GGPT"
    cfg_sfm, ff_model, match_models, run_sfm = _load_ggpt_sfm_modules(
        repo_root=repo_root,
        device=device,
        feedforward_model=str(args.feedforward_model),
        match_models=[m.strip() for m in str(args.match_models).split(",") if m.strip()],
        known_intrinsics=known_intrinsics,
        camera_type=str(args.camera_type),
    )

    start = int(args.start)
    end = int(args.end) if args.end else len(records)
    dataset = _RecordDataset(manifest_dir, records[start:end])
    torch.multiprocessing.set_sharing_strategy("file_system")
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        drop_last=False,
        collate_fn=_collate_one,
        persistent_workers=int(args.num_workers) > 0,
        prefetch_factor=2 if int(args.num_workers) > 0 else None,
    )

    processed = 0
    skipped_existing = 0
    skipped_no_ba_tracks = 0
    skipped_no_dlt_points = 0
    failed = 0
    pbar = tqdm(total=len(dataset), desc="precompute_ggptsfm", unit="sample", disable=get_rank() != 0)
    for rec, sample in loader:
        sample_id = str(sample["id_str"])
        out_paths = {name: out_dir / f"{sample_id}.pt" for name, out_dir in out_dirs.items()}
        if args.skip_existing and all(path.exists() for path in out_paths.values()):
            skipped_existing += 1
            pbar.update(1)
            continue
        try:
            batch = _sample_to_batch(sample)
            true_shapes_cpu = batch["true_shapes"].detach().cpu()
            _assert_uniform_true_shapes(true_shapes_cpu, batch["images"], context="precompute_ggptsfm._sample_to_batch")

            images_eval = batch["images"].float()
            gt_intr_eval = batch["intrinsics"].float()
            assert_centered_principal_point(
                gt_intr_eval,
                int(images_eval.shape[1]),
                int(images_eval.shape[2]),
                tol_px=1e-3,
                name="precompute_ggptsfm gt_intr_eval",
            )
            gt_extr4 = batch["extrinsics"].to(device).float()
            gt_extr34 = gt_extr4[:, :3, :]
            eval_h = int(images_eval.shape[1])
            eval_w = int(images_eval.shape[2])
            model_h, model_w = _target_14_multiple(eval_h, eval_w)
            internal_resize = (model_h != eval_h) or (model_w != eval_w)
            if internal_resize:
                images_model = _resize_rgb_hw_last_lanczos(images_eval, model_h, model_w)
                gt_intr_model = _resize_intrinsics(gt_intr_eval, eval_h, eval_w, model_h, model_w)
            else:
                images_model = images_eval
                gt_intr_model = gt_intr_eval
            assert_centered_principal_point(
                gt_intr_model,
                model_h,
                model_w,
                tol_px=1e-3,
                name="precompute_ggptsfm gt_intr_model",
            )

            images_model = images_model.to(device)
            gt_intr_model = gt_intr_model.to(device)
            gt_sfm = {
                "intrinsics": gt_intr_model,
                "extrinsics": gt_extr34,
            }
            with torch.no_grad():
                ff_outputs = ff_model(
                    images=images_model,
                    preprocessed=True,
                    gt_dict=gt_sfm,
                )
                t0 = time.time()
                try:
                    sfm_outputs = run_sfm(
                        images=images_model,
                        ff_outputs=ff_outputs,
                        match_models=match_models,
                        cfg=cfg_sfm,
                        gt=gt_sfm,
                        output_dir=None,
                    )
                except AssertionError as exc:
                    if _is_no_ba_tracks_error(exc):
                        skipped_no_ba_tracks += 1
                        _skip_sample(
                            sample_id=sample_id,
                            out_paths=out_paths,
                            reason=f"no BA tracks: {exc}",
                            pbar=pbar,
                        )
                        continue
                    raise AssertionError(f"GGPT-SfM failed for sample_id={sample_id}: {exc}") from exc
            elapsed_sec = float(time.time() - t0)

            if bool(sfm_outputs.get("camera_success", False)) is False:
                raise AssertionError(f"GGPT-SfM camera solve failed for sample_id={sample_id}")
            cam_extr = sfm_outputs["extrinsics"].detach().cpu().float()
            cam_intr_model = normalize_centered_intrinsics_to_opencv(
                sfm_outputs["intrinsics"].detach().cpu().float(),
                model_h,
                model_w,
            )
            assert_centered_principal_point(
                cam_intr_model,
                model_h,
                model_w,
                tol_px=1e-3,
                name="precompute_ggptsfm cam_intr_model",
            )
            if internal_resize:
                cam_intr_eval = _resize_intrinsics(cam_intr_model, model_h, model_w, eval_h, eval_w)
            else:
                cam_intr_eval = cam_intr_model
            assert_centered_principal_point(
                cam_intr_eval,
                eval_h,
                eval_w,
                tol_px=1e-3,
                name="precompute_ggptsfm cam_intr_eval",
            )

            dlt_points = sfm_outputs.get("points")
            dlt_mask = sfm_outputs.get("point_masks")
            dlt_scores = sfm_outputs.get("point_scores")
            dlt_score_variants = sfm_outputs.get("point_score_variants")
            dlt_points_missing = dlt_points is None
            dlt_mask_missing = dlt_mask is None
            dlt_scores_missing = dlt_scores is None
            if dlt_points_missing != dlt_mask_missing:
                raise AssertionError(
                    "GGPT-SfM returned inconsistent DLT outputs: "
                    f"points_missing={dlt_points_missing}, point_masks_missing={dlt_mask_missing}"
                )
            if dlt_points_missing != dlt_scores_missing:
                raise AssertionError(
                    "GGPT-SfM returned inconsistent DLT score outputs: "
                    f"points_missing={dlt_points_missing}, point_scores_missing={dlt_scores_missing}"
                )
            dlt_points_success = not dlt_points_missing
            if dlt_points_success:
                if dlt_score_variants is None:
                    raise AssertionError(
                        f"GGPT-SfM dense score variants missing for sample_id={sample_id}"
                    )
                dlt_points = dlt_points.detach().cpu().float()
                dlt_mask = dlt_mask.detach().cpu().bool()
                dlt_scores = dlt_scores.detach().cpu().float()
            elif "dlt" in out_dirs:
                skipped_no_dlt_points += 1
                _skip_sample(
                    sample_id=sample_id,
                    out_paths=out_paths,
                    reason="no valid DLT points",
                    pbar=pbar,
                )
                continue

            sparse_world = sfm_outputs.get("sfm_points_world")
            sparse_score = sfm_outputs.get("sfm_points_score")
            sparse_score_variants = sfm_outputs.get("sfm_points_score_variants")
            if sparse_world is None or sparse_score is None or sparse_score_variants is None:
                raise AssertionError(f"GGPT-SfM sparse outputs missing for sample_id={sample_id}")

            blobs: Dict[str, Dict[str, Any]] = {}
            if "sparse" in out_dirs:
                blobs["sparse"] = {
                    "id": sample["id"],
                    "id_str": sample_id,
                    "ggpt_feedforward_model": str(args.feedforward_model),
                    "ggpt_match_models": [m.strip() for m in str(args.match_models).split(",") if m.strip()],
                    "ggpt_known_intrinsics": known_intrinsics,
                    "proj2d_coord_frame": "original_view",
                    "camera_intrinsics_frame": "original_view",
                    "ggpt_ba_calibrated": bool(cfg_sfm.ba_config.calibrated),
                    "ggpt_ba_shared_camera": bool(cfg_sfm.ba_config.shared_camera),
                    "ggpt_ba_camera_type": str(cfg_sfm.ba_config.camera_type),
                    "ggpt_dlt_points_success": bool(dlt_points_success),
                    "ggpt_score_default_key": "reproj_inv1p",
                    "sfm_cache": build_sparse_cache(
                        sfm_points_world=sparse_world,
                        sfm_points_score=sparse_score,
                        score_default_key="reproj_inv1p",
                        extrinsics=cam_extr,
                        intrinsics=cam_intr_eval,
                        true_shapes=true_shapes_cpu,
                        score_variants=sparse_score_variants,
                    ),
                    "elapsed_sec": elapsed_sec,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            if "dlt" in out_dirs:
                if not dlt_points_success:
                    raise AssertionError(f"GGPT-SfM dense DLT outputs missing for sample_id={sample_id}")
                blobs["dlt"] = {
                    "id": sample["id"],
                    "id_str": sample_id,
                    "ggpt_feedforward_model": str(args.feedforward_model),
                    "ggpt_match_models": [m.strip() for m in str(args.match_models).split(",") if m.strip()],
                    "ggpt_known_intrinsics": known_intrinsics,
                    "proj2d_coord_frame": "original_view",
                    "camera_intrinsics_frame": "original_view",
                    "ggpt_ba_calibrated": bool(cfg_sfm.ba_config.calibrated),
                    "ggpt_ba_shared_camera": bool(cfg_sfm.ba_config.shared_camera),
                    "ggpt_ba_camera_type": str(cfg_sfm.ba_config.camera_type),
                    "ggpt_dlt_points_success": True,
                    "ggpt_score_default_key": "reproj_inv1p",
                    "sfm_cache": build_dlt_cache(
                        dlt_points=dlt_points,
                        dlt_mask=dlt_mask,
                        dlt_scores=dlt_scores,
                        score_default_key="reproj_inv1p",
                        extrinsics=cam_extr,
                        intrinsics=cam_intr_eval,
                        true_shapes=true_shapes_cpu,
                        score_variants=dlt_score_variants,
                    ),
                    "elapsed_sec": elapsed_sec,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }

            for name, out_path in out_paths.items():
                if out_path.exists() and get_rank() == 0:
                    print(f"[warn] overwriting ggptsfm cache: {out_path}")
                _atomic_torch_save(blobs[name], out_path)
            processed += 1
        except Exception as exc:
            failed += 1
            if not args.continue_on_error:
                raise
            if get_rank() == 0:
                print(f"[warn] GGPT-SfM precompute failed for {sample_id}: {type(exc).__name__}: {exc}")
        pbar.update(1)
    pbar.close()

    if get_rank() == 0:
        print(
            f"Saved GGPT-SfM caches to {[str(p) for p in out_dirs.values()]} "
            f"(processed={processed}, skipped_existing={skipped_existing}, "
            f"skipped_no_ba_tracks={skipped_no_ba_tracks}, "
            f"skipped_no_dlt_points={skipped_no_dlt_points}, failed={failed})"
        )


if __name__ == "__main__":
    main()

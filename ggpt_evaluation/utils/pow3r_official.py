from __future__ import annotations

import os
import sys
import urllib.request
import importlib
import hashlib
from functools import lru_cache
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import torch

POW3R_CKPT_URL = (
    "https://download.europe.naverlabs.com/ComputerVision/Pow3R/"
    "Pow3R_ViTLarge_BaseDecoder_512_linear.pth"
)
POW3R_CKPT_FILENAME = "Pow3R_ViTLarge_BaseDecoder_512_linear.pth"
POW3R_CKPT_SHA256 = "b766fbf81873a579b8d633d3b1bb30580fa55d8ecf906759d868b6aec8cd624f"
POW3R_CKPT_CACHE_PATH = Path.home() / ".cache" / "pow3r" / "checkpoints" / POW3R_CKPT_FILENAME

_SHARED_POW3R_MODEL_BY_KEY: Dict[Tuple[str, str, str, bool], torch.nn.Module] = {}


def _named_module_snapshot(prefixes: tuple[str, ...]) -> Dict[str, object]:
    snapshot: Dict[str, object] = {}
    for name, module in sys.modules.items():
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            snapshot[name] = module
    return snapshot


def _drop_named_modules(prefixes: tuple[str, ...]) -> None:
    for name in list(sys.modules.keys()):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            sys.modules.pop(name, None)


def _resolve_pow3r_repo_root(repo_root: str | Path) -> Path:
    root = Path(repo_root).resolve()
    pow3r_root = root.parent / "pow3r"
    if pow3r_root.is_dir() is False:
        raise FileNotFoundError(
            f"Official Pow3R repo not found at {pow3r_root}. "
            "Clone https://github.com/naver/pow3r there."
        )
    if (pow3r_root / "pow3r").is_dir() is False:
        raise FileNotFoundError(f"Pow3R Python package missing under {pow3r_root / 'pow3r'}.")
    dust3r_repo = pow3r_root / "dust3r"
    if (dust3r_repo / "dust3r").is_dir() is False:
        raise FileNotFoundError(
            f"Pow3R expects {dust3r_repo} to point at a DUSt3R repo root "
            f"(so {dust3r_repo / 'dust3r'} exists)."
        )
    return pow3r_root


def _import_pow3r_module(repo_root: str | Path, module_name: str):
    pow3r_root = _resolve_pow3r_repo_root(repo_root)
    upstream_dust3r_root = pow3r_root / "dust3r"

    original_sys_path = list(sys.path)
    original_modules = _named_module_snapshot(("dust3r", "croco"))

    # Pow3R depends on its own upstream dust3r/croco subtree. Import it under a
    # temporarily isolated module view so the rest of this repo can keep using
    # mvtracker's dust3r/croco modules.
    _drop_named_modules(("pow3r", "dust3r", "croco"))
    for path_str in reversed((str(pow3r_root), str(upstream_dust3r_root))):
        try:
            sys.path.remove(path_str)
        except ValueError:
            pass
        sys.path.insert(0, path_str)
    try:
        return importlib.import_module(module_name)
    finally:
        _drop_named_modules(("dust3r", "croco"))
        sys.modules.update(original_modules)
        sys.path[:] = original_sys_path


def _import_pow3r_model_module(repo_root: str | Path):
    return _import_pow3r_module(repo_root, "pow3r.model.model")


def _import_pow3r_inference_module(repo_root: str | Path):
    return _import_pow3r_module(repo_root, "pow3r.model.inference")


@lru_cache(maxsize=4)
def _verified_checkpoint(path: Path, size: int, mtime_ns: int, ctime_ns: int) -> Path:
    # Include file status in the cache key so replacing a cached artifact triggers verification.
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != POW3R_CKPT_SHA256:
        raise ValueError(f"Pow3R checkpoint does not match the paper baseline: {path}")
    return path


def get_pow3r_checkpoint_path() -> Path:
    ckpt_path = POW3R_CKPT_CACHE_PATH
    if ckpt_path.is_file():
        st = ckpt_path.stat()
        return _verified_checkpoint(ckpt_path, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    # Concurrent evaluation jobs may share a previously empty model cache.
    with NamedTemporaryFile(dir=ckpt_path.parent, suffix=".tmp", delete=False) as temp:
        tmp_path = Path(temp.name)
    print(f"[pow3r] downloading checkpoint to {ckpt_path}")
    try:
        urllib.request.urlretrieve(POW3R_CKPT_URL, str(tmp_path))
        st = tmp_path.stat()
        _verified_checkpoint(tmp_path, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        os.replace(tmp_path, ckpt_path)
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
    return ckpt_path


class Pow3RPairAdapter(torch.nn.Module):
    def __init__(
            self,
            base_model: torch.nn.Module,
            *,
            add_intrinsics: Callable[[dict, Any], None],
            add_depth: Callable[[dict, Any], None],
            add_relpose: Callable[[dict, Any, Any], None],
            fix_pts3d_in_other_view: Callable[..., None],
            desc_dim: int = 1,
            reconcile_eval_pts3d_in_other_view: bool = True,
    ):
        super().__init__()
        self.base_model = base_model
        self._add_intrinsics = add_intrinsics
        self._add_depth = add_depth
        self._add_relpose = add_relpose
        self._fix_pts3d_in_other_view = fix_pts3d_in_other_view
        self.desc_dim = int(desc_dim)
        self.reconcile_eval_pts3d_in_other_view = bool(reconcile_eval_pts3d_in_other_view)
        if self.desc_dim < 1:
            raise ValueError(f"desc_dim must be >= 1, got {desc_dim}")

    def _prepare_view_priors(self, view1: dict, view2: dict) -> None:
        if "camera_intrinsics" in view1 and "known_rays" not in view1:
            self._add_intrinsics(view1, view1["camera_intrinsics"])
        if "camera_intrinsics" in view2 and "known_rays" not in view2:
            self._add_intrinsics(view2, view2["camera_intrinsics"])
        if "depthmap" in view1 and "known_depth" not in view1:
            self._add_depth(view1, view1["depthmap"])
        if "depthmap" in view2 and "known_depth" not in view2:
            self._add_depth(view2, view2["depthmap"])
        if "camera_pose" in view1 and "camera_pose" in view2:
            if "known_pose" not in view1:
                self._add_relpose(view1, cam2_to_world=view2["camera_pose"], cam1_to_world=view1["camera_pose"])
            if "known_pose" not in view2:
                self._add_relpose(view2, cam2_to_world=view2["camera_pose"], cam1_to_world=view1["camera_pose"])

    @staticmethod
    def _maybe_force_gt_rays(view1: dict, view2: dict, pred1: dict, pred2: dict) -> None:
        if not bool(view1.get("_pow3r_force_gt_rays", False)):
            return
        if "known_rays" not in view1 or "known_rays" not in view2:
            raise AssertionError("Pow3R GT-ray forcing requires known_rays on both views.")
        pred1["pts3d"] = view1["known_rays"].permute(0, 2, 3, 1) * pred1["pts3d"][..., 2:3]
        pred2["pts3d2"] = view2["known_rays"].permute(0, 2, 3, 1) * pred2["pts3d2"][..., 2:3]

    @staticmethod
    def _fix_pts3d_without_cameras(pred2: dict) -> None:
        import roma

        pts22 = pred2["pts3d2"]
        conf22 = pred2["conf2"]
        pts21 = pred2["pts3d_in_other_view"]
        conf21 = pred2["conf"]
        B = int(pts21.shape[0])
        R, T, s = roma.rigid_points_registration(
            pts22.reshape(B, -1, 3),
            pts21.reshape(B, -1, 3),
            weights=(conf21 * conf22).sqrt().reshape(B, -1),
            compute_scaling=True,
        )
        fixed = (
            s.reshape(B, 1, 1)
            * (pts22.reshape(B, -1, 3) @ R.permute(0, 2, 1))
            + T.reshape(B, 1, 3)
        )
        pred2["pts3d_in_other_view"] = fixed.view(pts21.shape)

    @staticmethod
    def _finite_batch_rows(x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1:
            raise AssertionError(f"expected batched tensor, got shape {tuple(x.shape)}.")
        return torch.isfinite(x).flatten(1).all(dim=1)

    def _fix_pts3d_with_cameras_or_degenerate_fallback(
            self,
            pred1: dict,
            pred2: dict,
            *,
            K2: torch.Tensor | None,
            cam1: torch.Tensor,
            cam2: torch.Tensor,
    ) -> None:
        if not torch.isfinite(cam1).all() or not torch.isfinite(cam2).all():
            raise AssertionError("Pow3R point reconciliation received non-finite camera poses.")
        if cam1.shape != cam2.shape or cam1.ndim != 3 or cam1.shape[1:] != (4, 4):
            raise AssertionError(
                f"Pow3R point reconciliation expected camera poses [B,4,4], "
                f"got cam1={tuple(cam1.shape)} cam2={tuple(cam2.shape)}."
            )

        pred2_nocam = dict(pred2)
        self._fix_pts3d_without_cameras(pred2_nocam)
        nocam_finite = self._finite_batch_rows(pred2_nocam["pts3d_in_other_view"])

        center_dist = (cam1[:, :3, 3] - cam2[:, :3, 3]).norm(dim=-1)
        degenerate = center_dist <= 1e-8
        if bool(degenerate.any().item()):
            # Official camera-based reconciliation estimates a scene scale from
            # relative translation. Identical-camera pairs have zero baseline, so
            # that closed-form scale is undefined; use Pow3R's camera-free
            # registration path only for those rows.
            if bool((~degenerate).any().item()):
                self._fix_pts3d_in_other_view([pred1, pred2], K2=K2, cam1=cam1, cam2=cam2)
                pred2["pts3d_in_other_view"][degenerate] = pred2_nocam["pts3d_in_other_view"][degenerate]
            else:
                pred2["pts3d_in_other_view"] = pred2_nocam["pts3d_in_other_view"]
        else:
            self._fix_pts3d_in_other_view([pred1, pred2], K2=K2, cam1=cam1, cam2=cam2)

        finite = self._finite_batch_rows(pred2["pts3d_in_other_view"])
        if bool((~finite).any().item()):
            # The camera-based closed-form scale can be undefined for individual
            # rows even when the baseline is non-zero. Keep the official
            # camera-free registration as a row-local fallback instead of
            # silently fabricating values or dropping the sample.
            fallback_rows = (~finite) & nocam_finite
            if bool(fallback_rows.any().item()):
                pred2["pts3d_in_other_view"][fallback_rows] = pred2_nocam["pts3d_in_other_view"][fallback_rows]
                finite = self._finite_batch_rows(pred2["pts3d_in_other_view"])
        if not bool(finite.all().item()):
            bad_rows = torch.nonzero(~finite, as_tuple=False).flatten().tolist()
            raise AssertionError(
                "Pow3R point reconciliation produced non-finite pts3d_in_other_view "
                f"after camera-free fallback for rows={bad_rows}."
            )

    def forward(self, view1, view2):
        view1 = dict(view1)
        view2 = dict(view2)
        if "instance" not in view1 or "instance" not in view2:
            batch_size = int(view1["img"].shape[0])
            view1.setdefault("instance", [f"pow3r_view1_{idx}" for idx in range(batch_size)])
            view2.setdefault("instance", [f"pow3r_view2_{idx}" for idx in range(batch_size)])
        self._prepare_view_priors(view1, view2)
        pred1, pred2 = self.base_model(view1, view2)
        pred1 = dict(pred1)
        pred2 = dict(pred2)
        self._maybe_force_gt_rays(view1, view2, pred1, pred2)

        if self.training or not self.reconcile_eval_pts3d_in_other_view:
            # Trained H17 Pow3R adapters supervise the raw cross-view branch.
            # Rewriting it only at eval time changes the model contract and can
            # turn the second-view feed-forward prediction into an unrelated blob.
            shape1 = tuple(pred1["pts3d"].shape[:-1])
            shape2 = tuple(pred2["pts3d_in_other_view"].shape[:-1])
            pred1.setdefault("desc", pred1["pts3d"].new_zeros((*shape1, self.desc_dim)))
            pred1.setdefault("desc_conf", pred1["conf"].new_ones(shape1))
            pred2.setdefault("desc", pred2["pts3d_in_other_view"].new_zeros((*shape2, self.desc_dim)))
            pred2.setdefault("desc_conf", pred2["conf"].new_ones(shape2))
            return pred1, pred2

        # Pow3R's official inference path reconciles the cross-view pointmap against the
        # self-view prediction before any downstream geometry stage consumes it. DGA
        # expects that contract too; feeding the raw unreconciled branch causes visible
        # surface tearing on harder OOD scenes.
        cam1 = view1.get("camera_pose")
        cam2 = view2.get("camera_pose")
        if cam1 is None and cam2 is None:
            self._fix_pts3d_without_cameras(pred2)
        elif cam1 is None or cam2 is None:
            raise AssertionError("Pow3R point reconciliation requires either both camera poses or neither.")
        else:
            self._fix_pts3d_with_cameras_or_degenerate_fallback(
                pred1,
                pred2,
                K2=view2.get("camera_intrinsics"),
                cam1=cam1,
                cam2=cam2,
            )

        shape1 = tuple(pred1["pts3d"].shape[:-1])
        shape2 = tuple(pred2["pts3d_in_other_view"].shape[:-1])
        pred1.setdefault("desc", pred1["pts3d"].new_zeros((*shape1, self.desc_dim)))
        pred1.setdefault("desc_conf", pred1["conf"].new_ones(shape1))
        pred2.setdefault("desc", pred2["pts3d_in_other_view"].new_zeros((*shape2, self.desc_dim)))
        pred2.setdefault("desc_conf", pred2["conf"].new_ones(shape2))
        return pred1, pred2


class Pow3RDecoderConditionFusion(torch.nn.Module):
    """Official Pow3R with a sparse condition added to decoder image tokens.

    The wrapped Pow3R model still consumes official camera priors: intrinsics are
    encoded as `known_rays` in the encoder, and relative poses are encoded as
    `known_pose` in the decoder. This wrapper only moves the sparse scaffold
    condition from Pow3R's encoder-depth path to decoder-side token fusion.
    """

    def __init__(
            self,
            net: torch.nn.Module,
            *,
            patch_embed_cls: type[torch.nn.Module],
            mlp_cls: type[torch.nn.Module],
            block_idx: int,
            condition_key: str,
            in_chans: int,
    ):
        super().__init__()
        self.net = net
        self.block_idx = int(block_idx)
        self.condition_key = str(condition_key)
        if not (0 <= self.block_idx < len(self.net.dec_blocks)):
            raise ValueError(
                f"decoder condition fusion block_idx={self.block_idx} is outside "
                f"the Pow3R decoder range [0,{len(self.net.dec_blocks) - 1}]."
            )
        patch_size = int(self.net.patch_embed.patch_size[0])
        self.pointmap_patch_embed = patch_embed_cls(
            self.net.patch_embed.img_size,
            patch_size,
            int(in_chans),
            int(self.net.dec_embed_dim),
        )
        self.pointmap_embed = mlp_cls(
            int(self.net.dec_embed_dim),
            4 * int(self.net.dec_embed_dim),
            int(self.net.dec_embed_dim),
        )

    @staticmethod
    def _assert_same_token_positions(name: str, pos_a: torch.Tensor, pos_b: torch.Tensor) -> None:
        if pos_a.shape != pos_b.shape or not torch.equal(pos_a, pos_b):
            raise AssertionError(
                f"{name} token positions do not match image token positions: "
                f"{tuple(pos_a.shape)} vs {tuple(pos_b.shape)}."
            )

    def _encode_pointmap(self, pointmap: torch.Tensor | None, true_shape: torch.Tensor):
        if pointmap is None:
            return None, None
        feats, pos = self.pointmap_patch_embed(pointmap, true_shape=true_shape)
        return self.pointmap_embed(feats), pos

    def _add_pointmap_tokens(self, tokens: torch.Tensor, pointmap_tokens: torch.Tensor | None) -> torch.Tensor:
        if pointmap_tokens is None:
            return tokens
        if self.net.dec_num_cls > 0:
            cls_tokens = tokens[:, :self.net.dec_num_cls]
            image_tokens = tokens[:, self.net.dec_num_cls:]
            if image_tokens.shape != pointmap_tokens.shape:
                raise AssertionError(
                    "Pow3R decoder sparse condition shape mismatch after CLS split: "
                    f"image={tuple(image_tokens.shape)} condition={tuple(pointmap_tokens.shape)}."
                )
            return torch.cat((cls_tokens, image_tokens + pointmap_tokens.to(dtype=image_tokens.dtype)), dim=1)
        if tokens.shape != pointmap_tokens.shape:
            raise AssertionError(
                "Pow3R decoder sparse condition shape mismatch: "
                f"tokens={tuple(tokens.shape)} condition={tuple(pointmap_tokens.shape)}."
            )
        return tokens + pointmap_tokens.to(dtype=tokens.dtype)

    def _decoder_with_pointmap(
            self,
            f1,
            pos1,
            f2,
            pos2,
            *,
            pointmap1=None,
            pointmap2=None,
            true_shape1=None,
            true_shape2=None,
            relpose1=None,
            relpose2=None,
    ):
        final_output = [(f1, f2)]

        f1 = self.net.decoder_embed(f1)
        f2 = self.net.decoder_embed(f2)

        if relpose1 is not None:
            pose_emb1 = self.net.pose_embed(relpose1[:, :3].flatten(1)).unsqueeze(1)
            if self.net.mode.startswith("embed"):
                if self.net.dec_cls:
                    cls1 = self.net.cls_token1[None, None].expand(len(f1), 1, -1).clone() + pose_emb1
                else:
                    f1 = f1 + pose_emb1
            else:
                cls1 = self.net.cls_token1[None, None].expand(len(f1), 1, -1).clone() if self.net.dec_cls else None
        else:
            pose_emb1 = None
            cls1 = self.net.cls_token1[None, None].expand(len(f1), 1, -1).clone() if self.net.dec_cls else None

        if relpose2 is not None:
            pose_emb2 = self.net.pose_embed(relpose2[:, :3].flatten(1)).unsqueeze(1)
            if self.net.mode.startswith("embed"):
                if self.net.dec_cls:
                    cls2 = self.net.cls_token2[None, None].expand(len(f2), 1, -1).clone() + pose_emb2
                else:
                    f2 = f2 + pose_emb2
            else:
                cls2 = self.net.cls_token2[None, None].expand(len(f2), 1, -1).clone() if self.net.dec_cls else None
        else:
            pose_emb2 = None
            cls2 = self.net.cls_token2[None, None].expand(len(f2), 1, -1).clone() if self.net.dec_cls else None

        if self.net.dec_cls:
            # Use the same helper semantics as official Pow3R: CLS has position -1
            # and pointmap fusion applies only to the image-token suffix.
            f1 = torch.cat((cls1, f1), dim=1)
            f2 = torch.cat((cls2, f2), dim=1)
            pos1 = torch.cat((-pos1.new_ones(len(f1), 1, 2), pos1), dim=1)
            pos2 = torch.cat((-pos2.new_ones(len(f2), 1, 2), pos2), dim=1)

        f1 = self.net.dec1_pre_ln(f1)
        f2 = self.net.dec2_pre_ln(f2)

        pointmap_tokens1, pointmap_pos1 = self._encode_pointmap(pointmap1, true_shape1)
        pointmap_tokens2, pointmap_pos2 = self._encode_pointmap(pointmap2, true_shape2)
        if pointmap_pos1 is not None:
            self._assert_same_token_positions(
                "Pow3R decoder pointmap view1",
                pos1[:, self.net.dec_num_cls:],
                pointmap_pos1,
            )
        if pointmap_pos2 is not None:
            self._assert_same_token_positions(
                "Pow3R decoder pointmap view2",
                pos2[:, self.net.dec_num_cls:],
                pointmap_pos2,
            )

        final_output.append((f1, f2))
        for blk_idx, (blk1, blk2) in enumerate(zip(self.net.dec_blocks, self.net.dec_blocks2)):
            if blk_idx == self.block_idx:
                f1 = self._add_pointmap_tokens(f1, pointmap_tokens1)
                f2 = self._add_pointmap_tokens(f2, pointmap_tokens2)
                final_output[-1] = (f1, f2)

            f1, _ = blk1(*final_output[-1][::+1], pos1, pos2, relpose=pose_emb1, num_cls=self.net.dec_num_cls)
            f2, _ = blk2(*final_output[-1][::-1], pos2, pos1, relpose=pose_emb2, num_cls=self.net.dec_num_cls)
            final_output.append((f1, f2))

        del final_output[1]
        if self.net.dec_cls:
            final_output[1:] = [(lhs[:, 1:], rhs[:, 1:]) for lhs, rhs in final_output[1:]]
        final_output[-1] = tuple(map(self.net.dec_norm, final_output[-1]))
        return zip(*final_output)

    def forward(self, view1, view2):
        (shape1, shape2), (feat1, feat2), (pos1, pos2) = self.net.encode_symmetrized(view1, view2)
        dec1, dec2 = self._decoder_with_pointmap(
            feat1,
            pos1,
            feat2,
            pos2,
            pointmap1=view1.get(self.condition_key),
            pointmap2=view2.get(self.condition_key),
            true_shape1=shape1,
            true_shape2=shape2,
            relpose1=view1.get("known_pose"),
            relpose2=view2.get("known_pose"),
        )
        with torch.amp.autocast("cuda", enabled=False):
            res1 = self.net._downstream_head(1, [tok.float() for tok in dec1], shape1)
            res2 = self.net._downstream_head(2, [tok.float() for tok in dec2], shape2)
        res2["pts3d_in_other_view"] = res2.pop("pts3d")
        return res1, res2


def _instantiate_pow3r_release_model(
        repo_root: str | Path,
) -> tuple[torch.nn.Module, Any, Path, Any]:
    pow3r_model_module = _import_pow3r_model_module(repo_root)
    ckpt_path = get_pow3r_checkpoint_path()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    if "definition" in ckpt and "weights" in ckpt:
        model_expr = str(ckpt["definition"])
        net = eval(model_expr, pow3r_model_module.__dict__)
    elif "args" in ckpt and "model" in ckpt:
        model_expr = str(ckpt["args"].model)
        try:
            net = eval(
                model_expr[:-1].replace("convManyAR", "convP") + ", landscape_only=False)",
                pow3r_model_module.__dict__,
            )
        except Exception:
            args = pow3r_model_module.convert_release_dust3r_args(ckpt["args"])
            net = eval(
                str(args.model)[:-1].replace("convManyAR", "convP") + ", landscape_only=False)",
                pow3r_model_module.__dict__,
            )
    else:
        raise KeyError(
            f"Unsupported Pow3R checkpoint layout at {ckpt_path}: "
            f"expected either {{definition, weights}} or {{args, model}}, got keys {sorted(ckpt.keys())}"
        )
    return net, ckpt, ckpt_path, pow3r_model_module


def _pow3r_release_state_dict(ckpt: Any) -> dict[str, torch.Tensor]:
    if "definition" in ckpt and "weights" in ckpt:
        return dict(ckpt["weights"])
    if "args" in ckpt and "model" in ckpt:
        return {k.replace("_downstream_head", "downstream_head"): v for k, v in ckpt["model"].items()}
    raise KeyError(f"Unsupported Pow3R checkpoint layout with keys {sorted(ckpt.keys())}.")


def _resolve_checkpoint_path(repo_root: str | Path, checkpoint: str | Path) -> Path:
    path = Path(checkpoint)
    if path.is_file():
        return path.resolve()
    project_root = Path(repo_root).resolve()
    path_project = project_root / path
    if path_project.is_file():
        return path_project.resolve()
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint!s} or {path_project!s}.")


def _mast3r_to_pow3r_compatible_state_dict(
        checkpoint: str | Path,
        *,
        repo_root: str | Path,
        target_state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], Path, int, int]:
    ckpt_path = _resolve_checkpoint_path(repo_root, checkpoint)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if "model" in ckpt:
        source_state = ckpt["model"]
    elif "weights" in ckpt:
        source_state = ckpt["weights"]
    else:
        raise KeyError(f"Unsupported MASt3R checkpoint layout at {ckpt_path}: keys={sorted(ckpt.keys())}.")

    remapped: dict[str, torch.Tensor] = {}
    source_matched = 0
    for key, value in source_state.items():
        candidates = [key]
        if key.startswith("_downstream_head"):
            candidates.append(key.replace("_downstream_head", "downstream_head", 1))
        if key.startswith("downstream_head"):
            candidates.append(key.replace("downstream_head", "_downstream_head", 1))
        # Older DUSt3R-like checkpoints may have a single decoder branch; Pow3R
        # exposes both directions explicitly. Duplicate only when shapes match.
        if key.startswith("dec_blocks.") and "dec_blocks2." + key[len("dec_blocks."):] not in source_state:
            candidates.append("dec_blocks2." + key[len("dec_blocks."):])
        matched_this_source = False
        for cand in candidates:
            if cand in target_state and target_state[cand].shape == value.shape:
                remapped[cand] = value
                matched_this_source = True
        if matched_this_source:
            source_matched += 1

    skipped = len(source_state) - source_matched
    return remapped, ckpt_path, len(source_state), int(skipped)


def _load_pow3r_model(
        repo_root: str | Path,
        device: torch.device,
        *,
        init_source: str = "official",
        init_checkpoint: str | Path | None = None,
        reconcile_eval_pts3d_in_other_view: bool = True,
        scaffold_fusion_mode: str = "depth_encoder",
        pointmap_decoder_block_idx: int = 4,
) -> torch.nn.Module:
    pow3r_inference_module = _import_pow3r_inference_module(repo_root)
    net, release_ckpt, release_ckpt_path, pow3r_model_module = _instantiate_pow3r_release_model(repo_root)

    init_source = str(init_source)
    if init_source == "official":
        ckpt_model = _pow3r_release_state_dict(release_ckpt)
        net.load_state_dict(ckpt_model)
        init_ckpt_path = release_ckpt_path
    elif init_source == "mast3r":
        if init_checkpoint is None or str(init_checkpoint).strip() == "":
            raise ValueError("init_source='mast3r' requires init_checkpoint.")
        target_state = net.state_dict()
        compatible, init_ckpt_path, source_count, skipped = _mast3r_to_pow3r_compatible_state_dict(
            init_checkpoint,
            repo_root=repo_root,
            target_state=target_state,
        )
        if len(compatible) == 0:
            raise AssertionError(f"No MASt3R weights from {init_ckpt_path} matched the Pow3R architecture.")
        torch.nn.Module.load_state_dict(net, compatible, strict=False)
        missing_after = sorted(set(target_state.keys()) - set(compatible.keys()))
        print(
            "[pow3r] initialized official architecture from MASt3R-compatible weights: "
            f"matched={len(compatible)} source={source_count} skipped_or_mismatched={skipped} "
            f"random_remaining={len(missing_after)} checkpoint={init_ckpt_path}"
        )
    else:
        raise ValueError(f"Unknown Pow3R init_source={init_source!r}; expected 'official' or 'mast3r'.")

    scaffold_fusion_mode = str(scaffold_fusion_mode)
    if scaffold_fusion_mode == "depth_encoder":
        base_model = net
    elif scaffold_fusion_mode == "depth_decoder":
        base_model = Pow3RDecoderConditionFusion(
            net,
            patch_embed_cls=type(net.patch_embed_depth),
            mlp_cls=pow3r_model_module.Mlp,
            block_idx=int(pointmap_decoder_block_idx),
            condition_key="known_depth_decoder",
            in_chans=2,
        )
    elif scaffold_fusion_mode == "pointmap_decoder":
        base_model = Pow3RDecoderConditionFusion(
            net,
            patch_embed_cls=type(net.patch_embed_depth),
            mlp_cls=pow3r_model_module.Mlp,
            block_idx=int(pointmap_decoder_block_idx),
            condition_key="known_pointmap",
            in_chans=4,
        )
    else:
        raise ValueError(
            f"Unknown Pow3R scaffold_fusion_mode={scaffold_fusion_mode!r}; "
            "expected 'depth_encoder', 'depth_decoder', or 'pointmap_decoder'."
        )

    wrapped = Pow3RPairAdapter(
        base_model,
        add_intrinsics=pow3r_inference_module.add_intrinsics,
        add_depth=pow3r_inference_module.add_depth,
        add_relpose=pow3r_inference_module.add_relpose,
        fix_pts3d_in_other_view=pow3r_inference_module.fix_pts3d_in_other_view,
        reconcile_eval_pts3d_in_other_view=reconcile_eval_pts3d_in_other_view,
    ).to(device).eval()
    # Pow3R is not a GGPT checkpoint and does not declare an internal GGPTSfM
    # score variant. For iterative cache injection, use the cache's default
    # score field explicitly rather than inventing a model-specific variant.
    setattr(wrapped, "_checkpoint_scaffold_score_variant", "cache_default")
    setattr(wrapped, "_checkpoint_scaffold_score_variant_ckpt", str(init_ckpt_path.resolve()))
    setattr(wrapped, "_pow3r_checkpoint_path", str(release_ckpt_path.resolve()))
    setattr(wrapped, "_pow3r_init_source", init_source)
    setattr(wrapped, "_pow3r_init_checkpoint_path", str(init_ckpt_path.resolve()))
    setattr(wrapped, "_pow3r_reconcile_eval_pts3d_in_other_view", bool(reconcile_eval_pts3d_in_other_view))
    setattr(wrapped, "_pow3r_scaffold_fusion_mode", scaffold_fusion_mode)
    setattr(wrapped, "_pow3r_pointmap_decoder_block_idx", int(pointmap_decoder_block_idx))
    return wrapped


def get_shared_pow3r_model(repo_root: str | Path, device: torch.device) -> torch.nn.Module:
    project_root = str(Path(repo_root).resolve())
    ckpt_path = str(get_pow3r_checkpoint_path().resolve())
    key = (project_root, ckpt_path, str(device), True)
    model = _SHARED_POW3R_MODEL_BY_KEY.get(key)
    if model is None:
        model = _load_pow3r_model(project_root, device)
        _SHARED_POW3R_MODEL_BY_KEY[key] = model
    return model


def build_pow3r_pair_preds(
        model: torch.nn.Module,
        view1: dict,
        view2: dict,
) -> Dict[str, torch.Tensor]:
    pred11, pred21 = model(view1, view2)
    pred22, pred12 = model(view2, view1)
    return {
        "X11": pred11["pts3d"].detach().cpu().float(),
        "C11": pred11["conf"].detach().cpu().float(),
        "X21": pred21["pts3d_in_other_view"].detach().cpu().float(),
        "C21": pred21["conf"].detach().cpu().float(),
        # DGA's symmetric pair contract expects the reverse-direction self prediction
        # here, matching MASt3R's symmetric_inference(...)->res22 branch.
        "X22": pred22["pts3d"].detach().cpu().float(),
        "C22": pred22["conf"].detach().cpu().float(),
        "X12": pred12["pts3d_in_other_view"].detach().cpu().float(),
        "C12": pred12["conf"].detach().cpu().float(),
    }

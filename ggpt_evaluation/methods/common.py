from __future__ import annotations

import contextlib
import inspect
import sys
import types
import zlib
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import torch

from ggpt_evaluation.metrics import _assert_intrinsics_hw, umeyama_alignment
from ggpt_evaluation.utils.torch_cache import save_torch_atomic as _torch_save_atomic


@contextlib.contextmanager
def _temporary_pi3_curope_shim():
    """Prevent packaged Pi3 from resolving ``models.curope`` via local CroCo."""
    sentinel = object()
    parent_mod = sys.modules.get("models")
    prev_curope_mod = sys.modules.get("models.curope", sentinel)
    prev_parent_attr = getattr(parent_mod, "curope", sentinel) if parent_mod is not None else sentinel

    shim_mod = types.ModuleType("models.curope")

    class _ShimCuRoPE2D(torch.nn.Module):
        def __init__(self, freq: float = 100.0, F0: float = 1.0):
            super().__init__()
            self.base = float(freq)
            self.F0 = float(F0)
            self.cache: Dict[Tuple[int, int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}

        def get_cos_sin(self, D: int, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[
            torch.Tensor, torch.Tensor]:
            key = (int(D), int(seq_len), device, dtype)
            if key not in self.cache:
                inv_freq = 1.0 / (self.base ** (torch.arange(0, D, 2).float().to(device) / D))
                t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
                freqs = torch.einsum("i,j->ij", t, inv_freq).to(dtype)
                freqs = torch.cat((freqs, freqs), dim=-1)
                self.cache[key] = (freqs.cos(), freqs.sin())
            return self.cache[key]

        @staticmethod
        def rotate_half(x: torch.Tensor) -> torch.Tensor:
            x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
            return torch.cat((-x2, x1), dim=-1)

        def apply_rope1d(self, tokens: torch.Tensor, pos1d: torch.Tensor, cos: torch.Tensor,
                         sin: torch.Tensor) -> torch.Tensor:
            cos = torch.nn.functional.embedding(pos1d, cos)[:, None, :, :]
            sin = torch.nn.functional.embedding(pos1d, sin)[:, None, :, :]
            return (tokens * cos) + (self.rotate_half(tokens) * sin)

        def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            if tokens.size(3) % 2 != 0:
                raise AssertionError("number of dimensions should be a multiple of two")
            D = tokens.size(3) // 2
            if positions.ndim != 3 or positions.shape[-1] != 2:
                raise AssertionError("positions must have shape (B, N, 2)")
            cos, sin = self.get_cos_sin(D, int(positions.max()) + 1, tokens.device, tokens.dtype)
            y, x = tokens.chunk(2, dim=-1)
            y = self.apply_rope1d(y, positions[:, :, 0], cos, sin)
            x = self.apply_rope1d(x, positions[:, :, 1], cos, sin)
            return torch.cat((y, x), dim=-1)

    shim_mod.cuRoPE2D = _ShimCuRoPE2D
    sys.modules["models.curope"] = shim_mod
    if parent_mod is not None:
        setattr(parent_mod, "curope", shim_mod)
    try:
        yield
    finally:
        if prev_curope_mod is sentinel:
            sys.modules.pop("models.curope", None)
        else:
            sys.modules["models.curope"] = prev_curope_mod
        if parent_mod is not None:
            if prev_parent_attr is sentinel:
                try:
                    delattr(parent_mod, "curope")
                except AttributeError:
                    pass
            else:
                setattr(parent_mod, "curope", prev_parent_attr)


def _sanitize_path_component(x: Any) -> str:
    s = str(x)
    out = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def _shuffle_vggt_eval_features(
        features: Any,
        *,
        scene_name: str,
) -> Any:
    base_seed = int(zlib.crc32(str(scene_name).encode("utf-8")) & 0xFFFFFFFF)

    def _view_perms(num_views: int, num_tokens: int) -> list[torch.Tensor]:
        perms: list[torch.Tensor] = []
        for view_idx in range(int(num_views)):
            g = torch.Generator(device="cpu")
            g.manual_seed((base_seed + 10007 * int(view_idx)) & 0xFFFFFFFF)
            perms.append(torch.randperm(int(num_tokens), generator=g))
        return perms

    def _shuffle_tensor(x: torch.Tensor, perms: list[torch.Tensor]) -> torch.Tensor:
        t = torch.as_tensor(x).detach().cpu().float().contiguous()
        if t.ndim == 4:
            if int(t.shape[0]) != len(perms):
                raise ValueError(f"feature view count mismatch: {tuple(t.shape)} vs {len(perms)} perms")
            # Cached VGGT CNN features are [V,C,H,W]; shuffle only the spatial lattice.
            if int(t.shape[1]) > 64:
                v, c, h, w = t.shape
                flat = t.reshape(v, c, h * w)
                out = flat.clone()
                for view_idx, perm in enumerate(perms):
                    out[view_idx] = flat[view_idx, :, perm]
                return out.reshape(v, c, h, w).contiguous()
            # Fallback for any future [V,H,W,C] tensors.
            v, h, w, c = t.shape
            flat = t.reshape(v, h * w, c)
            out = flat.clone()
            for view_idx, perm in enumerate(perms):
                out[view_idx] = flat[view_idx, perm, :]
            return out.reshape(v, h, w, c).contiguous()
        if t.ndim == 3:
            if int(t.shape[0]) != len(perms):
                raise ValueError(f"feature view count mismatch: {tuple(t.shape)} vs {len(perms)} perms")
            v, n, c = t.shape
            out = t.clone()
            for view_idx, perm in enumerate(perms):
                out[view_idx] = t[view_idx, perm, :]
            return out.contiguous()
        raise ValueError(f"unsupported VGGT feature tensor shape for shuffle: {tuple(t.shape)}")

    if torch.is_tensor(features):
        if features.ndim == 4:
            num_views = int(features.shape[0])
            num_tokens = int(features.shape[-2] * features.shape[-1]) if int(features.shape[1]) > 64 else int(
                features.shape[1] * features.shape[2]
            )
        elif features.ndim == 3:
            num_views = int(features.shape[0])
            num_tokens = int(features.shape[1])
        else:
            raise ValueError(f"unsupported VGGT feature tensor shape for shuffle: {tuple(features.shape)}")
        perms = _view_perms(num_views, num_tokens)
        return _shuffle_tensor(features, perms)
    if isinstance(features, (list, tuple)):
        if len(features) == 0:
            return tuple()
        first = torch.as_tensor(features[0])
        if first.ndim != 3:
            raise ValueError(f"unsupported VGGT feature tuple element shape for shuffle: {tuple(first.shape)}")
        perms = _view_perms(int(first.shape[0]), int(first.shape[1]))
        shuffled = tuple(_shuffle_tensor(torch.as_tensor(x), perms) for x in features)
        return shuffled
    raise TypeError(f"unsupported VGGT feature container for shuffle: {type(features)!r}")


def _normalized_view_plane_uv(width: int, height: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    aspect_ratio = float(width) / float(height)
    span_x = aspect_ratio / (1.0 + aspect_ratio ** 2) ** 0.5
    span_y = 1.0 / (1.0 + aspect_ratio ** 2) ** 0.5
    u = torch.linspace(
        -span_x * (float(width) - 1.0) / float(width),
        span_x * (float(width) - 1.0) / float(width),
        int(width),
        dtype=dtype,
        device=device,
    )
    v = torch.linspace(
        -span_y * (float(height) - 1.0) / float(height),
        span_y * (float(height) - 1.0) / float(height),
        int(height),
        dtype=dtype,
        device=device,
    )
    uu, vv = torch.meshgrid(u, v, indexing="xy")
    return torch.stack([uu, vv], dim=-1)


def _recover_focal_shift_from_local_points(
        points: torch.Tensor,
        mask: torch.Tensor | None = None,
        downsample_size: Tuple[int, int] = (64, 64),
) -> Tuple[torch.Tensor, torch.Tensor]:
    if points.ndim < 3 or points.shape[-1] != 3:
        raise ValueError(f"points must end with (..., H, W, 3), got {tuple(points.shape)}")
    shape = points.shape[:-3]
    height = int(points.shape[-3])
    width = int(points.shape[-2])
    pts = points.reshape(-1, height, width, 3)
    msk = None if mask is None else mask.reshape(-1, height, width).bool()
    uv = _normalized_view_plane_uv(width, height, dtype=points.dtype, device=points.device)
    target_h = min(int(downsample_size[0]), height)
    target_w = min(int(downsample_size[1]), width)
    pts_lr = torch.nn.functional.interpolate(
        pts.permute(0, 3, 1, 2),
        size=(target_h, target_w),
        mode="nearest",
    ).permute(0, 2, 3, 1).contiguous()
    uv_lr = torch.nn.functional.interpolate(
        uv.unsqueeze(0).permute(0, 3, 1, 2),
        size=(target_h, target_w),
        mode="nearest",
    ).squeeze(0).permute(1, 2, 0).contiguous()
    if msk is not None:
        msk_lr = torch.nn.functional.interpolate(
            msk.float().unsqueeze(1),
            size=(target_h, target_w),
            mode="nearest",
        )[:, 0] > 0.5
    else:
        msk_lr = None

    try:
        from scipy.optimize import least_squares
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "Pi3/Pi3X focal recovery requires scipy.optimize.least_squares in the active environment.") from e

    uv_lr_np = uv_lr.detach().cpu().numpy()
    pts_lr_np = pts_lr.detach().cpu().numpy()
    msk_lr_np = None if msk_lr is None else msk_lr.detach().cpu().numpy()

    focal_vals: list[float] = []
    shift_vals: list[float] = []

    def _solve_optimal_focal_shift(uv_np: np.ndarray, xyz_np: np.ndarray) -> tuple[float, float]:
        uv_np = uv_np.reshape(-1, 2)
        xy_np = xyz_np[..., :2].reshape(-1, 2)
        z_np = xyz_np[..., 2].reshape(-1)

        def _residual(shift_np: np.ndarray) -> np.ndarray:
            xy_proj = xy_np / (z_np + shift_np)[:, None]
            focal_np = float((xy_proj * uv_np).sum() / np.square(xy_proj).sum())
            return (focal_np * xy_proj - uv_np).ravel()

        solution = least_squares(_residual, x0=0.0, ftol=1e-3, method="lm")
        optim_shift = float(np.asarray(solution.x).squeeze())
        xy_proj = xy_np / (z_np + optim_shift)[:, None]
        optim_focal = float((xy_proj * uv_np).sum() / np.square(xy_proj).sum())
        return optim_shift, optim_focal

    for i in range(int(pts_lr_np.shape[0])):
        if msk_lr_np is None:
            valid = np.isfinite(pts_lr_np[i]).all(axis=-1)
            pts_v = pts_lr_np[i][valid]
            uv_v = uv_lr_np[valid]
        else:
            valid = msk_lr_np[i] & np.isfinite(pts_lr_np[i]).all(axis=-1)
            pts_v = pts_lr_np[i][valid]
            uv_v = uv_lr_np[valid]
        if int(valid.sum()) < 8:
            raise AssertionError(
                f"Pi3/Pi3X focal recovery needs at least 8 valid points, got {int(valid.sum())} "
                f"for sample index {i} with shape {(height, width)}"
            )
        try:
            optim_shift, optim_focal = _solve_optimal_focal_shift(uv_v, pts_v)
        except Exception as e:
            raise AssertionError(
                f"Pi3/Pi3X focal recovery solve failed for sample index {i} with shape {(height, width)}"
            ) from e
        shift_vals.append(optim_shift)
        focal_vals.append(optim_focal)

    focal = torch.tensor(focal_vals, dtype=points.dtype, device=points.device).reshape(*shape)
    shift = torch.tensor(shift_vals, dtype=points.dtype, device=points.device).reshape(*shape)
    return focal, shift


def _load_model_exact_from_ckpt(ckpt_path: str, device: torch.device) -> torch.nn.Module:
    import mast3r.model as mast3r_model_module

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_expr = ckpt["args"].model
    model = eval(model_expr, mast3r_model_module.__dict__)
    model.load_state_dict(ckpt["model"], strict=False)
    setattr(model, "_checkpoint_path", str(ckpt_path))
    setattr(model, "_checkpoint_scaffold_score_variant_ckpt", str(ckpt_path))
    return model.to(device).eval()


def _load_dust3r_model_exact_from_ckpt(ckpt_path: str, device: torch.device) -> torch.nn.Module:
    import dust3r.model as dust3r_model_module

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_expr = ckpt["args"].model.replace("ManyAR_PatchEmbed", "PatchEmbedDust3R")
    if "landscape_only" not in model_expr:
        model_expr = model_expr[:-1] + ", landscape_only=False)"
    else:
        model_expr = model_expr.replace(" ", "").replace("landscape_only=True", "landscape_only=False")
    if "landscape_only=False" not in model_expr:
        raise AssertionError(f"Failed to canonicalize DUSt3R landscape flag in model expr: {model_expr}")
    model = eval(model_expr, dust3r_model_module.__dict__)
    model.load_state_dict(ckpt["model"], strict=False)
    setattr(model, "_checkpoint_path", str(ckpt_path))
    return model.to(device).eval()


def _assert_batch_intrinsics_centered(batch: Dict[str, torch.Tensor]) -> None:
    images = batch["images"]
    intrinsics = batch["intrinsics"]
    height = int(images.shape[1])
    width = int(images.shape[2])
    _assert_intrinsics_hw(
        intrinsics,
        height,
        width,
        name=f"{batch.get('dataset_name', 'ggpt_eval')} batch intrinsics",
    )


def _resize_rgb_hw_last_lanczos(x: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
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
        out.append(
            np.clip(cv2.resize(img, (int(target_w), int(target_h)), interpolation=cv2.INTER_LANCZOS4), 0.0, 1.0)
        )
    out_t = torch.from_numpy(np.stack(out, axis=0)).to(device=src_device, dtype=x.dtype)
    return out_t.contiguous()


def _resize_intrinsics_center_pp(
        intrinsics: torch.Tensor,
        src_h: int,
        src_w: int,
        dst_h: int,
        dst_w: int,
) -> torch.Tensor:
    _assert_intrinsics_hw(intrinsics, src_h, src_w, name="centered intrinsics before resize")
    out = intrinsics.clone()
    out[:, 0, 0] *= float(dst_w) / float(src_w)
    out[:, 1, 1] *= float(dst_h) / float(src_h)
    out[:, 0, 2] = (float(dst_w) - 1.0) / 2.0
    out[:, 1, 2] = (float(dst_h) - 1.0) / 2.0
    _assert_intrinsics_hw(out, dst_h, dst_w, name="resized centered intrinsics")
    return out


def _filter_kwargs_for_callable(
        callable_obj: Any,
        values: Dict[str, Any],
) -> Dict[str, Any]:
    sig = inspect.signature(callable_obj)
    allowed = {
        name
        for name, param in sig.parameters.items()
        if name != "self"
           and param.kind in (
               inspect.Parameter.POSITIONAL_OR_KEYWORD,
               inspect.Parameter.KEYWORD_ONLY,
           )
    }
    return {k: v for k, v in values.items() if k in allowed}


def _extract_model_state_dict_from_checkpoint(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        state = ckpt["model"]
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(ckpt)!r}")
    return {
        (str(k)[len("module."):] if str(k).startswith("module.") else str(k)): v
        for k, v in state.items()
    }


def _tree_to_cpu(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _tree_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_tree_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_tree_to_cpu(v) for v in obj)
    return obj


def _grid_center_indices(size: int, stride: int) -> torch.Tensor:
    grid_size = (int(size) + int(stride) - 1) // int(stride)
    centers = torch.arange(grid_size, dtype=torch.long)
    centers = centers * int(stride) + (int(stride) // 2)
    return torch.clamp(centers, max=int(size) - 1)


def _build_stride_center_eval_mask(
        *,
        view_count: int,
        height: int,
        width: int,
        stride: int,
        device: torch.device | None = None,
) -> torch.Tensor:
    if int(view_count) <= 0:
        raise ValueError(f"view_count must be > 0, got {view_count}")
    if int(height) <= 0 or int(width) <= 0:
        raise ValueError(f"height/width must be > 0, got {(height, width)}")
    if int(stride) <= 0:
        raise ValueError(f"stride must be > 0, got {stride}")
    y_idx = _grid_center_indices(int(height), int(stride)).to(device=device)
    x_idx = _grid_center_indices(int(width), int(stride)).to(device=device)
    mask_2d = torch.zeros((int(height), int(width)), dtype=torch.bool, device=device)
    mask_2d[y_idx[:, None], x_idx[None, :]] = True
    return mask_2d.unsqueeze(0).expand(int(view_count), -1, -1).clone()


def _build_eval_canvas_stride_center_mask(
        *,
        view_count: int,
        height: int,
        width: int,
        stride: int,
        device: torch.device | None = None,
) -> torch.Tensor:
    # The shared stride-4 protocol is defined on the final evaluation canvas, not on
    # whatever internal width a backend used before remapping.
    return _build_stride_center_eval_mask(
        view_count=int(view_count),
        height=int(height),
        width=int(width),
        stride=int(stride),
        device=device,
    )


def _gather_hw_center(tensor: torch.Tensor, y_idx: torch.Tensor, x_idx: torch.Tensor) -> torch.Tensor:
    tensor = tensor.index_select(1, y_idx)
    tensor = tensor.index_select(2, x_idx)
    return tensor


def _stride4_grid_flat_to_dense(
        values: torch.Tensor,
        *,
        view_count: int,
        height: int,
        width: int,
        grid_height: int,
        grid_width: int,
        grid_y_idx: torch.Tensor,
        grid_x_idx: torch.Tensor,
) -> torch.Tensor:
    tail_shape = tuple(values.shape[1:])
    grid = values.reshape(int(view_count), int(grid_height), int(grid_width), *tail_shape)
    dense = values.new_zeros((int(view_count), int(height), int(width), *tail_shape))
    dense[:, grid_y_idx[:, None], grid_x_idx[None, :], ...] = grid
    return dense


def _stride4_grid_flat_to_mapped_dense(
        values: torch.Tensor,
        *,
        view_count: int,
        src_height: int,
        src_width: int,
        dst_height: int,
        dst_width: int,
        grid_height: int,
        grid_width: int,
        grid_y_idx: torch.Tensor,
        grid_x_idx: torch.Tensor,
) -> torch.Tensor:
    if int(src_height) == int(dst_height) and int(src_width) == int(dst_width):
        return _stride4_grid_flat_to_dense(
            values,
            view_count=int(view_count),
            height=int(dst_height),
            width=int(dst_width),
            grid_height=int(grid_height),
            grid_width=int(grid_width),
            grid_y_idx=grid_y_idx,
            grid_x_idx=grid_x_idx,
        )
    tail_shape = tuple(values.shape[1:])
    grid = values.reshape(int(view_count), int(grid_height), int(grid_width), *tail_shape)
    dst_y_idx = _grid_center_indices(int(dst_height), 4).to(device=values.device)
    dst_x_idx = _grid_center_indices(int(dst_width), 4).to(device=values.device)
    flat_channels = int(torch.tensor(tail_shape).prod().item()) if tail_shape else 1
    grid = grid.reshape(int(view_count), int(grid_height), int(grid_width), flat_channels).permute(0, 3, 1, 2)
    grid = torch.nn.functional.interpolate(
        grid,
        size=(int(dst_y_idx.numel()), int(dst_x_idx.numel())),
        mode="nearest",
    )
    grid = grid.permute(0, 2, 3, 1).reshape(int(view_count), int(dst_y_idx.numel()), int(dst_x_idx.numel()), *tail_shape)
    dense = values.new_zeros((int(view_count), int(dst_height), int(dst_width), *tail_shape))
    dense[:, dst_y_idx[:, None], dst_x_idx[None, :], ...] = grid
    return dense


def _build_dense_eval_scene(
        *,
        scene: Dict[str, Any],
        stride: int,
        vggt_features: Any | None,
) -> Dict[str, Any]:
    dense = {
        "dataset_name": scene["dataset_name"],
        "scene_name": scene["scene_name"],
        "scene_center": torch.zeros(3, dtype=scene["ff_pts"].dtype),
        "scene_radius": torch.tensor(1.0, dtype=scene["ff_pts"].dtype),
        "chunk_center": torch.zeros(3, dtype=scene["ff_pts"].dtype),
        "chunk_radius": torch.tensor(1.0, dtype=scene["ff_pts"].dtype),
    }

    dense["ff_pts_dense"] = scene["ff_pts"]
    dense["geo_pts_dense"] = scene["geo_pts"]
    dense["gt_pts_dense"] = scene["gt_pts"]
    dense["ff_pts_conf_dense"] = scene["ff_conf"]
    dense["geo_msks_dense"] = scene["geo_msks"]
    dense["gt_msks_dense"] = scene["gt_msks"]
    dense["images"] = scene["images"]
    if "geo_point_scores" in scene:
        dense["geo_point_scores_dense"] = scene["geo_point_scores"]
    if "geo_point_score_variants" in scene:
        for name, value in scene["geo_point_score_variants"].items():
            dense[f"geo_score_{name}_dense"] = value

    v, h, w, _ = dense["ff_pts_dense"].shape
    dense["view_count"] = int(v)
    dense["height"] = int(h)
    dense["width"] = int(w)

    dense["ff_pts"] = dense["ff_pts_dense"].reshape(-1, 3)
    dense["ff_pts_conf"] = dense["ff_pts_conf_dense"].reshape(-1)
    dense["geo_pts"] = dense["geo_pts_dense"].reshape(-1, 3)
    dense["geo_msks"] = dense["geo_msks_dense"].reshape(-1)
    dense["gt_pts"] = dense["gt_pts_dense"].reshape(-1, 3)
    dense["gt_msks"] = dense["gt_msks_dense"].reshape(-1)
    dense["rgbs"] = dense["images"].reshape(-1, 3)

    for key in (
            "ff_intrinsics",
            "ff_extrinsics",
            "geo_intrinsics",
            "geo_extrinsics",
            "gt_intrinsics",
            "gt_extrinsics",
            "gt_pts_metric",
            "geo_raw_to_aligned_sim3d",
            "gt_metric_to_aligned_sim3d",
            "ff_raw_to_aligned_sim3d",
    ):
        if key in scene:
            dense[key] = scene[key]
    if "geo_selected_source" in scene:
        dense["geo_selected_source"] = scene["geo_selected_source"]
    if "geo_selected_reason" in scene:
        dense["geo_selected_reason"] = scene["geo_selected_reason"]

    y_idx = _grid_center_indices(dense["height"], int(stride))
    x_idx = _grid_center_indices(dense["width"], int(stride))
    dense["stride"] = int(stride)
    dense["grid_y_idx"] = y_idx
    dense["grid_x_idx"] = x_idx
    dense["grid_height"] = int(y_idx.numel())
    dense["grid_width"] = int(x_idx.numel())
    for key in ("ff_pts_dense", "gt_pts_dense"):
        dense[key.replace("_dense", "_grid")] = _gather_hw_center(dense[key], y_idx, x_idx)
    dense["geo_msks_grid"] = _gather_hw_center(dense["geo_msks_dense"].bool(), y_idx, x_idx).bool()
    dense["geo_pts_grid"] = _gather_hw_center(dense["geo_pts_dense"], y_idx, x_idx)
    dense["images_grid"] = _gather_hw_center(dense["images"], y_idx, x_idx)
    # Dense eval uses the same stride-4 carrier lattice as dense/plain-PT training.
    # Make the implicit "all FF cells kept, geo only where the center cell is valid"
    # contract explicit so train-style RRD debug can visualize the exact token mask.
    dense["ff_token_keep_grid"] = torch.ones(
        (int(v), int(dense["grid_height"]), int(dense["grid_width"])),
        dtype=torch.bool,
    )
    dense["geo_token_keep_grid"] = dense["geo_msks_grid"].clone()
    for key in ("ff_pts_conf_dense", "gt_msks_dense"):
        dense[key.replace("_dense", "_grid")] = _gather_hw_center(dense[key], y_idx, x_idx)
    for key, value in list(dense.items()):
        if key.startswith("geo_score_") and key.endswith("_dense") and torch.is_tensor(value) and value.ndim == 3:
            dense[key.replace("_dense", "_grid")] = _gather_hw_center(value, y_idx, x_idx)
    if "geo_point_scores_dense" in dense:
        dense["geo_point_scores_grid"] = _gather_hw_center(dense["geo_point_scores_dense"], y_idx, x_idx)
    if vggt_features is not None:
        dense["vggt_features"] = vggt_features
    return dense


def _prepare_geom_for_eval_input(
        geom: Dict[str, Any],
        *,
        gt_mask_geo_input: bool,
        gt_sfm_geo_input: bool,
        gt_points_at_dlt_support: bool = False,
        dlt_reproj_min: float | None = None,
        match_cycle_min: float | None = None,
        match_score_min: float | None = None,
) -> Dict[str, Any]:
    if gt_sfm_geo_input and gt_points_at_dlt_support:
        raise ValueError("gt_sfm_geo_input and gt_points_at_dlt_support are mutually exclusive.")
    if (
            not gt_mask_geo_input
            and not gt_sfm_geo_input
            and not gt_points_at_dlt_support
            and dlt_reproj_min is None
            and match_cycle_min is None
            and match_score_min is None
    ):
        return geom

    out: Dict[str, Any] = {}
    for key, value in geom.items():
        if torch.is_tensor(value):
            out[key] = value.detach().cpu().clone()
        elif isinstance(value, dict):
            copied: Dict[str, Any] = {}
            for subkey, subvalue in value.items():
                copied[str(subkey)] = (
                    subvalue.detach().cpu().clone()
                    if torch.is_tensor(subvalue)
                    else subvalue
                )
            out[key] = copied
        else:
            out[key] = value

    real_scaffold_support = torch.as_tensor(out["dlt_mask_internal"]).bool()
    gt_valid_model = torch.as_tensor(out["gt_mask_model"]).bool()
    keep = real_scaffold_support.clone()
    if (gt_mask_geo_input or gt_points_at_dlt_support) and not gt_sfm_geo_input:
        keep = keep & gt_valid_model

    variants = out.get("dlt_score_variants_internal")
    if isinstance(variants, dict):
        variant_tensors = {
            str(name): torch.as_tensor(value).float().contiguous()
            for name, value in variants.items()
        }
    else:
        variant_tensors = {}
    if "dlt_scores_internal" in out and out["dlt_scores_internal"] is not None:
        dlt_scores_internal = torch.as_tensor(out["dlt_scores_internal"]).float().contiguous()
    else:
        dlt_scores_internal = keep.to(dtype=torch.float32)

    if dlt_reproj_min is not None:
        reproj_scores = variant_tensors.get("reproj_inv1p", dlt_scores_internal)
        keep = keep & torch.isfinite(reproj_scores) & (reproj_scores > float(dlt_reproj_min))
    if match_cycle_min is not None:
        cycle_scores = variant_tensors.get("cycle_inv1p")
        if cycle_scores is None:
            raise AssertionError("match_cycle_min requested but dlt score variant 'cycle_inv1p' is missing.")
        keep = keep & torch.isfinite(cycle_scores) & (cycle_scores > float(match_cycle_min))
    if match_score_min is not None:
        match_scores = variant_tensors.get("match_score_mean")
        if match_scores is None:
            raise AssertionError("match_score_min requested but dlt score variant 'match_score_mean' is missing.")
        keep = keep & torch.isfinite(match_scores) & (match_scores > float(match_score_min))

    if gt_sfm_geo_input:
        # Keep the thresholded real scaffold support separate from the actual
        # GT-valued conditioning support.  Eval-time GT-SfM support is later
        # materialized on the eval canvas; this avoids accidental support changes
        # caused by model-canvas GT-mask resizing.
        real_thresholded_scaffold_support = keep.contiguous()
        conditioning_support = real_thresholded_scaffold_support & gt_valid_model
        out["dlt_mask_internal_scaffold_support"] = real_thresholded_scaffold_support
        keep = conditioning_support
        dlt_scores_internal = keep.to(dtype=torch.float32)
        variant_tensors = {
            str(name): keep.to(dtype=torch.float32)
            for name in variant_tensors.keys()
        }

    if gt_sfm_geo_input:
        gt_points = torch.as_tensor(out["gt_points_model"]).float()
        keep = keep & torch.isfinite(gt_points).all(dim=-1)
        dlt_points = torch.zeros_like(torch.as_tensor(out["dlt_points_internal"]).float())
        dlt_points = torch.where(keep.unsqueeze(-1), gt_points, dlt_points)
        out["camera_extrinsics"] = torch.as_tensor(out["gt_extr4"]).float()
        out["camera_intrinsics_internal"] = torch.as_tensor(out["gt_intr_model"]).float()
        out["sfm_camera_intrinsics_internal"] = torch.as_tensor(out["gt_intr_model"]).float()
        out["_gt_sfm_geo_input"] = True
    elif gt_points_at_dlt_support:
        # The oracle ablation should improve only the scaffold point values.  Keep the
        # DLT support mask, scores, and cameras unchanged, but express GT points in the
        # DLT scaffold frame before using them as conditioning targets.
        dlt_points_raw = torch.as_tensor(out["dlt_points_internal"]).float()
        gt_points = torch.as_tensor(out["gt_points_model"]).float()
        finite = (
                keep
                & torch.isfinite(dlt_points_raw).all(dim=-1)
                & torch.isfinite(gt_points).all(dim=-1)
        )
        n_finite = int(finite.sum().item())
        if n_finite < 3:
            raise AssertionError(
                f"gt_points_at_dlt_support requires at least 3 finite GT/DLT support points, got {n_finite}."
            )
        align_mask = finite.reshape(-1)
        max_align_points = 32768
        if n_finite > max_align_points:
            flat_valid = torch.nonzero(align_mask, as_tuple=False).reshape(-1)
            generator = torch.Generator(device="cpu").manual_seed(0)
            choice = torch.randperm(int(flat_valid.numel()), generator=generator)[:max_align_points]
            sampled = torch.zeros_like(align_mask)
            sampled[flat_valid[choice]] = True
            align_mask = sampled
        dlt_points = umeyama_alignment(
            B=dlt_points_raw.reshape(-1, 3),
            A=gt_points.reshape(-1, 3),
            mask=align_mask,
            max_error=0.03,
        )[0].reshape_as(gt_points)
    else:
        dlt_points = torch.as_tensor(out["dlt_points_internal"]).float()

    dlt_points = torch.where(keep.unsqueeze(-1), dlt_points, torch.zeros_like(dlt_points)).contiguous()
    out["dlt_points_internal"] = dlt_points
    out["dlt_mask_internal"] = keep.contiguous()

    out["dlt_scores_internal"] = torch.where(
        keep,
        dlt_scores_internal,
        torch.zeros_like(dlt_scores_internal),
    ).contiguous()

    if len(variant_tensors) > 0:
        out["dlt_score_variants_internal"] = {
            str(name): torch.where(
                keep,
                value,
                torch.zeros_like(value),
            ).contiguous()
            for name, value in variant_tensors.items()
        }
    else:
        out["dlt_score_variants_internal"] = {}

    sparse_points = dlt_points[keep].reshape(-1, 3).contiguous()
    sparse_scores = torch.as_tensor(out["dlt_scores_internal"])[keep].reshape(-1).float().contiguous()
    out["sfm_points"] = sparse_points
    out["sfm_points_score"] = sparse_scores
    out["sfm_points_score_default_key"] = str(out.get("dlt_score_default_key", "reproj_inv1p"))
    out["sfm_points_score_variants"] = {
        str(name): torch.as_tensor(value)[keep].reshape(-1).float().contiguous()
        for name, value in out["dlt_score_variants_internal"].items()
    }
    return out


def _resolve_local_path(path_str: str, *, base_dir: Path) -> Path:
    path = Path(str(path_str)).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()

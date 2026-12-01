from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, List, Optional, Tuple

import hashlib
import math
import numpy as np
import torch
from dust3r.utils.camera_quality import camera_pass_flags_from_tensors
from dust3r.utils.geometry import assert_centered_principal_point, normalize_centered_intrinsics_to_opencv

def _shape_signature_from_record(rec):
    shapes = rec.get("view_img_shapes")
    if shapes is None:
        shapes = rec.get("view_true_shapes")
    if shapes is None:
        raise AssertionError("index record missing view_img_shapes/view_true_shapes; cannot enforce shape-safe batching.")

    sig = []
    for shape in shapes:
        if shape is None:
            sig.append(None)
            continue
        if not isinstance(shape, (list, tuple)) or len(shape) != 2:
            raise AssertionError("invalid shape metadata in index record")
        sig.append((int(shape[0]), int(shape[1])))
    return tuple(sig)


def _clone_tree(x):
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone_tree(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clone_tree(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_clone_tree(v) for v in x)
    return x


def _cast_like(x: Any, like: Any):
    if torch.is_tensor(like):
        return torch.as_tensor(x, dtype=like.dtype)
    if isinstance(like, np.ndarray):
        return np.asarray(x, dtype=like.dtype)
    return x


def _build_monocular_pair_corres(view_src: dict, pair_entry, rng: np.random.Generator):
    from mast3r.datasets.utils.cropping import extract_correspondences_from_pts3d

    if not isinstance(pair_entry, (list, tuple)):
        raise AssertionError("pair_corres entry must be tuple/list.")
    if len(pair_entry) < 2:
        raise AssertionError("pair_corres entry must have at least pos_i,pos_j.")

    old_pos_i = pair_entry[0]
    old_pos_j = pair_entry[1]
    extras = tuple(pair_entry[3:]) if len(pair_entry) > 3 else ()

    if len(pair_entry) == 2:
        new_pos_i, new_pos_j = extract_correspondences_from_pts3d(
            view_src,
            view_src,
            target_n_corres=None,
            rng=rng,
            ret_xy=True,
            nneg=0.0,
        )
        out_i = _cast_like(new_pos_i, old_pos_i)
        out_j = _cast_like(new_pos_j, old_pos_j)
        return (out_i, out_j, *extras)

    old_valid = pair_entry[2]
    valid_np = np.asarray(old_valid, dtype=bool).reshape(-1)
    target_n = int(valid_np.shape[0])
    if target_n < 0:
        raise AssertionError("invalid pair_corres valid length.")
    nneg = 0.0
    if target_n > 0:
        nneg = float((~valid_np).sum() / target_n)
    nneg = float(np.clip(nneg, 0.0, 1.0))

    new_pos_i, new_pos_j, new_valid = extract_correspondences_from_pts3d(
        view_src,
        view_src,
        target_n_corres=target_n,
        rng=rng,
        ret_xy=True,
        nneg=nneg,
    )

    out_i = _cast_like(new_pos_i, old_pos_i)
    out_j = _cast_like(new_pos_j, old_pos_j)
    out_valid = _cast_like(new_valid, old_valid)
    return (out_i, out_j, out_valid, *extras)


def _pair_is_connected(pair_entry: Any) -> bool:
    if not isinstance(pair_entry, (list, tuple)):
        raise AssertionError("pair_corres entry must be tuple/list.")
    if len(pair_entry) < 2:
        raise AssertionError("pair_corres entry must have at least pos_i,pos_j.")

    if len(pair_entry) >= 3:
        valid = pair_entry[2]
        if torch.is_tensor(valid):
            valid_np = valid.detach().cpu().numpy().astype(bool, copy=False).reshape(-1)
        else:
            valid_np = np.asarray(valid, dtype=bool).reshape(-1)
        if valid_np.size == 0:
            return False
        return bool(valid_np.any())

    pos_i = pair_entry[0]
    if torch.is_tensor(pos_i):
        return int(pos_i.numel()) > 0
    return int(np.asarray(pos_i).size) > 0


def _pair_connected_score(pair_entry: Any) -> int:
    if not isinstance(pair_entry, (list, tuple)):
        raise AssertionError("pair_corres entry must be tuple/list.")
    if len(pair_entry) < 2:
        raise AssertionError("pair_corres entry must have at least pos_i,pos_j.")

    if len(pair_entry) >= 3:
        valid = pair_entry[2]
        if torch.is_tensor(valid):
            valid_np = valid.detach().cpu().numpy().astype(bool, copy=False).reshape(-1)
        else:
            valid_np = np.asarray(valid, dtype=bool).reshape(-1)
        return int(valid_np.sum())

    pos_i = pair_entry[0]
    if torch.is_tensor(pos_i):
        return int(pos_i.shape[0]) if pos_i.ndim > 0 else int(pos_i.numel())
    pos_i_np = np.asarray(pos_i)
    return int(pos_i_np.shape[0]) if pos_i_np.ndim > 0 else int(pos_i_np.size)


def _pair_num_corres(pair_entry: Any) -> int:
    if not isinstance(pair_entry, (list, tuple)):
        raise AssertionError("pair_corres entry must be tuple/list.")
    if len(pair_entry) < 2:
        raise AssertionError("pair_corres entry must have at least pos_i,pos_j.")
    pos_i = pair_entry[0]
    if torch.is_tensor(pos_i):
        if pos_i.ndim != 2 or pos_i.shape[-1] != 2:
            raise AssertionError(f"pair_corres pos_i must be (N,2), got {tuple(pos_i.shape)}")
        return int(pos_i.shape[0])
    pos_i_np = np.asarray(pos_i)
    if pos_i_np.ndim != 2 or pos_i_np.shape[-1] != 2:
        raise AssertionError(f"pair_corres pos_i must be (N,2), got {tuple(pos_i_np.shape)}")
    return int(pos_i_np.shape[0])


def _entry_pos_valid_for_view(pair_entry: Any, view_is_first: bool):
    if not isinstance(pair_entry, (list, tuple)):
        raise AssertionError("pair_corres entry must be tuple/list.")
    if len(pair_entry) < 2:
        raise AssertionError("pair_corres entry must have at least pos_i,pos_j.")

    pos = pair_entry[0] if view_is_first else pair_entry[1]
    if torch.is_tensor(pos):
        pos_np = pos.detach().cpu().numpy()
    else:
        pos_np = np.asarray(pos)
    if pos_np.ndim != 2 or pos_np.shape[1] != 2:
        raise AssertionError(f"pair_corres pos must be (N,2), got {tuple(pos_np.shape)}")

    if len(pair_entry) >= 3:
        valid = pair_entry[2]
        if torch.is_tensor(valid):
            valid_np = valid.detach().cpu().numpy().astype(bool, copy=False).reshape(-1)
        else:
            valid_np = np.asarray(valid, dtype=bool).reshape(-1)
        if valid_np.shape[0] != pos_np.shape[0]:
            raise AssertionError(
                f"pair_corres valid length mismatch: {valid_np.shape[0]} vs {pos_np.shape[0]}"
            )
    else:
        valid_np = np.ones((pos_np.shape[0],), dtype=bool)
    return pos_np, valid_np


def _build_overlap_seeds_for_view(
        pair_corres: dict,
        view_idx: int,
        target_n: int,
        rng: np.random.Generator,
        like_pos: Any,
        like_valid: Any,
):
    if target_n < 0:
        raise AssertionError("target_n must be >= 0")

    out_pos_np = np.zeros((target_n, 2), dtype=np.int64)
    out_valid_np = np.zeros((target_n,), dtype=bool)
    if target_n == 0:
        return _cast_like(out_pos_np, like_pos), _cast_like(out_valid_np, like_valid)

    candidates = []
    for (i, j), entry in pair_corres.items():
        if i == int(view_idx):
            pos_np, valid_np = _entry_pos_valid_for_view(entry, view_is_first=True)
        elif j == int(view_idx):
            pos_np, valid_np = _entry_pos_valid_for_view(entry, view_is_first=False)
        else:
            continue
        if valid_np.any():
            candidates.append(pos_np[valid_np])

    if len(candidates) == 0:
        return _cast_like(out_pos_np, like_pos), _cast_like(out_valid_np, like_valid)

    cand = np.concatenate(candidates, axis=0)
    if cand.shape[0] == 0:
        return _cast_like(out_pos_np, like_pos), _cast_like(out_valid_np, like_valid)

    cand = np.unique(cand, axis=0)
    if cand.shape[0] == 0:
        return _cast_like(out_pos_np, like_pos), _cast_like(out_valid_np, like_valid)

    n_take = min(target_n, int(cand.shape[0]))
    take_idx = rng.choice(int(cand.shape[0]), size=n_take, replace=False)
    out_pos_np[:n_take] = cand[take_idx]
    out_valid_np[:n_take] = True
    return _cast_like(out_pos_np, like_pos), _cast_like(out_valid_np, like_valid)


def _parse_scaffold_dirs(root: Path, scaffold_dir: Any) -> List[Path]:
    if scaffold_dir is None:
        return [root / "shard_all" / "ggptsfm_dlt"]

    parts: List[str] = []
    if isinstance(scaffold_dir, (list, tuple)):
        for item in scaffold_dir:
            s = str(item).strip()
            if s:
                parts.append(s)
    else:
        raw = str(scaffold_dir).strip()
        if not raw:
            raise ValueError("scaffold_dir must not be empty.")
        parts = [p.strip() for p in re.split(r"[+,]", raw) if p.strip()]

    if not parts:
        raise ValueError("scaffold_dir parsed to an empty path list.")
    return [Path(p) for p in parts]


def _parse_optional_scaffold_dir(scaffold_dir: Any) -> Optional[Path]:
    if scaffold_dir is None:
        return None
    raw = str(scaffold_dir).strip()
    if not raw:
        raise ValueError("scaffold_known_intr_dir must not be empty.")
    return Path(raw)


def _assert_ggptsfm_known_intr_metadata(scaffold_blob: dict, *, expected: bool, path: Path) -> None:
    if "ggpt_known_intrinsics" not in scaffold_blob:
        raise AssertionError(
            f"GGPT cache at {path} missing ggpt_known_intrinsics metadata; "
            "regenerate caches with the current precompute_ggptsfm.py."
        )
    actual = bool(scaffold_blob["ggpt_known_intrinsics"])
    if actual != bool(expected):
        raise AssertionError(
            f"GGPT cache at {path} has ggpt_known_intrinsics={actual}, expected {bool(expected)}"
        )


def _assert_ggptsfm_coordinate_metadata(scaffold_blob: dict, *, path: Path) -> None:
    proj2d_coord_frame = scaffold_blob.get("proj2d_coord_frame")
    camera_intrinsics_frame = scaffold_blob.get("camera_intrinsics_frame")
    if proj2d_coord_frame != "original_view":
        raise AssertionError(
            f"GGPT cache at {path} has proj2d_coord_frame={proj2d_coord_frame!r}, "
            "expected 'original_view'; regenerate caches with the current precompute_ggptsfm.py."
        )
    if camera_intrinsics_frame != "original_view":
        raise AssertionError(
            f"GGPT cache at {path} has camera_intrinsics_frame={camera_intrinsics_frame!r}, "
            "expected 'original_view'; regenerate caches with the current precompute_ggptsfm.py."
        )


def _stable_record_fraction(*, seed: int, sample_id: str) -> float:
    digest = hashlib.blake2b(
        f"{int(seed)}::{str(sample_id)}".encode("utf-8"),
        digest_size=8,
    ).digest()
    value = int.from_bytes(digest, byteorder="big", signed=False)
    return float(value) / float(1 << 64)


def _collapse_cache_sequence(seq: List[Any]):
    if len(seq) == 1:
        return seq[0]
    if all(item is None for item in seq):
        return None
    return seq


def _ordered_scaffold_candidates(
        *,
        sample_id: str,
        seed: int,
        base_dir: Path,
        known_intr_dir: Optional[Path],
        known_intr_prob: float,
        fallback_mode: str,
) -> List[tuple[str, Path, bool]]:
    if fallback_mode not in {"none", "alternate_cache", "alternate_cache_then_gt"}:
        raise ValueError(f"unsupported scaffold_fallback_mode={fallback_mode!r}")
    if known_intr_dir is None:
        return [(base_dir.name, base_dir, False)]

    use_known_intr = _stable_record_fraction(seed=seed, sample_id=sample_id) < float(known_intr_prob)
    primary = (known_intr_dir.name, known_intr_dir, True) if use_known_intr else (base_dir.name, base_dir, False)
    alternate = (base_dir.name, base_dir, False) if use_known_intr else (known_intr_dir.name, known_intr_dir, True)
    ordered = [primary]
    if fallback_mode in {"alternate_cache", "alternate_cache_then_gt"}:
        ordered.append(alternate)
    return ordered


def _select_cache_score_variant(cache_entry: Any, score_variant: str):
    if cache_entry is None:
        return None
    selected_entry = dict(cache_entry)
    variant = str(score_variant).strip()
    if variant == "cache_default":
        default_key = selected_entry.get("score_default_key")
        selected_entry["score_selected_key"] = str(default_key) if default_key is not None else "cache_default"
        return selected_entry

    base_score = torch.as_tensor(cache_entry["score"], dtype=torch.float32)
    if variant == "ones":
        selected_entry["score"] = torch.ones_like(base_score)
        selected_entry["score_selected_key"] = "ones"
        return selected_entry

    score = base_score
    default_key = cache_entry.get("score_default_key")
    if variant != str(default_key):
        score_variants = cache_entry.get("score_variants") or {}
        if variant not in score_variants:
            available = sorted(str(k) for k in score_variants.keys())
            raise AssertionError(
                f"cache entry missing requested scaffold_score_variant={variant!r}; available={available}"
            )
        score = torch.as_tensor(score_variants[variant], dtype=torch.float32)
    if score.shape != base_score.shape:
        raise AssertionError(
            f"score variant shape mismatch for {variant!r}: {tuple(score.shape)} vs {tuple(base_score.shape)}"
        )
    selected_entry["score"] = score.contiguous()
    selected_entry["score_selected_key"] = str(variant)
    return selected_entry


def _safe_inf_or_float(x: Any) -> float:
    if x is None:
        x = math.inf
    else:
        x = float(x)
    if x < 0:
        raise ValueError(f"camera filter threshold must be >= 0, got {x}")
    return x


def _as_44(x: Any) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float32)
    if t.shape == (4, 4):
        return t
    if t.shape == (3, 4):
        out = torch.eye(4, dtype=torch.float32)
        out[:3, :] = t
        return out
    raise AssertionError(f"bad camera matrix shape: {tuple(t.shape)}")


def _view_tensor_hw(view: dict) -> Tuple[int, int]:
    img = view.get("img")
    if img is not None:
        img_t = torch.as_tensor(img)
        if img_t.ndim != 3:
            raise AssertionError(f"view img must be 3D, got {tuple(img_t.shape)}")
        if img_t.shape[0] == 3:
            return int(img_t.shape[1]), int(img_t.shape[2])
        return int(img_t.shape[0]), int(img_t.shape[1])
    raise AssertionError("view missing img/true_shape for camera_intrinsics shape checks")


def _view_true_hw(view: dict) -> Tuple[int, int]:
    true_shape = view.get("true_shape")
    if true_shape is not None:
        hw = torch.as_tensor(true_shape).reshape(-1)
        if hw.numel() == 2:
            return int(hw[0].item()), int(hw[1].item())
    return _view_tensor_hw(view)


def _view_is_portrait_source(view: dict) -> bool:
    h, w = _view_true_hw(view)
    return w < h


def _view_hw(view: dict) -> Tuple[int, int]:
    return _view_tensor_hw(view)


def _to_original_view_intrinsics(K: Any, view: dict, *, input_frame: str) -> torch.Tensor:
    K_t = torch.as_tensor(K, dtype=torch.float32).reshape(3, 3)
    true_h, true_w = _view_true_hw(view)
    if input_frame == "view_tensor":
        if _view_is_portrait_source(view):
            K_t = K_t[[1, 0, 2]]
    elif input_frame == "original_view":
        pass
    else:
        raise AssertionError(f"unsupported intrinsics frame: {input_frame!r}")
    K_t = torch.as_tensor(
        normalize_centered_intrinsics_to_opencv(K_t, true_h, true_w),
        dtype=torch.float32,
    ).reshape(3, 3)
    return K_t


def _normalize_intrinsics_for_view(K: Any, view: dict):
    return _to_original_view_intrinsics(K, view, input_frame="original_view")


def _assert_view_camera_intrinsics_centered(view: dict, *, name: str, tol_px: float = 1e-3) -> None:
    H, W = _view_hw(view)
    assert_centered_principal_point(
        view["camera_intrinsics"],
        H,
        W,
        tol_px=float(tol_px),
        name=f"{name} camera_intrinsics",
    )


def _normalize_cache_camera_intrinsics(entry: Any, view: dict) -> Any:
    if isinstance(entry, dict) is False:
        return entry
    K = entry.get("camera_intrinsics")
    if K is None:
        return entry
    out = dict(entry)
    out["camera_intrinsics"] = _normalize_intrinsics_for_view(K, view)
    return out

def _cache_camera_pass_flags(
        views: List[dict],
        sfm_cache: List[Any],
        *,
        pred_intrinsics_frame: str,
        max_fov_error_deg: float,
        max_pose_rot_error_deg: float,
        max_pose_trans_error_deg: float,
) -> Tuple[Optional[Tuple[bool, bool]], str]:
    pred_K = []
    pred_w2c = []
    gt_K = []
    gt_w2c = []
    heights = []
    widths = []
    for view, entry in zip(views, sfm_cache):
        if entry is None:
            return None, "missing cache entry"
        K_pred = entry.get("camera_intrinsics")
        w2c_pred = entry.get("cam_from_world")
        if K_pred is None or w2c_pred is None:
            return None, "cache missing camera_intrinsics/cam_from_world"
        H, W = _view_true_hw(view)
        pred_K.append(_to_original_view_intrinsics(K_pred, view, input_frame=pred_intrinsics_frame))
        pred_w2c.append(_as_44(w2c_pred))
        gt_K.append(_to_original_view_intrinsics(view["camera_intrinsics"], view, input_frame="view_tensor"))
        gt_w2c.append(torch.linalg.inv(torch.as_tensor(view["camera_pose"], dtype=torch.float32).reshape(4, 4)))
        heights.append(float(H))
        widths.append(float(W))
    return camera_pass_flags_from_tensors(
        torch.stack(pred_K, dim=0),
        torch.stack(pred_w2c, dim=0),
        torch.stack(gt_K, dim=0),
        torch.stack(gt_w2c, dim=0),
        heights=np.asarray(heights, dtype=np.float32),
        widths=np.asarray(widths, dtype=np.float32),
        max_fov_error_deg=max_fov_error_deg,
        max_pose_rot_error_deg=max_pose_rot_error_deg,
        max_pose_trans_error_deg=max_pose_trans_error_deg,
    )


def _filter_bad_cache_cameras(
        views: List[dict],
        sfm_cache: List[Any],
        *,
        pred_intrinsics_frame: str,
        max_fov_error_deg: float,
        max_pose_rot_error_deg: float,
        max_pose_trans_error_deg: float,
) -> Tuple[bool, str]:
    if not np.isfinite(max_fov_error_deg) and not np.isfinite(max_pose_rot_error_deg) and not np.isfinite(max_pose_trans_error_deg):
        return False, ""

    flags, reason = _cache_camera_pass_flags(
        views,
        sfm_cache,
        pred_intrinsics_frame=pred_intrinsics_frame,
        max_fov_error_deg=max_fov_error_deg,
        max_pose_rot_error_deg=max_pose_rot_error_deg,
        max_pose_trans_error_deg=max_pose_trans_error_deg,
    )
    if flags is None:
        return True, reason
    intr_ok, pose_ok = flags
    if not intr_ok:
        return True, f"intrinsics failed ({reason})"
    if not pose_ok:
        return True, f"pose failed ({reason})"

    return False, ""


class PrecomputedDataset(torch.utils.data.Dataset):
    """2-view dataset backed by precomputed multi-view samples."""

    def __init__(
            self,
            ROOT: str,
            *,
            num_views: int = 2,
            pair_sampling: str = "random",
            seed: int = 0,
            index_path: Optional[str] = None,
            scaffold_dir: Optional[str] = None,
            scaffold_known_intr_dir: Optional[str] = None,
            scaffold_known_intr_prob: float = 0.0,
            use_scaffold: bool = True,
            allow_missing_scaffold: bool = True,
            require_connected_pair: bool = True,
            aug_monocular: float = 0.0,
            scaffold_score_variant: str = "cache_default",
            scaffold_filter_max_fov_error_deg: Optional[float] = None,
            scaffold_filter_max_pose_rot_error_deg: Optional[float] = None,
            scaffold_filter_max_pose_trans_error_deg: Optional[float] = None,
            scaffold_filter_action: str = "drop_cache",
            scaffold_fallback_mode: str = "none",
    ) -> None:
        if num_views != 2:
            raise ValueError("PrecomputedDataset supports num_views=2 only.")
        self.root = Path(ROOT)
        self.index_path = Path(index_path) if index_path else (self.root / "index.jsonl")
        if not self.index_path.exists():
            raise FileNotFoundError(f"Missing index.jsonl at {self.index_path}")

        with self.index_path.open("r", encoding="utf-8") as f:
            self.records = [json.loads(line) for line in f if line.strip()]
        self.pair_sampling = pair_sampling
        if self.pair_sampling not in ("random", "first"):
            raise ValueError("pair_sampling must be 'random' or 'first'.")

        self.seed = int(seed)
        self.epoch = 0

        self.use_scaffold = bool(use_scaffold)
        self.allow_missing_scaffold = bool(allow_missing_scaffold)
        self.require_connected_pair = bool(require_connected_pair)
        self.scaffold_dirs = _parse_scaffold_dirs(self.root, scaffold_dir)
        self.scaffold_dir = self.scaffold_dirs[0]
        self.scaffold_known_intr_dir = _parse_optional_scaffold_dir(scaffold_known_intr_dir)
        self.scaffold_known_intr_prob = float(scaffold_known_intr_prob)
        self._cache_load_warning_count = 0
        self._cache_filter_warning_count = 0
        self._cache_warning_limit = int(os.environ.get("SCAFFOLD3D_CACHE_WARNING_LIMIT", "20"))
        self._scaffold_filter_action = str(scaffold_filter_action).strip()
        self._scaffold_fallback_mode = str(scaffold_fallback_mode).strip()
        self.aug_monocular = float(aug_monocular)
        self.scaffold_score_variant = str(scaffold_score_variant).strip()
        self.scaffold_filter_max_fov_error_deg = _safe_inf_or_float(scaffold_filter_max_fov_error_deg)
        self.scaffold_filter_max_pose_rot_error_deg = _safe_inf_or_float(scaffold_filter_max_pose_rot_error_deg)
        self.scaffold_filter_max_pose_trans_error_deg = _safe_inf_or_float(scaffold_filter_max_pose_trans_error_deg)
        if not (0.0 <= self.aug_monocular <= 1.0):
            raise ValueError("aug_monocular must be in [0, 1].")
        if not (0.0 <= self.scaffold_known_intr_prob <= 1.0):
            raise ValueError("scaffold_known_intr_prob must be in [0, 1].")
        if not self.use_scaffold and (self.scaffold_known_intr_dir is not None or self.scaffold_known_intr_prob > 0.0):
            raise ValueError("scaffold_known_intr_* options require use_scaffold=True")
        if self.scaffold_known_intr_dir is None and self.scaffold_known_intr_prob > 0.0:
            raise ValueError("scaffold_known_intr_prob > 0 requires scaffold_known_intr_dir")
        if self.scaffold_known_intr_dir is not None and len(self.scaffold_dirs) != 1:
            raise ValueError("scaffold_known_intr_dir requires exactly one base scaffold_dir")
        if self._scaffold_filter_action not in {"drop_cache", "keep_cache"}:
            raise ValueError(f"unsupported scaffold_filter_action={self._scaffold_filter_action!r}")
        if self._scaffold_fallback_mode not in {"none", "alternate_cache", "alternate_cache_then_gt"}:
            raise ValueError(f"unsupported scaffold_fallback_mode={self._scaffold_fallback_mode!r}")
        if self._scaffold_fallback_mode != "none" and len(self.scaffold_dirs) != 1:
            raise ValueError("scaffold_fallback_mode currently requires exactly one base scaffold_dir")
        if self.use_scaffold:
            for scaffold_dir_i in self.scaffold_dirs:
                if not scaffold_dir_i.is_dir():
                    raise FileNotFoundError(
                        f"Configured scaffold_dir does not exist: {scaffold_dir_i}"
                    )
            if self.scaffold_known_intr_dir is not None and not self.scaffold_known_intr_dir.is_dir():
                raise FileNotFoundError(
                    f"Configured scaffold_known_intr_dir does not exist: {self.scaffold_known_intr_dir}"
                )

        meta = json.loads((self.root / "index_meta.json").read_text(encoding="utf-8"))
        self.block_size = int(meta["batch_size"])
        self.block_bounds = [
            (b * self.block_size, (b + 1) * self.block_size)
            for b in range(len(self.records) // self.block_size)
        ]
        self.block_signatures = []
        for start, end in self.block_bounds:
            sig0 = _shape_signature_from_record(self.records[start])
            for i in range(start + 1, end):
                sig_i = _shape_signature_from_record(self.records[i])
                if sig_i != sig0:
                    raise AssertionError(
                        f"mixed shapes within manifest block [{start}, {end}): {sig0} vs {sig_i}"
                    )
            self.block_signatures.append(sig0)

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + (self.epoch * 1_000_003) + int(idx))
        rec = self.records[idx]
        sample_path = self.root / rec["sample_path"]
        sample = torch.load(sample_path, map_location="cpu", weights_only=False)
        views = sample["views"]
        pair_corres = sample.get("pair_corres") or {}
        if not pair_corres:
            raise ValueError(f"Sample {rec['sample_path']} missing pair_corres")

        all_pair_keys = list(pair_corres.keys())
        pair_keys = all_pair_keys
        if self.require_connected_pair:
            connected_pair_keys = [k for k in all_pair_keys if _pair_is_connected(pair_corres[k])]
            if len(connected_pair_keys) > 0:
                pair_keys = connected_pair_keys
            else:
                best_score = max(_pair_connected_score(pair_corres[k]) for k in all_pair_keys)
                if best_score > 0:
                    pair_keys = [k for k in all_pair_keys if _pair_connected_score(pair_corres[k]) == best_score]
        if self.pair_sampling == "first":
            pair_key = sorted(pair_keys)[0]
        else:
            pair_key = pair_keys[rng.integers(0, len(pair_keys))]
        i, j = pair_key

        view_i = _clone_tree(dict(views[i]))
        view_j = _clone_tree(dict(views[j]))
        _assert_view_camera_intrinsics_centered(view_i, name=f"{sample_path} view[{i}]")
        _assert_view_camera_intrinsics_centered(view_j, name=f"{sample_path} view[{j}]")
        pair_entry = _clone_tree(pair_corres[(i, j)])
        target_n = _pair_num_corres(pair_entry)
        if len(pair_entry) >= 3:
            valid_like = pair_entry[2]
        else:
            valid_like = np.zeros((target_n,), dtype=bool)
        overlap_i_proj, overlap_i_valid = _build_overlap_seeds_for_view(
            pair_corres=pair_corres,
            view_idx=i,
            target_n=target_n,
            rng=rng,
            like_pos=pair_entry[0],
            like_valid=valid_like,
        )
        overlap_j_proj, overlap_j_valid = _build_overlap_seeds_for_view(
            pair_corres=pair_corres,
            view_idx=j,
            target_n=target_n,
            rng=rng,
            like_pos=pair_entry[1],
            like_valid=valid_like,
        )
        view_i["gt_overlap_proj2d"] = overlap_i_proj
        view_i["gt_overlap_valid"] = overlap_i_valid
        view_j["gt_overlap_proj2d"] = overlap_j_proj
        view_j["gt_overlap_valid"] = overlap_j_valid

        if self.use_scaffold:
            selected_candidates: List[tuple[str, Path, bool]]
            if self._scaffold_fallback_mode == "none":
                selected_scaffold_dirs = self.scaffold_dirs
                if self.scaffold_known_intr_dir is not None:
                    selected_candidates = _ordered_scaffold_candidates(
                        sample_id=str(sample["id_str"]),
                        seed=self.seed,
                        base_dir=self.scaffold_dir,
                        known_intr_dir=self.scaffold_known_intr_dir,
                        known_intr_prob=self.scaffold_known_intr_prob,
                        fallback_mode="none",
                    )
                    selected_scaffold_dirs = [selected_candidates[0][1]]
                else:
                    selected_candidates = [(scaffold_dir.name, scaffold_dir, False) for scaffold_dir in selected_scaffold_dirs]
            else:
                selected_candidates = _ordered_scaffold_candidates(
                    sample_id=str(sample["id_str"]),
                    seed=self.seed,
                    base_dir=self.scaffold_dir,
                    known_intr_dir=self.scaffold_known_intr_dir,
                    known_intr_prob=self.scaffold_known_intr_prob,
                    fallback_mode=self._scaffold_fallback_mode,
                )
            cache_i_seq = []
            cache_j_seq = []
            selected_source = "none"
            selected_reason = ""
            selected_cache_path = ""
            fallback_to_gt = False
            if self._scaffold_fallback_mode == "none" and self.scaffold_known_intr_dir is None and len(selected_candidates) > 1:
                for source_name, scaffold_dir, expected_known_intr in selected_candidates:
                    del source_name
                    del expected_known_intr
                    scaffold_path = scaffold_dir / f"{sample['id_str']}.pt"
                    cache_i = None
                    cache_j = None
                    if scaffold_path.exists():
                        try:
                            scaffold_blob = torch.load(scaffold_path, map_location="cpu")
                            _assert_ggptsfm_coordinate_metadata(scaffold_blob, path=scaffold_path)
                            pred_intrinsics_frame = scaffold_blob["camera_intrinsics_frame"]
                            sfm_cache = scaffold_blob["sfm_cache"]
                            should_filter, filter_reason = _filter_bad_cache_cameras(
                                views=views,
                                sfm_cache=sfm_cache,
                                pred_intrinsics_frame=pred_intrinsics_frame,
                                max_fov_error_deg=self.scaffold_filter_max_fov_error_deg,
                                max_pose_rot_error_deg=self.scaffold_filter_max_pose_rot_error_deg,
                                max_pose_trans_error_deg=self.scaffold_filter_max_pose_trans_error_deg,
                            )
                            if should_filter:
                                self._cache_filter_warning_count += 1
                                if self._cache_filter_warning_count <= self._cache_warning_limit:
                                    print(
                                        "WARNING:::precomputed-scaffold cache-filtered "
                                        f"count={self._cache_filter_warning_count} sample={sample['id_str']} "
                                        f"path={scaffold_path} reason={filter_reason}"
                                    )
                                if self._cache_filter_warning_count == (self._cache_warning_limit + 1):
                                    print(
                                        "WARNING:::precomputed-scaffold cache-filtered "
                                        f"further warnings suppressed after {self._cache_warning_limit} events."
                                    )
                                if self._scaffold_filter_action == "drop_cache":
                                    cache_i_seq.append(None)
                                    cache_j_seq.append(None)
                                    continue
                            cache_i = _select_cache_score_variant(sfm_cache[i], self.scaffold_score_variant)
                            cache_j = _select_cache_score_variant(sfm_cache[j], self.scaffold_score_variant)
                            cache_i = _normalize_cache_camera_intrinsics(cache_i, view_i)
                            cache_j = _normalize_cache_camera_intrinsics(cache_j, view_j)
                        except Exception as e:
                            if not self.allow_missing_scaffold:
                                raise RuntimeError(
                                    f"Failed to load GGPT-SfM output at {scaffold_path} for sample {sample['id_str']}"
                                ) from e
                            self._cache_load_warning_count += 1
                            if self._cache_load_warning_count <= self._cache_warning_limit:
                                print(
                                    "WARNING:::precomputed-scaffold cache-load-failed "
                                    f"count={self._cache_load_warning_count} sample={sample['id_str']} "
                                    f"path={scaffold_path} err={type(e).__name__}: {e}"
                                )
                            if self._cache_load_warning_count == (self._cache_warning_limit + 1):
                                print(
                                    "WARNING:::precomputed-scaffold cache-load-failed "
                                    f"further warnings suppressed after {self._cache_warning_limit} events."
                                )
                    elif not self.allow_missing_scaffold:
                        raise FileNotFoundError(f"Missing GGPT-SfM output: {scaffold_path}")
                    cache_i_seq.append(cache_i)
                    cache_j_seq.append(cache_j)
                view_i["scaffold_cache"] = _collapse_cache_sequence(cache_i_seq)
                view_j["scaffold_cache"] = _collapse_cache_sequence(cache_j_seq)
                view_i["scaffold_selected_source"] = ""
                view_j["scaffold_selected_source"] = ""
                view_i["scaffold_selected_reason"] = ""
                view_j["scaffold_selected_reason"] = ""
                view_i["scaffold_selected_cache_path"] = ""
                view_j["scaffold_selected_cache_path"] = ""
                view_i["scaffold_fallback_to_gt"] = False
                view_j["scaffold_fallback_to_gt"] = False
            else:
                for source_name, scaffold_dir, expected_known_intr in selected_candidates:
                    scaffold_path = scaffold_dir / f"{sample['id_str']}.pt"
                    cache_i = None
                    cache_j = None
                    if scaffold_path.exists():
                        try:
                            scaffold_blob = torch.load(scaffold_path, map_location="cpu")
                            if self.scaffold_known_intr_dir is not None:
                                _assert_ggptsfm_known_intr_metadata(
                                    scaffold_blob,
                                    expected=expected_known_intr,
                                    path=scaffold_path,
                                )
                            _assert_ggptsfm_coordinate_metadata(scaffold_blob, path=scaffold_path)
                            pred_intrinsics_frame = scaffold_blob["camera_intrinsics_frame"]
                            sfm_cache = scaffold_blob["sfm_cache"]
                            should_filter, filter_reason = _filter_bad_cache_cameras(
                                views=views,
                                sfm_cache=sfm_cache,
                                pred_intrinsics_frame=pred_intrinsics_frame,
                                max_fov_error_deg=self.scaffold_filter_max_fov_error_deg,
                                max_pose_rot_error_deg=self.scaffold_filter_max_pose_rot_error_deg,
                                max_pose_trans_error_deg=self.scaffold_filter_max_pose_trans_error_deg,
                            )
                            if should_filter:
                                self._cache_filter_warning_count += 1
                                if self._cache_filter_warning_count <= self._cache_warning_limit:
                                    print(
                                        "WARNING:::precomputed-scaffold cache-filtered "
                                        f"count={self._cache_filter_warning_count} sample={sample['id_str']} "
                                        f"path={scaffold_path} reason={filter_reason}"
                                    )
                                if self._cache_filter_warning_count == (self._cache_warning_limit + 1):
                                    print(
                                        "WARNING:::precomputed-scaffold cache-filtered "
                                        f"further warnings suppressed after {self._cache_warning_limit} events."
                                    )
                                if self._scaffold_filter_action == "drop_cache":
                                    selected_reason = str(filter_reason)
                                    continue
                            cache_i = _select_cache_score_variant(sfm_cache[i], self.scaffold_score_variant)
                            cache_j = _select_cache_score_variant(sfm_cache[j], self.scaffold_score_variant)
                            cache_i = _normalize_cache_camera_intrinsics(cache_i, view_i)
                            cache_j = _normalize_cache_camera_intrinsics(cache_j, view_j)
                            cache_i_seq.append(cache_i)
                            cache_j_seq.append(cache_j)
                            selected_source = source_name
                            selected_reason = ""
                            selected_cache_path = str(scaffold_path)
                            break
                        except Exception as e:
                            if not self.allow_missing_scaffold:
                                raise RuntimeError(
                                    f"Failed to load GGPT-SfM output at {scaffold_path} for sample {sample['id_str']}"
                                ) from e

                            self._cache_load_warning_count += 1
                            if self._cache_load_warning_count <= self._cache_warning_limit:
                                print(
                                    "WARNING:::precomputed-scaffold cache-load-failed "
                                    f"count={self._cache_load_warning_count} sample={sample['id_str']} "
                                    f"path={scaffold_path} err={type(e).__name__}: {e}"
                                )
                            if self._cache_load_warning_count == (self._cache_warning_limit + 1):
                                print(
                                    "WARNING:::precomputed-scaffold cache-load-failed "
                                    f"further warnings suppressed after {self._cache_warning_limit} events."
                                )
                            selected_reason = f"{type(e).__name__}: {e}"
                            continue
                    else:
                        if not self.allow_missing_scaffold:
                            raise FileNotFoundError(f"Missing GGPT-SfM output: {scaffold_path}")
                        selected_reason = f"missing cache: {scaffold_path}"
                        continue

                if len(cache_i_seq) == 0:
                    if self._scaffold_fallback_mode == "alternate_cache_then_gt":
                        fallback_to_gt = True
                        selected_source = "gt_fallback"
                    cache_i_seq.append(None)
                    cache_j_seq.append(None)

                view_i["scaffold_cache"] = _collapse_cache_sequence(cache_i_seq)
                view_j["scaffold_cache"] = _collapse_cache_sequence(cache_j_seq)
                view_i["scaffold_selected_source"] = selected_source
                view_j["scaffold_selected_source"] = selected_source
                view_i["scaffold_selected_reason"] = selected_reason
                view_j["scaffold_selected_reason"] = selected_reason
                view_i["scaffold_selected_cache_path"] = selected_cache_path
                view_j["scaffold_selected_cache_path"] = selected_cache_path
                view_i["scaffold_fallback_to_gt"] = bool(fallback_to_gt)
                view_j["scaffold_fallback_to_gt"] = bool(fallback_to_gt)

        if self.aug_monocular > 0.0 and float(rng.random()) < self.aug_monocular:
            src = int(rng.integers(0, 2))
            src_view = view_i if src == 0 else view_j
            view_i = _clone_tree(src_view)
            view_j = _clone_tree(src_view)
            pair_entry = _build_monocular_pair_corres(view_i, pair_entry, rng)
            if len(pair_entry) >= 3:
                mono_valid = _clone_tree(pair_entry[2])
            else:
                mono_n = _pair_num_corres(pair_entry)
                mono_valid = np.ones((mono_n,), dtype=bool)
            view_i["gt_overlap_proj2d"] = _clone_tree(pair_entry[0])
            view_i["gt_overlap_valid"] = _clone_tree(mono_valid)
            view_j["gt_overlap_proj2d"] = _clone_tree(pair_entry[1])
            view_j["gt_overlap_valid"] = _clone_tree(mono_valid)

        return [view_i, view_j], {(0, 1): pair_entry}

    def make_sampler(self, batch_size, shuffle=True, world_size=1, rank=0, drop_last=True):
        if not shuffle:
            raise NotImplementedError("PrecomputedDataset requires shuffle=True.")
        return _ChunkSampler(
            block_bounds=self.block_bounds,
            block_signatures=self.block_signatures,
            block_size=self.block_size,
            batch_size=batch_size,
            world_size=world_size,
            rank=rank,
            drop_last=drop_last,
            seed=self.seed,
        )


class _ChunkSampler(torch.utils.data.Sampler):
    def __init__(
            self,
            block_bounds: List[Tuple[int, int]],
            block_signatures: List[Tuple],
            block_size: int,
            batch_size: int,
            world_size: int,
            rank: int,
            drop_last: bool,
            seed: int,
    ) -> None:
        self.block_bounds = block_bounds
        self.block_signatures = block_signatures
        self.block_size = int(block_size)
        self.batch_size = int(batch_size)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = None
        if len(self.block_signatures) != len(self.block_bounds):
            raise AssertionError("block_signatures length mismatch")

        if self.block_size % self.batch_size != 0:
            raise ValueError("batch_size must divide manifest batch_size for block sampling.")

        self.chunks_per_block = self.block_size // self.batch_size
        self.total_chunks = len(self.block_bounds) * self.chunks_per_block
        if self.drop_last:
            self.total_chunks_trim = (self.total_chunks // self.world_size) * self.world_size
        else:
            self.total_chunks_trim = math.ceil(self.total_chunks / self.world_size) * self.world_size
        self.chunks_per_rank = self.total_chunks_trim // self.world_size

    def __len__(self):
        return self.chunks_per_rank * self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        if self.epoch is None:
            assert self.world_size == 1 and self.rank == 0, "use set_epoch() if distributed"
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
        else:
            seed = self.epoch + 777 + self.seed
        rng = np.random.default_rng(seed=seed)

        block_ids_by_sig = {}
        for block_id, sig in enumerate(self.block_signatures):
            block_ids_by_sig.setdefault(sig, []).append(block_id)

        chunks: List[np.ndarray] = []
        for block_ids in block_ids_by_sig.values():
            rng.shuffle(block_ids)
            sig_idxs = []
            for block_id in block_ids:
                start, end = self.block_bounds[block_id]
                idxs = np.arange(start, end, dtype=np.int64)
                rng.shuffle(idxs)
                sig_idxs.append(idxs)
            sig_idxs = np.concatenate(sig_idxs, axis=0)
            rng.shuffle(sig_idxs)
            n_full = (sig_idxs.shape[0] // self.batch_size) * self.batch_size
            if n_full == 0:
                continue
            sig_chunks = sig_idxs[:n_full].reshape(-1, self.batch_size)
            chunks.extend(sig_chunks)

        rng.shuffle(chunks)

        if self.total_chunks_trim < len(chunks):
            chunks = chunks[: self.total_chunks_trim]
        elif self.total_chunks_trim > len(chunks):
            pad = self.total_chunks_trim - len(chunks)
            if not chunks:
                return
            n_repeats = math.ceil(pad / len(chunks))
            chunks.extend((chunks * n_repeats)[:pad])

        chunks = chunks[self.rank: self.total_chunks_trim: self.world_size]
        for chunk in chunks:
            for i in chunk:
                yield int(i)

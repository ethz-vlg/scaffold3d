#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ggpt_evaluation.dataloader.extracted import ExtractedDataset
from ggpt_evaluation.dataset_specs import DATASETS
from ggpt_evaluation.methods import (
    EstimateDepthRunner,
    GgptPipelineRunner,
    ModelRunner,
    MvsAnywhereRunner,
    VggtRunner,
    _assert_batch_intrinsics_centered,
    _build_stride_center_eval_mask,
    _parse_ggpt_model_name,
    _resize_intrinsics_center_pp,
    _resize_rgb_hw_last_lanczos,
    _sanitize_path_component,
    _torch_save_atomic,
)
from ggpt_evaluation.metrics import (
    _compute_camera_metrics,
    _compute_overlap_bin_point_metrics,
    _compute_scene_depth_quality_metrics,
    eval_points,
)
from ggpt_evaluation.utils.geometry import unproject_depth_map_to_point_map_torch
from ggpt_evaluation.utils.cache_fingerprint import checkpoint_version
from ggpt_evaluation.utils.gt_overlap import compute_gt_overlap_counts as _compute_gt_overlap_counts
from ggpt_evaluation.viz import (
    save_scene_rrd_chunk as _save_scene_rrd_chunk,
    log_ggpt_eval_old_style as _viz_log_ggpt_eval_old_style,
)
from ggpt_evaluation.iterative_mast3r import (
    IterativeGgptSfmRunner,
    IterativePointmapRunner,
    IterativeSelfBootstrapRunner,
)


def _normalize_protocol(shared_eval_mask_mode: str | None) -> str:
    if shared_eval_mask_mode is None:
        return "dense"
    mode = str(shared_eval_mask_mode).strip().lower()
    if mode == "dense":
        return "dense"
    if mode == "stride4":
        return "stride4"
    raise ValueError(f"unsupported shared_eval_mask_mode={shared_eval_mask_mode!r}; expected None, 'dense', or 'stride4'")


def _normalize_external_model_name(model_name: str) -> str:
    aliases = {
        "map_anything": "mapanything",
        "map_anything_noposes": "mapanything_noposes",
    }
    return aliases.get(str(model_name), str(model_name))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def _scene_errormap_output_path(
        *,
        output_dir: str | None,
        dataset_name: str,
        seq_name: str,
        model_name: str,
) -> Path | None:
    if output_dir is None:
        return None
    if os.environ.get("GGPT_SAVE_ERRORMAPS", "0") != "1":
        return None
    chunk_dir = Path(output_dir) / "ggpt_eval_chunks" / str(dataset_name)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    return chunk_dir / f"ggpt_eval__{dataset_name}__{seq_name}__{model_name}.ply"


def _target_eval_hw_518_width_14_multiple(height: int, width: int) -> tuple[int, int]:
    target_h = int(
        round((518.0 * float(height) / float(width)) / 14.0) * 14
    )
    target_h = max(14, int(target_h))
    return int(target_h), 518


def _resize_and_center_crop_to_fixed(
        img: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        target_w: int = 512,
        target_h: int = 384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = img.shape[:2]
    if K.shape != (3, 3):
        raise AssertionError(f"expected intrinsics [3,3], got {tuple(K.shape)}")
    scale = max(float(target_w) / float(W), float(target_h) / float(H))
    new_w = int(np.ceil(float(W) * scale))
    new_h = int(np.ceil(float(H) * scale))
    if (new_w - target_w) % 2 != 0:
        new_w += 1
    if (new_h - target_h) % 2 != 0:
        new_h += 1
    if new_w < target_w or new_h < target_h:
        raise AssertionError(
            f"resize produced smaller image ({new_w}x{new_h}) than target ({target_w}x{target_h})"
        )
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    depth_resized = cv2.resize(depth, (new_w, new_h), interpolation=cv2.INTER_NEAREST_EXACT)

    sx = float(new_w) / float(W)
    sy = float(new_h) / float(H)
    K_new = K.copy()
    K_new[0, :] *= sx
    K_new[1, :] *= sy
    K_new[0, 2] = K_new[0, 2] + 0.5 * (sx - 1.0)
    K_new[1, 2] = K_new[1, 2] + 0.5 * (sy - 1.0)

    left = int((new_w - target_w) // 2)
    top = int((new_h - target_h) // 2)
    right = left + int(target_w)
    bottom = top + int(target_h)
    img_crop = img_resized[top:bottom, left:right]
    depth_crop = depth_resized[top:bottom, left:right]
    if img_crop.shape[:2] != (target_h, target_w):
        raise AssertionError(
            f"unexpected crop shape {img_crop.shape[:2]} for target ({target_h}, {target_w})"
        )
    K_new[0, 2] -= float(left)
    K_new[1, 2] -= float(top)
    return img_crop, depth_crop, K_new


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name, "1" if default else "0").strip().lower()
    return value in {"1", "true", "yes", "y", "on"}


def _center_crop_images_to_eval_aspect(
        images: torch.Tensor,
        *,
        target_w: int = 512,
        target_h: int = 384,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if images.ndim != 4 or int(images.shape[-1]) != 3:
        raise ValueError(f"expected images [V,H,W,3], got {tuple(images.shape)}")
    src_h = int(images.shape[1])
    src_w = int(images.shape[2])
    target_aspect = float(target_w) / float(target_h)
    src_aspect = float(src_w) / float(src_h)
    if src_aspect > target_aspect:
        crop_h = src_h
        crop_w = max(1, min(src_w, int(round(float(src_h) * target_aspect))))
    else:
        crop_w = src_w
        crop_h = max(1, min(src_h, int(round(float(src_w) / target_aspect))))
    left = int((src_w - crop_w) // 2)
    top = int((src_h - crop_h) // 2)
    cropped = images[:, top:top + crop_h, left:left + crop_w, :].contiguous()
    meta = {
        "source_hw": [src_h, src_w],
        "crop_top_left_hw": [top, left],
        "crop_hw": [crop_h, crop_w],
        "target_eval_hw": [int(target_h), int(target_w)],
    }
    return cropped, meta


def _preprocess_batch_to_ggpt_518(batch: Dict[str, Any]) -> tuple[Dict[str, Any], str]:
    images = torch.as_tensor(batch["images"]).float().contiguous()
    depths = torch.as_tensor(batch["depths"]).float().contiguous()
    intrinsics = torch.as_tensor(batch["intrinsics"]).float().contiguous()
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected images [V,H,W,3], got {tuple(images.shape)}")
    if depths.ndim != 3:
        raise ValueError(f"expected depths [V,H,W], got {tuple(depths.shape)}")
    if intrinsics.ndim != 3 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(f"expected intrinsics [V,3,3], got {tuple(intrinsics.shape)}")
    src_h = int(images.shape[1])
    src_w = int(images.shape[2])
    dst_h, dst_w = _target_eval_hw_518_width_14_multiple(src_h, src_w)
    if (dst_h, dst_w) != (src_h, src_w):
        images = _resize_rgb_hw_last_lanczos(images, dst_h, dst_w)
        depths = F.interpolate(depths.unsqueeze(1), size=(dst_h, dst_w), mode="nearest")[:, 0]
        intrinsics = _resize_intrinsics_center_pp(intrinsics, src_h, src_w, dst_h, dst_w)
    out = dict(batch)
    out["images"] = images
    out["depths"] = depths
    out["intrinsics"] = intrinsics
    out["point_masks"] = depths > 1e-5
    return out, "ggpt_518_w518_h14"


def _preprocess_batch_to_mast3r_512x384(batch: Dict[str, Any]) -> tuple[Dict[str, Any], str]:
    images = torch.as_tensor(batch["images"]).float().contiguous()
    depths = torch.as_tensor(batch["depths"]).float().contiguous()
    intrinsics = torch.as_tensor(batch["intrinsics"]).float().contiguous()
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected images [V,H,W,3], got {tuple(images.shape)}")
    if depths.ndim != 3:
        raise ValueError(f"expected depths [V,H,W], got {tuple(depths.shape)}")
    if intrinsics.ndim != 3 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(f"expected intrinsics [V,3,3], got {tuple(intrinsics.shape)}")
    images_np = (images.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    depths_np = depths.cpu().numpy()
    intrinsics_np = intrinsics.cpu().numpy()
    proc_images = []
    proc_depths = []
    proc_intrinsics = []
    for view_idx in range(int(images_np.shape[0])):
        img_v, dep_v, K_v = _resize_and_center_crop_to_fixed(
            img=images_np[view_idx],
            depth=depths_np[view_idx],
            K=intrinsics_np[view_idx].copy(),
            target_w=512,
            target_h=384,
        )
        proc_images.append(img_v)
        proc_depths.append(dep_v)
        proc_intrinsics.append(K_v)
    out = dict(batch)
    if _env_flag("GGPT_ROMAV2_FULLRES_MATCHING", default=False):
        out["romav2_fullres_images"], out["romav2_fullres_meta"] = _center_crop_images_to_eval_aspect(images)
    out["images"] = torch.from_numpy(np.stack(proc_images)).float() / 255.0
    out["depths"] = torch.from_numpy(np.stack(proc_depths)).float()
    out["intrinsics"] = torch.from_numpy(np.stack(proc_intrinsics)).float()
    out["point_masks"] = out["depths"] > 1e-5
    return out, "mast3r_512x384"


def _preprocess_batch_fullres(batch: Dict[str, Any]) -> tuple[Dict[str, Any], str]:
    images = torch.as_tensor(batch["images"]).float().contiguous()
    depths = torch.as_tensor(batch["depths"]).float().contiguous()
    intrinsics = torch.as_tensor(batch["intrinsics"]).float().contiguous()
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected images [V,H,W,3], got {tuple(images.shape)}")
    if depths.ndim != 3:
        raise ValueError(f"expected depths [V,H,W], got {tuple(depths.shape)}")
    if intrinsics.ndim != 3 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(f"expected intrinsics [V,3,3], got {tuple(intrinsics.shape)}")
    out = dict(batch)
    out["images"] = images
    out["depths"] = depths
    out["intrinsics"] = intrinsics
    out["point_masks"] = depths > 1e-5
    return out, "fullres"


def _preprocess_eval_batch(batch: Dict[str, Any], *, eval_preprocess: str) -> tuple[Dict[str, Any], str]:
    mode = str(eval_preprocess)
    if mode == "ggpt_518":
        return _preprocess_batch_to_ggpt_518(batch)
    if mode == "mast3r_512x384":
        return _preprocess_batch_to_mast3r_512x384(batch)
    if mode == "fullres":
        return _preprocess_batch_fullres(batch)
    raise AssertionError(f"unreachable eval_preprocess mode: {mode}")


def _scene_ordinals_from_env() -> list[int] | None:
    scene_ordinals = None
    scene_ordinals_env = os.environ.get("GGPT_SCENE_ORDINALS", "").strip()
    if scene_ordinals_env:
        scene_ordinals = [int(x.strip()) for x in scene_ordinals_env.split(",") if x.strip()]
        if not scene_ordinals:
            raise ValueError("GGPT_SCENE_ORDINALS was set but empty after parsing.")
        if any(x <= 0 for x in scene_ordinals):
            raise ValueError(f"GGPT_SCENE_ORDINALS must contain positive 1-based ordinals, got {scene_ordinals}")
    return scene_ordinals


def _rerun_scene_ordinals_from_env() -> list[int] | None:
    rerun_scene_ordinals_env = os.environ.get("GGPT_RERUN_SCENE_ORDINALS", "").strip()
    if not rerun_scene_ordinals_env:
        return None
    rerun_scene_ordinals = [int(x.strip()) for x in rerun_scene_ordinals_env.split(",") if x.strip()]
    if not rerun_scene_ordinals:
        raise ValueError("GGPT_RERUN_SCENE_ORDINALS was set but empty after parsing.")
    if any(x <= 0 for x in rerun_scene_ordinals):
        raise ValueError(
            f"GGPT_RERUN_SCENE_ORDINALS must contain positive 1-based ordinals, got {rerun_scene_ordinals}"
        )
    return rerun_scene_ordinals


_PI3X_BASED_INIT_BACKENDS = (
    "pi3x",
    "pi3x_with_pi3x_dlt",
    "pi3x_with_dlt_cams_and_points",
    "pi3x_with_pi3x_dlt_cams",
)


def pi3x_checkpoint_fingerprint(pi3x_checkpoint: str | None) -> str | None:
    """Checkpoint identity for result jsons: updating a checkpoint file in place
    while reusing its tag must invalidate skip_existing, not silently keep the
    stale metrics. Mirrors the ff/geom disk-cache key (path + mtime)."""
    if pi3x_checkpoint is None or not str(pi3x_checkpoint).strip():
        return None
    path = Path(str(pi3x_checkpoint)).expanduser().resolve()
    return f"{path}::{path.stat().st_mtime_ns}"


def _build_default_runner(
        model_name: str,
        *,
        device: torch.device,
        cache_root: Path,
        ggpt_ba_camera_type: str,
        ggpt_ba_shared_camera: bool,
        pi3x_dlt_chain_iters: int,
        pi3x_checkpoint: str | None = None,
) -> ModelRunner:
    normalized = _normalize_external_model_name(model_name)
    if normalized in ("vggt", "_vggt"):
        return VggtRunner(device=device, use_depth_head=False)
    if normalized in ("vggt_depthhead", "_vggt_depthhead"):
        return VggtRunner(device=device, use_depth_head=True)
    parsed = _parse_ggpt_model_name(normalized)
    if parsed is not None:
        ggpt_mode, init_backend = parsed
        return GgptPipelineRunner(
            mode=ggpt_mode,
            device=device,
            init_backend=init_backend,
            ba_camera_type=str(ggpt_ba_camera_type),
            ba_shared_camera=bool(ggpt_ba_shared_camera),
            pi3x_dlt_chain_iters=int(pi3x_dlt_chain_iters),
            pi3x_checkpoint=(pi3x_checkpoint if init_backend in _PI3X_BASED_INIT_BACKENDS else None),
            disk_cache_root=str(cache_root),
        )
    if normalized == "mvsanywhere_gt":
        return MvsAnywhereRunner(name="mvsanywhere_gt", device=device)
    if normalized == "mvsanywhere_ggptdlt_pi3x":
        return MvsAnywhereRunner(
            name="mvsanywhere_ggptdlt_pi3x",
            device=device,
            prior_runner=GgptPipelineRunner(
                mode="ggpt_dlt",
                device=device,
                init_backend="pi3x",
                ba_camera_type=str(ggpt_ba_camera_type),
                ba_shared_camera=bool(ggpt_ba_shared_camera),
                pi3x_dlt_chain_iters=int(pi3x_dlt_chain_iters),
                pi3x_checkpoint=pi3x_checkpoint,
                disk_cache_root=str(cache_root),
            ),
        )
    if normalized in {"mapanything", "mapanything_noposes"}:
        return EstimateDepthRunner(normalized, cache_root=str(cache_root))
    raise ValueError(f"Unknown evaluation model: {model_name!r}")


def _load_or_compute_gt_overlap_counts(
        *,
        shared_eval_cache_root: str | None,
        dataset_name: str,
        seq_name: str,
        preprocess_mode: str,
        gt_points: torch.Tensor,
        gt_depths: torch.Tensor,
        gt_intrinsics: torch.Tensor,
        gt_extrinsics_w2c: torch.Tensor,
        gt_mask: torch.Tensor,
) -> torch.Tensor:
    eval_h = int(gt_mask.shape[1])
    eval_w = int(gt_mask.shape[2])
    if shared_eval_cache_root is None or str(shared_eval_cache_root).strip() == "":
        cache_path = None
    else:
        cache_path = (
                Path(shared_eval_cache_root)
                / "gt_overlap"
                / _sanitize_path_component(dataset_name)
                / _sanitize_path_component(seq_name)
                / f"{int(eval_h)}x{int(eval_w)}"
                / _sanitize_path_component(preprocess_mode)
                / "support5_rel0p10_abs0p02_v1"
                / "counts.pt"
        )
    if cache_path is not None and cache_path.is_file():
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if torch.is_tensor(cached) and tuple(cached.shape) == tuple(gt_mask.shape):
            return cached.detach().cpu().to(dtype=torch.int32)
    counts = _compute_gt_overlap_counts(
        gt_points_world=gt_points,
        gt_depths=gt_depths,
        gt_intrinsics=gt_intrinsics,
        gt_extrinsics_w2c=gt_extrinsics_w2c,
        valid_mask=gt_mask,
    ).detach().cpu().to(dtype=torch.int32)
    _torch_save_atomic(cache_path, counts)
    return counts


def run_eval(
        models: List[str],
        datasets: List[str],
        root_base: str = "datasets/ggpt_datasets",
        output_dir: str | None = None,
        shared_eval_cache_root: str | None = None,
        skip_existing: bool = False,
        device: torch.device | None = None,
        runners: Dict[str, ModelRunner] | None = None,
        stream_rerun: bool | None = None,
        ggpt_ba_camera_type: str = "PINHOLE",
        ggpt_ba_shared_camera: bool = False,
        pi3x_dlt_chain_iters: int = 1,
        pi3x_checkpoint: str | None = None,
        shared_eval_mask_mode: str | None = None,
        shared_eval_mask_stride: int = 4,
        eval_preprocess: str | None = None,
        scaffold3d_checkpoint: str | None = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    protocol = _normalize_protocol(shared_eval_mask_mode)
    pi3x_ckpt_fingerprint = pi3x_checkpoint_fingerprint(pi3x_checkpoint)
    scaffold_version = checkpoint_version(Path(scaffold3d_checkpoint)) if scaffold3d_checkpoint else None
    if eval_preprocess is None:
        raise ValueError(
            "run_eval requires explicit eval_preprocess; expected one of "
            "'ggpt_518', 'mast3r_512x384', or 'fullres'."
        )
    if int(shared_eval_mask_stride) <= 0:
        raise ValueError(f"shared_eval_mask_stride must be > 0, got {shared_eval_mask_stride}")
    if str(ggpt_ba_camera_type) not in ("PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError(
            f"ggpt_ba_camera_type must be 'PINHOLE' or 'SIMPLE_PINHOLE', got {ggpt_ba_camera_type!r}"
        )
    if runners is not None and not models:
        models = list(runners.keys())
    if not models:
        raise ValueError("No models provided.")
    if not datasets:
        raise ValueError("No datasets provided.")
    if datasets == ["all"]:
        datasets = list(DATASETS.keys())
    scene_ordinals = _scene_ordinals_from_env()
    rerun_scene_ordinals = _rerun_scene_ordinals_from_env()
    if stream_rerun is None:
        stream_rerun = os.environ.get("STREAM_RERUN", "0") == "1"
    disable_rerun = os.environ.get("GGPT_DISABLE_RERUN", "0") == "1"
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp_cache = None
    if shared_eval_cache_root and str(shared_eval_cache_root).strip():
        runner_cache_root = Path(shared_eval_cache_root).resolve()
    elif output_dir:
        runner_cache_root = Path(output_dir).resolve() / "cache"
        runner_cache_root.mkdir(parents=True, exist_ok=True)
    else:
        tmp_cache = tempfile.mkdtemp(prefix="ggpt_eval_cache_")
        runner_cache_root = Path(tmp_cache)
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    runner_list: list[tuple[str, ModelRunner]] = []
    if runners is None:
        for model_name in models:
            runner_list.append(
                (
                    model_name,
                    _build_default_runner(
                        model_name,
                        device=device,
                        cache_root=runner_cache_root,
                        ggpt_ba_camera_type=str(ggpt_ba_camera_type),
                        ggpt_ba_shared_camera=bool(ggpt_ba_shared_camera),
                        pi3x_dlt_chain_iters=int(pi3x_dlt_chain_iters),
                        pi3x_checkpoint=pi3x_checkpoint,
                    ),
                )
            )
    else:
        for model_name in models:
            runner = runners.get(model_name)
            if runner is None:
                raise ValueError(f"Missing runner for model {model_name}")
            runner_list.append((model_name, runner))
    runners_map = {name: runner for name, runner in runner_list}

    rr_module = None
    if (output_dir or stream_rerun) and not disable_rerun:
        import rerun as rr
        rr_module = rr
        if stream_rerun:
            rr_module.init("ggpt_eval", recording_id="v0.1")
            rr_module.connect_tcp()

    results: Dict[str, Dict[str, Dict[str, float]]] = {name: {} for name in models}
    try:
        for dataset_name in datasets:
            spec = DATASETS[dataset_name]
            dataset = ExtractedDataset(
                name=dataset_name,
                root=str((Path(root_base) / spec.rel_root).resolve()),
                sample_extracted=True,
                img_size=None,
                load_depths=True,
                use_hash=False,
            )
            scene_list = sorted(dataset.sampled_list, key=lambda item: item[0])
            scene_ordinal_by_name = {str(item[0]): idx + 1 for idx, item in enumerate(scene_list)}
            if scene_ordinals is not None:
                if max(scene_ordinals) > len(scene_list):
                    raise ValueError(
                        f"GGPT_SCENE_ORDINALS={scene_ordinals} exceeds dataset {dataset_name} scene count {len(scene_list)}"
                    )
                dataset.sampled_list = [scene_list[idx - 1] for idx in scene_ordinals]
            expected_scene_count = int(len(dataset.sampled_list))
            expected_scene_names = {str(item[0]) for item in dataset.sampled_list}
            run_models = list(models)
            if output_dir and skip_existing:
                run_models = []
                for model_name in models:
                    cached_path = Path(output_dir) / f"{model_name}_{dataset_name}.json"
                    if cached_path.is_file() is False:
                        run_models.append(model_name)
                        continue
                    summary = json.loads(cached_path.read_text())
                    if scaffold3d_checkpoint and (
                        summary.get("scaffold3d_checkpoint") != scaffold3d_checkpoint
                        or summary.get("scaffold3d_checkpoint_version") != scaffold_version
                    ):
                        raise ValueError("Use a fresh output and cache directory when switching Scaffold3D weights.")
                    cached_per_scene = summary.get("per_scene", {})
                    if not isinstance(cached_per_scene, dict):
                        cached_per_scene = {}
                    cached_scene_names = set(cached_per_scene.keys())
                    # A summary with failed scenes is incomplete: rerun it instead of
                    # carrying an average that reports only scene_failures.
                    cached_has_failures = any(
                        isinstance(scene_summary, dict) and scene_summary.get("eval_error")
                        for scene_summary in cached_per_scene.values()
                    )
                    # A finetuned run must have been produced by the SAME checkpoint
                    # bytes: a checkpoint updated in place under a reused tag would
                    # otherwise silently keep stale metrics.
                    fingerprint_ok = (
                        pi3x_ckpt_fingerprint is None
                        or summary.get("pi3x_checkpoint_fingerprint") == pi3x_ckpt_fingerprint
                    )
                    if (
                            len(cached_scene_names) >= expected_scene_count
                            and expected_scene_names.issubset(cached_scene_names)
                            and not cached_has_failures
                            and fingerprint_ok
                    ):
                        results[model_name][dataset_name] = summary.get("average", {})
                    else:
                        run_models.append(model_name)
            if not run_models:
                continue

            active_runners = [(name, runners_map[name]) for name in run_models]
            per_scene = {name: {} for name in run_models}
            sums = {name: {} for name in run_models}
            counts = {name: {} for name in run_models}
            scene_failures = {name: 0 for name in run_models}
            unit_name = spec.unit[0]
            auc_keys = [f"points/auc@{int(t):02d}{unit_name}(%)" for t in spec.auc]
            auc_dm_keys = [f"points/auc@{int(t):02d}dm(%)" for t in spec.auc] if unit_name == "cm" else []

            pbar = tqdm(dataset, desc=f"Eval {dataset_name}")
            for raw_batch in pbar:
                batch, preprocess_mode = _preprocess_eval_batch(raw_batch, eval_preprocess=eval_preprocess)
                batch["dataset_name"] = batch.get("dataset_name", dataset_name)
                _assert_batch_intrinsics_centered(batch)
                seq_name = str(batch["seq_name"])
                scene_ordinal = scene_ordinal_by_name.get(seq_name)
                if scene_ordinal is None:
                    raise KeyError(f"Could not resolve scene ordinal for dataset={dataset_name} seq={seq_name}")
                log_scene_rerun = rr_module is not None and (
                        rerun_scene_ordinals is None or scene_ordinal in rerun_scene_ordinals
                )

                gt_depths = batch["depths"].float()
                gt_intrinsics = batch["intrinsics"].float()
                gt_extrinsics_w2c = batch["extrinsics"].float()
                gt_points = unproject_depth_map_to_point_map_torch(gt_depths, gt_extrinsics_w2c[:, :3, :],
                                                                   gt_intrinsics)
                gt_mask = batch["point_masks"].bool()
                gt_overlap_counts = _load_or_compute_gt_overlap_counts(
                    shared_eval_cache_root=(shared_eval_cache_root or str(runner_cache_root)),
                    dataset_name=dataset_name,
                    seq_name=seq_name,
                    preprocess_mode=preprocess_mode,
                    gt_points=gt_points,
                    gt_depths=gt_depths,
                    gt_intrinsics=gt_intrinsics,
                    gt_extrinsics_w2c=gt_extrinsics_w2c,
                    gt_mask=gt_mask,
                )
                shared_eval_mask = None
                if protocol == "stride4":
                    shared_eval_mask = _build_stride_center_eval_mask(
                        view_count=int(gt_mask.shape[0]),
                        height=int(gt_mask.shape[1]),
                        width=int(gt_mask.shape[2]),
                        stride=int(shared_eval_mask_stride),
                        device=gt_mask.device,
                    )

                for model_name, runner in active_runners:
                    eval_mask = gt_mask.clone()
                    if shared_eval_mask is not None:
                        eval_mask = eval_mask & shared_eval_mask
                    try:
                        pred = runner.predict(batch)
                    except AssertionError as exc:
                        scene_error = (
                            f"prediction failed: {exc} "
                            f"(dataset={dataset_name} seq={seq_name} model={model_name})"
                        )
                        scene_failures[model_name] += 1
                        per_scene[model_name][seq_name] = {
                            "eval_error": scene_error,
                            "eval_points_used": float(int(eval_mask.sum().item())),
                            "align_points_used": 0.0,
                        }
                        print(f"[ggpt_eval] scene failure: {scene_error}")
                        postfix_parts = []
                        for t, k in zip(spec.auc, auc_keys):
                            if counts[model_name].get(k, 0) > 0:
                                postfix_parts.append(
                                    f"auc@{int(t):02d}={sums[model_name][k] / counts[model_name][k]:6.2f}"
                                )
                            else:
                                postfix_parts.append(f"auc@{int(t):02d}=     X")
                        postfix_parts.append(f"bad={scene_failures[model_name]}")
                        postfix_parts.append(f"model={model_name}")
                        pbar.set_postfix_str(" ".join(postfix_parts))
                        continue
                    pred_points = pred["points"].float()
                    pred_eval_mask = pred.get("eval_mask")
                    pred_eval_mask_kind = str(pred.get("eval_mask_kind", "")).strip().lower()
                    if isinstance(pred_eval_mask, torch.Tensor):
                        pred_eval_mask = pred_eval_mask.bool()
                        if protocol == "stride4":
                            if shared_eval_mask is None:
                                raise AssertionError("stride4 protocol requires a shared eval mask.")
                            if tuple(pred_eval_mask.shape) != tuple(shared_eval_mask.shape):
                                raise AssertionError(
                                    "pred eval_mask shape mismatch for stride4 protocol: "
                                    f"pred={tuple(pred_eval_mask.shape)} shared={tuple(shared_eval_mask.shape)} "
                                    f"dataset={dataset_name} scene={seq_name} model={model_name}"
                                )
                            if not torch.equal(pred_eval_mask, shared_eval_mask):
                                raise AssertionError(
                                    "pred stride4 eval_mask does not match the shared stride4 protocol: "
                                    f"dataset={dataset_name} scene={seq_name} model={model_name}"
                                )
                        eval_mask = eval_mask & pred_eval_mask
                    pred_mask = pred.get("mask")
                    eval_points_used = int(eval_mask.sum().item())
                    pred_finite_mask = torch.isfinite(pred_points).all(dim=-1)
                    if isinstance(pred_mask, torch.Tensor):
                        pred_mask = pred_mask.bool()
                        if tuple(pred_mask.shape) != tuple(eval_mask.shape):
                            raise AssertionError(
                                "pred mask shape mismatch: "
                                f"pred={tuple(pred_mask.shape)} eval={tuple(eval_mask.shape)} "
                                f"dataset={dataset_name} scene={seq_name} model={model_name}"
                            )
                        align_mask = eval_mask & pred_mask & pred_finite_mask
                        if protocol != "stride4" and int(align_mask.sum().item()) < 3 and eval_points_used >= 3:
                            # Dense legacy rows may expose conservative optimization masks.
                            # Keep metric support fixed, but allow alignment from any finite
                            # dense prediction when the method mask would make it unevaluable.
                            fallback_align_mask = eval_mask & pred_finite_mask
                            if int(fallback_align_mask.sum().item()) >= 3:
                                print(
                                    "[ggpt_eval] alignment fallback: using finite eval predictions because "
                                    f"model mask left {int(align_mask.sum().item())} align points "
                                    f"(dataset={dataset_name} seq={seq_name} model={model_name})"
                                )
                                align_mask = fallback_align_mask
                    else:
                        align_mask = eval_mask & pred_finite_mask
                    pred_extrinsics_w2c = pred["camera_extrinsics"].float()
                    pred_intrinsics = pred["camera_intrinsics"].float()
                    scene_error: str | None = None
                    align_points_used = int(align_mask.sum().item())
                    metrics = None
                    pred_aligned = None
                    sim3d_mat = None
                    if eval_points_used == 0:
                        scene_error = (
                            f"no valid eval points after protocol/model masking "
                            f"(dataset={dataset_name} seq={seq_name} model={model_name})"
                        )
                    elif align_points_used < 3:
                        scene_error = (
                            f"umeyama alignment needs >=3 align points, got {align_points_used} "
                            f"(dataset={dataset_name} seq={seq_name} model={model_name})"
                        )
                    else:
                        try:
                            errormap_output_path = _scene_errormap_output_path(
                                output_dir=output_dir,
                                dataset_name=dataset_name,
                                seq_name=seq_name,
                                model_name=model_name,
                            )
                            metrics, pred_aligned, sim3d_mat = eval_points(
                                gt_points=gt_points,
                                pred_points=pred_points,
                                eval_mask=eval_mask,
                                align_mask=align_mask,
                                unit=spec.unit,
                                umeyama=True,
                                save_errormap=errormap_output_path is not None,
                                output_filename=str(errormap_output_path) if errormap_output_path is not None else None,
                            )
                        except AssertionError as exc:
                            if "umeyama_alignment requires at least 3 valid points" not in str(exc):
                                raise
                            scene_error = (
                                f"{exc} (dataset={dataset_name} seq={seq_name} model={model_name})"
                            )

                    if scene_error is not None:
                        scene_failures[model_name] += 1
                        per_scene[model_name][seq_name] = {
                            "eval_error": scene_error,
                            "eval_points_used": float(eval_points_used),
                            "align_points_used": float(align_points_used),
                        }
                        print(f"[ggpt_eval] scene failure: {scene_error}")
                        postfix_parts = []
                        for t, k in zip(spec.auc, auc_keys):
                            if counts[model_name].get(k, 0) > 0:
                                postfix_parts.append(
                                    f"auc@{int(t):02d}={sums[model_name][k] / counts[model_name][k]:6.2f}"
                                )
                            else:
                                postfix_parts.append(f"auc@{int(t):02d}=     X")
                        postfix_parts.append(f"bad={scene_failures[model_name]}")
                        postfix_parts.append(f"model={model_name}")
                        pbar.set_postfix_str(" ".join(postfix_parts))
                        continue

                    assert metrics is not None
                    assert pred_aligned is not None
                    assert sim3d_mat is not None
                    missing_auc = [key for key in auc_keys if key not in metrics]
                    if missing_auc:
                        raise ValueError(
                            f"Missing AUC keys {missing_auc} for {model_name} on {dataset_name}/{seq_name}")

                    scene_metrics: Dict[str, float] = {key: float(metrics[key]) for key in auc_keys}
                    for key in auc_dm_keys:
                        if key in metrics:
                            scene_metrics[key] = float(metrics[key])
                    scene_metrics["eval_points_used"] = float(eval_points_used)
                    scene_metrics["align_points_used"] = float(align_points_used)
                    scene_metrics.update(
                        _compute_overlap_bin_point_metrics(
                            gt_points=gt_points,
                            pred_points_aligned=pred_aligned,
                            eval_mask=eval_mask,
                            gt_overlap_counts=gt_overlap_counts,
                            dlt_mask=pred.get("dlt_mask") if isinstance(pred.get("dlt_mask"), torch.Tensor) else None,
                            unit=spec.unit,
                        )
                    )
                    scene_metrics.update(
                        _compute_scene_depth_quality_metrics(
                            gt_depths=gt_depths,
                            pred_points_world=pred_points,
                            pred_extrinsics_w2c=pred_extrinsics_w2c,
                            eval_mask=eval_mask,
                            pred_mask=pred_mask if isinstance(pred_mask, torch.Tensor) else None,
                            sim3d_mat=sim3d_mat,
                        )
                    )
                    scene_metrics.update(
                        _compute_camera_metrics(
                            gt_extrinsics_w2c=gt_extrinsics_w2c,
                            gt_intrinsics=gt_intrinsics,
                            pred_extrinsics_w2c=pred_extrinsics_w2c,
                            pred_intrinsics=pred_intrinsics,
                            gt_image_hw=(int(gt_mask.shape[1]), int(gt_mask.shape[2])),
                            pred_camera_crop_meta=pred.get("camera_crop_meta"),
                            pred_intrinsics_require_centered_principal_point=bool(
                                pred.get("camera_intrinsics_centered_contract", True)
                            ),
                        )
                    )
                    per_scene[model_name][seq_name] = scene_metrics
                    for key, value in scene_metrics.items():
                        val = float(value)
                        if torch.isfinite(torch.tensor(val)):
                            sums[model_name][key] = sums[model_name].get(key, 0.0) + val
                            counts[model_name][key] = counts[model_name].get(key, 0) + 1

                    postfix_parts = [
                        f"auc@{int(t):02d}={sums[model_name][k] / counts[model_name][k]:6.2f}"
                        for t, k in zip(spec.auc, auc_keys)
                    ]
                    if counts[model_name].get("extrinsics/auc@05(%)", 0) > 0:
                        postfix_parts.append(
                            f"pose@05={sums[model_name]['extrinsics/auc@05(%)'] / counts[model_name]['extrinsics/auc@05(%)']:6.2f}"
                        )
                    postfix_parts.append(f"model={model_name}")
                    pbar.set_postfix_str(" ".join(postfix_parts))

                    if log_scene_rerun:
                        if stream_rerun is False:
                            rr_module.init("ggpt_eval", recording_id="v0.1")
                        rr_module.set_time_nanos("time", time.time_ns())
                        perf_line = " ".join(
                            [f"auc@{int(t):02d}={float(metrics[f'points/auc@{int(t):02d}{unit_name}(%)']):5.1f}" for t
                             in spec.auc]
                            + [f"pose@05={float(scene_metrics.get('extrinsics/auc@05(%)', 0.0)):5.1f}", dataset_name,
                               seq_name, model_name]
                        )
                        viz_images = pred.get("images")
                        if not isinstance(viz_images, torch.Tensor) or tuple(viz_images.shape[:3]) != tuple(
                                eval_mask.shape):
                            viz_images = batch["images"]
                        _viz_log_ggpt_eval_old_style(
                            rr_module,
                            errormap_rgb=None,
                            pred_aligned=pred_aligned,
                            gt_points=gt_points,
                            eval_mask=eval_mask,
                            images=viz_images,
                            rmses=metrics["rmses"],
                            unit_char=spec.unit[0],
                            auc_thresholds=spec.auc,
                            align_mask=align_mask,
                            gt_overlap_counts=gt_overlap_counts,
                            sfm_points_world=pred.get("sfm_points"),
                            sfm_points_score=pred.get("sfm_points_score"),
                            sfm_points_dense_dlt=pred.get("sfm_points_dense_dlt"),
                            dlt_points=pred.get("dlt_points"),
                            dlt_mask=pred.get("dlt_mask"),
                            dlt_score_variants=pred.get("dlt_score_variants"),
                            intrinsics_view_analysis_sets=None,
                            gt_intrinsics=gt_intrinsics,
                            gt_extrinsics_w2c=gt_extrinsics_w2c,
                            pred_intrinsics=pred_intrinsics,
                            pred_extrinsics_w2c=pred_extrinsics_w2c,
                            pred_extrinsics_sim3d=sim3d_mat,
                            perf_line=perf_line,
                        )
                        _save_scene_rrd_chunk(
                            rr=rr_module,
                            output_dir=output_dir,
                            stream_rerun=bool(stream_rerun),
                            dataset_name=dataset_name,
                            seq_name=seq_name,
                            model_name=model_name,
                        )

            for model_name in run_models:
                avg = {}
                for key in sums[model_name]:
                    if scene_failures[model_name] > 0 and counts[model_name][key] != expected_scene_count:
                        continue
                    avg[key] = round(sums[model_name][key] / counts[model_name][key], 4)
                if scene_failures[model_name] > 0:
                    avg["scene_failures"] = float(scene_failures[model_name])
                results[model_name][dataset_name] = avg
                if output_dir:
                    out_path = Path(output_dir) / f"{model_name}_{dataset_name}.json"
                    summary = {
                        "model": model_name,
                        "dataset": dataset_name,
                        "unit": spec.unit[0],
                        "thresholds": spec.auc,
                        "protocol": protocol,
                        "eval_preprocess": eval_preprocess,
                        "per_scene": per_scene[model_name],
                        "average": avg,
                    }
                    if pi3x_checkpoint:
                        summary["pi3x_checkpoint"] = str(pi3x_checkpoint)
                        summary["pi3x_checkpoint_fingerprint"] = pi3x_ckpt_fingerprint
                    if scaffold3d_checkpoint:
                        summary["scaffold3d_checkpoint"] = scaffold3d_checkpoint
                        summary["scaffold3d_checkpoint_version"] = scaffold_version
                    _write_json_atomic(out_path, summary)
    finally:
        for _name, runner in runner_list:
            runner.close()
        if tmp_cache is not None:
            shutil.rmtree(tmp_cache, ignore_errors=True)

    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser("Compact GGPT evaluation runner with explicit eval preprocess and support protocol.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--root_base", default="datasets/ggpt_datasets")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--shared_eval_cache_root", default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--protocol", choices=["dense", "stride4"], default="dense")
    parser.add_argument("--scene_ordinals", default="")
    parser.add_argument("--rerun_scene_ordinals", default="")
    parser.add_argument("--ggpt_ba_camera_type", choices=["PINHOLE", "SIMPLE_PINHOLE"], default="PINHOLE")
    parser.add_argument("--ggpt_ba_shared_camera", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--pi3x_dlt_chain_iters", type=int, default=1)
    parser.add_argument(
        "--pi3x_ckpt",
        default=None,
        help="Finetuned Pi3X checkpoint (scripts.pi3x.train format: {'model': state_dict, ...}). Applies to every "
             "pi3x-based model in --models; other models ignore it. Result jsons keep the base model name, so "
             "use a separate --output_dir per checkpoint. Disk caches are keyed by checkpoint path+mtime.",
    )
    parser.add_argument("--eval_preprocess", choices=["ggpt_518", "mast3r_512x384", "fullres"], required=True)
    parser.add_argument("--stream_rerun", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)

    if str(args.scene_ordinals).strip():
        os.environ["GGPT_SCENE_ORDINALS"] = ",".join(
            str(int(x.strip())) for x in str(args.scene_ordinals).split(",") if x.strip()
        )
    else:
        os.environ.pop("GGPT_SCENE_ORDINALS", None)
    if str(args.rerun_scene_ordinals).strip():
        os.environ["GGPT_RERUN_SCENE_ORDINALS"] = ",".join(
            str(int(x.strip())) for x in str(args.rerun_scene_ordinals).split(",") if x.strip()
        )
    else:
        os.environ.pop("GGPT_RERUN_SCENE_ORDINALS", None)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_eval(
        models=list(args.models),
        datasets=list(args.datasets),
        root_base=str(args.root_base),
        output_dir=args.output_dir,
        shared_eval_cache_root=args.shared_eval_cache_root,
        skip_existing=bool(args.skip_existing),
        device=device,
        stream_rerun=args.stream_rerun,
        ggpt_ba_camera_type=str(args.ggpt_ba_camera_type),
        ggpt_ba_shared_camera=bool(args.ggpt_ba_shared_camera),
        pi3x_dlt_chain_iters=int(args.pi3x_dlt_chain_iters),
        pi3x_checkpoint=args.pi3x_ckpt,
        shared_eval_mask_mode=(None if args.protocol == "dense" else str(args.protocol)),
        shared_eval_mask_stride=4,
        eval_preprocess=str(args.eval_preprocess),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

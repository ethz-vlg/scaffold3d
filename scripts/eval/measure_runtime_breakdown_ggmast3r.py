from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

import torch

import ggpt_evaluation.iterative_mast3r as iterative_mod
from ggpt_evaluation.dataloader.extracted import ExtractedDataset
from ggpt_evaluation.dataset_specs import DATASETS
from ggpt_evaluation.iterative_mast3r import IterativeSelfBootstrapRunner
from scripts.slurm.H.H16.h16_protocol import H16_CKPT
from scripts.slurm.H.H16.run_h16_dataset_compare import REPO_ROOT, _load_h16_model


SCENES_BY_DATASET = {
    "eth3d_2": "e39c6a31d5bf58f8",
    "eth3d_4": "e39c6a31d5bf58f8",
    "eth3d_8": "738e9714056c8270",
    "eth3d_16": "a31dc0150e5364a2",
    "eth3d_32": "1dddcc26b25c5fc6",
    "eth3d_50": "0fe3f6c2a8eccbc3",
}


def _load_scene_batch(*, dataset_name: str, root_base: str, seq_name: str) -> Dict[str, Any]:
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
    scene_to_idx = {str(scene_name): idx for idx, (scene_name, _img_names) in enumerate(scene_list)}
    if seq_name not in scene_to_idx:
        raise KeyError(
            f"Scene {seq_name!r} not found in {dataset_name}; "
            f"available sample count={len(scene_list)}"
        )
    batch = dataset[scene_to_idx[seq_name]]
    batch["dataset_name"] = dataset_name
    batch["seq_name"] = seq_name
    if os.environ.get("GGPT_RUNTIME_EVAL_PREPROCESS", "").strip() == "mast3r_512x384":
        # At 32 views the raw full-resolution seed pass is degenerate (Pi3 yields
        # zero confident points on at least one view in every eth3d_32 scene), so
        # measure from the eval-canvas inputs the pipeline actually operates on.
        from ggpt_evaluation.ggpt_eval import _preprocess_batch_to_mast3r_512x384

        batch, _tag = _preprocess_batch_to_mast3r_512x384(batch)
    return batch


@contextmanager
def _patched_runtime_measurement(
    *,
    model: torch.nn.Module,
    timers: Dict[str, float],
):
    orig_forward = model.forward
    orig_fixedcam_dga = iterative_mod.run_dga_with_fixed_cameras

    def timed_forward(v1, v2, *args, **kwargs):
        iter_idx_t = v1.get("sfm_iter_idx")
        iter_idx = -1 if iter_idx_t is None else int(torch.as_tensor(iter_idx_t)[0].item())
        key = f"iter{iter_idx:02d}_forward_sec"
        t0 = time.perf_counter()
        out = orig_forward(v1, v2, *args, **kwargs)
        timers[key] = timers.get(key, 0.0) + (time.perf_counter() - t0)
        return out

    def timed_fixedcam_dga(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig_fixedcam_dga(*args, **kwargs)
        timers["final_fixedcam_dga_sec"] = timers.get("final_fixedcam_dga_sec", 0.0) + (
            time.perf_counter() - t0
        )
        return out

    model.forward = timed_forward
    iterative_mod.run_dga_with_fixed_cameras = timed_fixedcam_dga
    try:
        yield
    finally:
        model.forward = orig_forward
        iterative_mod.run_dga_with_fixed_cameras = orig_fixedcam_dga


def _build_runner(*, device: torch.device, output_dir: Path) -> IterativeSelfBootstrapRunner:
    model = _load_h16_model(
        repo_root=REPO_ROOT,
        ckpt_rel=H16_CKPT,
        device=device,
        scaffold_score_variant_override="",
    )
    runner = IterativeSelfBootstrapRunner(
        name="ours_h10dga_11__ggpt_dlt_pi3__SC_SP",
        model=model,
        device=device,
        ggpt_output_dir=str(output_dir),
        ba_camera_type="SIMPLE_PINHOLE",
        ba_shared_camera=True,
        log_to_rerun=False,
        sfm_iters=2,
        sfm_points_n=131072,
        sfm_points_pct=0.0,
        sfm_backend="ggptsfm-precomputed",
        sfm_min_point_score=0.0,
        sfm_scale_mode="pred",
        alignment_verbose=0,
        sfm_input_reg_weight=0.0,
        bootstrap_init_backend="pi3",
        bootstrap_init_model_override=None,
    )
    runner.final_alignment = "dga-fixedcam-dltanchor"
    return runner


def _measure_one(
    *,
    dataset_name: str,
    seq_name: str,
    root_base: str,
    output_root: Path,
    device: torch.device,
) -> Dict[str, Any]:
    out_dir = output_root / dataset_name / seq_name
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = _load_scene_batch(dataset_name=dataset_name, root_base=root_base, seq_name=seq_name)
    runner = _build_runner(device=device, output_dir=out_dir)

    old_anchor = os.environ.get("GGPT_DGA_DLT_ANCHOR_WEIGHT")
    os.environ["GGPT_DGA_DLT_ANCHOR_WEIGHT"] = "3"
    try:
        # Warm model construction / checkpoint load is already done by _build_runner().
        # Keep the scene/cache root fresh, then measure scaffold separately before the
        # iterative runner consumes that cached scaffold.
        t0 = time.perf_counter()
        runner._ensure_final_dga_cache(batch)
        scaffold_sec = time.perf_counter() - t0

        timers: Dict[str, float] = {}
        with _patched_runtime_measurement(model=runner.model, timers=timers):
            total_tail_t0 = time.perf_counter()
            _ = runner.predict(batch)
            total_tail_sec = time.perf_counter() - total_tail_t0
    finally:
        runner.close()
        if old_anchor is None:
            os.environ.pop("GGPT_DGA_DLT_ANCHOR_WEIGHT", None)
        else:
            os.environ["GGPT_DGA_DLT_ANCHOR_WEIGHT"] = old_anchor

    result = {
        "dataset": dataset_name,
        "seq_name": seq_name,
        "num_views": int(batch["images"].shape[0]),
        "sfm_scaffold_sec": float(scaffold_sec),
        "initial_feedforward_sec": float(timers.get("iter00_forward_sec", 0.0)),
        "conditioned_feedforward_sec": float(timers.get("iter01_forward_sec", 0.0)),
        "sfm_anchored_dga_sec": float(timers.get("final_fixedcam_dga_sec", 0.0)),
        "total_sec": float(scaffold_sec + total_tail_sec),
        "post_scaffold_tail_sec": float(total_tail_sec),
        "output_dir": str(out_dir),
    }
    result["unaccounted_sec"] = float(
        result["total_sec"]
        - result["sfm_scaffold_sec"]
        - result["initial_feedforward_sec"]
        - result["conditioned_feedforward_sec"]
        - result["sfm_anchored_dga_sec"]
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser("Measure GG-MASt3R runtime breakdown on matched ETH3D scenes.")
    parser.add_argument("--root_base", default="datasets/ggpt_datasets")
    parser.add_argument(
        "--output_root",
        default="/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/runtime_breakdown_ggmast3r_20260506",
    )
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--dataset", default="eth3d_32", choices=sorted(SCENES_BY_DATASET))
    parser.add_argument(
        "--seq_name",
        default="",
        help="Scene override; the default eth3d_32 scene crashes Pi3's focal recovery "
        "(view 17 yields zero confident points at full resolution).",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    if output_root.exists():
        raise FileExistsError(
            f"Refusing to reuse existing runtime output root: {output_root}. "
            "Pass a fresh path so no stage cache can be reused."
        )
    output_root.mkdir(parents=True, exist_ok=False)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this runtime measurement.")
    device = torch.device(f"cuda:{int(args.gpu)}")

    results = []
    for dataset_name in (str(args.dataset),):
        seq_name = str(args.seq_name).strip() or SCENES_BY_DATASET[dataset_name]
        print(f"[runtime] measuring {dataset_name} seq={seq_name} on {device}")
        result = _measure_one(
            dataset_name=dataset_name,
            seq_name=seq_name,
            root_base=args.root_base,
            output_root=output_root,
            device=device,
        )
        results.append(result)
        print(json.dumps(result, indent=2))

    summary = {
        "device": str(device),
        "output_root": str(output_root),
        "results": results,
    }
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[runtime] wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

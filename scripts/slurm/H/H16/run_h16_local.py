#!/usr/bin/env python3

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ggpt_evaluation.dataloader.extracted import ExtractedDataset
from ggpt_evaluation.dataset_specs import DATASETS
from scripts.slurm.H.H16.h16_protocol import (
    H16_DEFAULT_DATASETS,
    H16_CLI_METHODS_CSV,
    h16_protocol_variant,
    normalize_threshold_decile,
    normalize_anchor_weight,
    resolve_h16_cli_method_output_name,
)

COMPARE_SCRIPT = REPO_ROOT / "scripts/slurm/H/H16/run_h16_dataset_compare.py"
REPORT_SCRIPT = REPO_ROOT / "scripts/slurm/H/H16/build_h16_report.py"

DEFAULT_DATASETS = ",".join(H16_DEFAULT_DATASETS)
DEFAULT_METHODS = H16_CLI_METHODS_CSV
DEFAULT_ROOT = "/capstor/scratch/cscs/fraji/logs/ggpt_eval_frano/h16_main_local"


def _status_path(root: Path, override: str) -> Path:
    if str(override).strip():
        return Path(str(override).strip()).resolve()
    return root / "status.json"


def _controller_log_path(root: Path, jobs_per_gpu: int, override: str) -> Path:
    if str(override).strip():
        return Path(str(override).strip()).resolve()
    return root / f"controller_{int(jobs_per_gpu)}gpu.log"


def _append_controller_log(path: Path, message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"[{stamp}] {message}\n")


def _write_status(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _task_effective_name(
        task: Dict[str, Any],
        *,
        ba_camera_type: str,
        ba_shared_camera: bool,
        protocol_suffix: str | None,
) -> str:
    return resolve_h16_cli_method_output_name(
        str(task["method"]),
        ba_camera_type=ba_camera_type,
        ba_shared_camera=ba_shared_camera,
        protocol_suffix=protocol_suffix,
        dlt_reproj=normalize_threshold_decile("dlt_reproj", task.get("dlt_reproj")),
        match_cycle=normalize_threshold_decile("match_cycle", task.get("match_cycle")),
        match_score=normalize_threshold_decile("match_score", task.get("match_score")),
        anchor_weight=normalize_anchor_weight(task.get("anchor_weight", 3.0)),
        freecam=bool(task.get("freecam", False)),
        gtpts_at_dlt=bool(task.get("gtpts_at_dlt", False)),
        gt_sfm_geo_input=bool(task.get("gt_sfm_geo_input", False)),
        pi3x_ckpt_tag=(str(task.get("pi3x_ckpt_tag", "")).strip() or None),
    )


def _task_id(
        task: Dict[str, Any],
        *,
        ba_camera_type: str,
        ba_shared_camera: bool,
        protocol_suffix: str | None,
) -> str:
    return (
        f'{str(task["dataset"])}::'
        f'{_task_effective_name(task, ba_camera_type=ba_camera_type, ba_shared_camera=ba_shared_camera, protocol_suffix=protocol_suffix)}'
    )


def _expected_json(
        task: Dict[str, Any],
        output_dir: Path,
        *,
        ba_camera_type: str,
        ba_shared_camera: bool,
        protocol_suffix: str | None,
) -> Path:
    effective_method = _task_effective_name(
        task,
        ba_camera_type=ba_camera_type,
        ba_shared_camera=ba_shared_camera,
        protocol_suffix=protocol_suffix,
    )
    return output_dir / f'{effective_method}_{str(task["dataset"])}.json'


def _expected_scene_names(*, dataset: str, root_base: str, scene_ordinals: str) -> set[str]:
    spec = DATASETS[str(dataset)]
    ds = ExtractedDataset(
        name=str(dataset),
        root=str((Path(root_base) / spec.rel_root).resolve()),
        sample_extracted=True,
        img_size=None,
        load_depths=True,
        use_hash=False,
    )
    scene_list = sorted(ds.sampled_list, key=lambda item: item[0])
    ordinals = [int(x.strip()) for x in str(scene_ordinals).split(",") if x.strip()]
    if ordinals:
        if max(ordinals) > len(scene_list) or min(ordinals) < 1:
            raise ValueError(
                f"scene_ordinals={ordinals} outside dataset {dataset} scene count {len(scene_list)}"
            )
        scene_list = [scene_list[idx - 1] for idx in ordinals]
    return {str(item[0]) for item in scene_list}


def _completed_json(path: Path, *, expected_scene_names: set[str], expected_ckpt_fingerprint: str | None = None) -> bool:
    if not path.is_file():
        return False
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if expected_ckpt_fingerprint is not None and summary.get("pi3x_checkpoint_fingerprint") != expected_ckpt_fingerprint:
        # Checkpoint updated in place under a reused tag: the json is stale.
        return False
    average = summary.get("average", {})
    if isinstance(average, dict) and float(average.get("scene_failures", 0.0) or 0.0) > 0.0:
        return False
    per_scene = summary.get("per_scene", {})
    if not isinstance(per_scene, dict):
        return False
    if set(per_scene.keys()) != set(expected_scene_names):
        return False
    for scene_summary in per_scene.values():
        if isinstance(scene_summary, dict) and scene_summary.get("eval_error"):
            return False
    return True


def _task_ckpt_fingerprint(task: Dict[str, Any], args) -> str | None:
    ckpt = str(task.get("pi3x_ckpt", getattr(args, "pi3x_ckpt", "")) or "").strip()
    if not ckpt:
        return None
    path = Path(ckpt).expanduser()
    if not path.is_absolute():
        path = (REPO_ROOT / path)
    path = path.resolve()
    return f"{path}::{path.stat().st_mtime_ns}" if path.is_file() else "<missing-checkpoint>"


def _task_done(
        task: Dict[str, Any],
        output_dir: Path,
        *,
        ba_camera_type: str,
        ba_shared_camera: bool,
        protocol_suffix: str | None,
        expected_scene_names: set[str],
        expected_ckpt_fingerprint: str | None = None,
) -> bool:
    return _completed_json(
        _expected_json(
            task=task,
            output_dir=output_dir,
            ba_camera_type=ba_camera_type,
            ba_shared_camera=ba_shared_camera,
            protocol_suffix=protocol_suffix,
        ),
        expected_scene_names=expected_scene_names,
        expected_ckpt_fingerprint=expected_ckpt_fingerprint,
    )


def _start_job(task: Dict[str, Any], gpu_id: int, args, root: Path, log_dir: Path):
    dataset = str(task["dataset"])
    method = str(task["method"])
    output_dir = root / f"ggpt_{dataset}"
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_name = _task_effective_name(
        task,
        ba_camera_type=str(args._protocol.ba_camera_type),
        ba_shared_camera=bool(args._protocol.ba_shared_camera),
        protocol_suffix=str(args._protocol.suffix),
    )
    log_path = log_dir / f"{dataset}__{effective_name}.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cmd = [
        sys.executable,
        str(COMPARE_SCRIPT),
        "--dataset",
        dataset,
        "--output_dir",
        str(output_dir),
        "--root_base",
        str(args.root_base),
        "--methods_csv",
        str(method),
        "--sfm_points_n",
        str(int(args.sfm_points_n)),
        "--dga_niter",
        str(int(task.get("dga_niter", args.dga_niter))),
        "--log_to_rerun",
        str(int(task.get("log_to_rerun", args.log_to_rerun))),
        "--protocol_variant",
        str(args.protocol_variant),
        "--eval_preprocess",
        str(args.eval_preprocess),
        "--shared_eval_mask_mode",
        str(args.shared_eval_mask_mode),
        "--shared_eval_mask_stride",
        str(int(args.shared_eval_mask_stride)),
    ]
    scene_ordinals = str(task.get("scene_ordinals", args.scene_ordinals)).strip()
    if scene_ordinals:
        cmd.extend(["--scene_ordinals", scene_ordinals])
    if bool(args.skip_existing):
        cmd.append("--skip_existing")
    if str(args.scaffold_score_variant_override).strip():
        cmd.extend(["--scaffold_score_variant_override", str(args.scaffold_score_variant_override).strip()])
    dlt_reproj = task.get("dlt_reproj", args.dlt_reproj)
    match_cycle = task.get("match_cycle", args.match_cycle)
    match_score = task.get("match_score", args.match_score)
    anchor_weight = float(task.get("anchor_weight", args.anchor_weight))
    freecam = bool(task.get("freecam", args.freecam))
    gtpts_at_dlt = bool(task.get("gtpts_at_dlt", args.gtpts_at_dlt))
    gt_sfm_geo_input = bool(task.get("gt_sfm_geo_input", args.gt_sfm_geo_input))
    if gtpts_at_dlt and gt_sfm_geo_input:
        raise ValueError("gtpts_at_dlt and gt_sfm_geo_input are mutually exclusive oracle scaffold modes.")
    if dlt_reproj is not None:
        cmd.extend(["--dlt_reproj", str(int(dlt_reproj))])
    if match_cycle is not None:
        cmd.extend(["--match_cycle", str(int(match_cycle))])
    if match_score is not None:
        cmd.extend(["--match_score", str(int(match_score))])
    if abs(float(anchor_weight) - 3.0) >= 1e-12:
        cmd.extend(["--anchor_weight", format(float(anchor_weight), "g")])
    if freecam:
        cmd.append("--freecam")
    if gtpts_at_dlt:
        cmd.append("--gtpts_at_dlt")
    if gt_sfm_geo_input:
        cmd.append("--gt_sfm_geo_input")
    task_pi3x_ckpt = str(task.get("pi3x_ckpt", args.pi3x_ckpt)).strip()
    task_pi3x_ckpt_tag = str(task.get("pi3x_ckpt_tag", args.pi3x_ckpt_tag)).strip()
    if bool(task_pi3x_ckpt) != bool(task_pi3x_ckpt_tag):
        raise ValueError(
            f"task {dataset}/{method}: pi3x_ckpt and pi3x_ckpt_tag must be set together."
        )
    if task_pi3x_ckpt:
        cmd.extend(["--pi3x_ckpt", task_pi3x_ckpt, "--pi3x_ckpt_tag", task_pi3x_ckpt_tag])
    reuse_root = str(getattr(args, "reuse_cache_from_root", "") or "").strip()
    if reuse_root:
        cmd.extend(["--runner_cache_root", str(Path(reuse_root) / f"ggpt_{dataset}" / "cache")])
    fh = open(log_path, "a", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=fh,
        stderr=subprocess.STDOUT,
    )
    return {
        "task": dict(task),
        "dataset": dataset,
        "method": method,
        "effective_name": effective_name,
        "gpu_id": int(gpu_id),
        "proc": proc,
        "log_path": str(log_path),
        "output_dir": str(output_dir),
        "cmd": cmd,
        "fh": fh,
        "start_time": time.time(),
    }


def _rebuild_report(source_roots: List[str], *, protocol_variant: str) -> None:
    if len(source_roots) == 0:
        return
    cmd = [sys.executable, str(REPORT_SCRIPT), "--protocol_variant", str(protocol_variant)]
    for path in source_roots:
        cmd.extend(["--source_root", str(path)])
    subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )


def main() -> int:
    parser = argparse.ArgumentParser("Run clean H16 compare rows locally across one or more (dataset,row) jobs per GPU.")
    parser.add_argument("--output_root", default=DEFAULT_ROOT)
    parser.add_argument("--datasets_csv", default=DEFAULT_DATASETS)
    parser.add_argument("--methods_csv", default=DEFAULT_METHODS)
    parser.add_argument("--task_manifest_json", default="")
    parser.add_argument("--gpu_ids", default="0,1,2,3")
    parser.add_argument("--jobs_per_gpu", type=int, default=1)
    parser.add_argument("--root_base", default="datasets/ggpt_datasets")
    parser.add_argument("--protocol_variant", choices=["sc_sp", "fullres_romav2"], default="sc_sp")
    parser.add_argument("--eval_preprocess", choices=["mast3r_512x384", "ggpt_518", "fullres"], default="mast3r_512x384")
    parser.add_argument("--shared_eval_mask_mode", choices=["dense", "stride4"], default="dense")
    parser.add_argument("--shared_eval_mask_stride", type=int, default=4)
    parser.add_argument("--scene_ordinals", default="")
    parser.add_argument("--sfm_points_n", type=int, default=131072)
    parser.add_argument("--dga_niter", type=int, default=300)
    parser.add_argument("--log_to_rerun", type=int, default=1)
    parser.add_argument("--poll_seconds", type=float, default=15.0)
    parser.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--scaffold_score_variant_override", default="")
    parser.add_argument("--dlt_reproj", type=int, default=None)
    parser.add_argument("--match_cycle", type=int, default=None)
    parser.add_argument("--match_score", type=int, default=None)
    parser.add_argument("--anchor_weight", type=float, default=3.0)
    parser.add_argument("--freecam", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gtpts_at_dlt", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gt_sfm_geo_input", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--pi3x_ckpt", default="", help="Finetuned Pi3X checkpoint for all pi3x-based methods (or per-task via the manifest).")
    parser.add_argument("--reuse_cache_from_root", default="", help="Existing eval root whose per-dataset ff/geom caches should be reused (maps to <root>/ggpt_<dataset>/cache).")
    parser.add_argument("--pi3x_ckpt_tag", default="", help="Row-name tag for --pi3x_ckpt (__pi3xft-<tag>); required together with it.")
    parser.add_argument("--rebuild_report", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ignore_sighup", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--status_path", default="")
    parser.add_argument("--controller_log_path", default="")
    args = parser.parse_args()
    args._protocol = h16_protocol_variant(args.protocol_variant)

    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    log_dir = root / "job_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    controller_log = _controller_log_path(root, int(args.jobs_per_gpu), str(args.controller_log_path))
    status_path = _status_path(root, str(args.status_path))
    controller_log.parent.mkdir(parents=True, exist_ok=True)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    if bool(args.ignore_sighup) and hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

    datasets = [x.strip() for x in str(args.datasets_csv).split(",") if x.strip()]
    gpu_ids = [int(x.strip()) for x in str(args.gpu_ids).split(",") if x.strip()]
    if len(gpu_ids) == 0:
        raise ValueError("gpu_ids must not be empty")
    if int(args.jobs_per_gpu) <= 0:
        raise ValueError("jobs_per_gpu must be positive")

    methods = [x.strip() for x in str(args.methods_csv).split(",") if x.strip()]
    runner_ba_camera_type = str(args._protocol.ba_camera_type)
    runner_ba_shared_camera = bool(args._protocol.ba_shared_camera)
    runner_protocol_suffix = str(args._protocol.suffix)
    task_manifest_path = str(args.task_manifest_json).strip()
    if task_manifest_path:
        manifest_blob = json.loads(Path(task_manifest_path).read_text(encoding="utf-8"))
        if not isinstance(manifest_blob, list):
            raise ValueError("task_manifest_json must contain a JSON list of task objects")
        all_tasks: List[Dict[str, Any]] = []
        for idx, raw in enumerate(manifest_blob):
            if not isinstance(raw, dict):
                raise ValueError(f"task_manifest_json[{idx}] must be an object")
            if "dataset" not in raw or "method" not in raw:
                raise ValueError(f"task_manifest_json[{idx}] must contain dataset and method")
            task = dict(raw)
            task["dataset"] = str(task["dataset"]).strip()
            task["method"] = str(task["method"]).strip()
            if task["dataset"] == "" or task["method"] == "":
                raise ValueError(f"task_manifest_json[{idx}] has empty dataset/method")
            task.setdefault("gtpts_at_dlt", bool(args.gtpts_at_dlt))
            task.setdefault("gt_sfm_geo_input", bool(args.gt_sfm_geo_input))
            task.setdefault("pi3x_ckpt", str(args.pi3x_ckpt).strip())
            task.setdefault("pi3x_ckpt_tag", str(args.pi3x_ckpt_tag).strip())
            if bool(str(task["pi3x_ckpt"]).strip()) != bool(str(task["pi3x_ckpt_tag"]).strip()):
                raise ValueError(
                    f"task_manifest_json[{idx}] must set pi3x_ckpt and pi3x_ckpt_tag together."
                )
            if bool(task.get("gtpts_at_dlt", False)) and bool(task.get("gt_sfm_geo_input", False)):
                raise ValueError(
                    f"task_manifest_json[{idx}] requests both gtpts_at_dlt and gt_sfm_geo_input."
                )
            _task_effective_name(
                task,
                ba_camera_type=runner_ba_camera_type,
                ba_shared_camera=runner_ba_shared_camera,
                protocol_suffix=runner_protocol_suffix,
            )
            all_tasks.append(task)
        datasets = sorted({str(task["dataset"]) for task in all_tasks})
        methods = sorted({
            _task_effective_name(
                task,
                ba_camera_type=runner_ba_camera_type,
                ba_shared_camera=runner_ba_shared_camera,
                protocol_suffix=runner_protocol_suffix,
            )
            for task in all_tasks
        })
    else:
        all_tasks = []
        for dataset in datasets:
            for method in methods:
                all_tasks.append({
                    "dataset": dataset,
                    "method": method,
                    "scene_ordinals": str(args.scene_ordinals).strip(),
                    "dlt_reproj": args.dlt_reproj,
                    "match_cycle": args.match_cycle,
                    "match_score": args.match_score,
                    "anchor_weight": args.anchor_weight,
                    "freecam": bool(args.freecam),
                    "gtpts_at_dlt": bool(args.gtpts_at_dlt),
                    "gt_sfm_geo_input": bool(args.gt_sfm_geo_input),
                    "pi3x_ckpt": str(args.pi3x_ckpt).strip(),
                    "pi3x_ckpt_tag": str(args.pi3x_ckpt_tag).strip(),
                    "dga_niter": int(args.dga_niter),
                    "log_to_rerun": int(args.log_to_rerun),
                })
    expected_scenes_cache: Dict[Tuple[str, str], set[str]] = {}

    def _expected_scenes_for_task(task: Dict[str, Any]) -> set[str]:
        dataset = str(task["dataset"])
        scene_ordinals = str(task.get("scene_ordinals", args.scene_ordinals)).strip()
        key = (dataset, scene_ordinals)
        if key not in expected_scenes_cache:
            expected_scenes_cache[key] = _expected_scene_names(
                dataset=dataset,
                root_base=str(args.root_base),
                scene_ordinals=scene_ordinals,
            )
        return expected_scenes_cache[key]

    pending: List[Dict[str, Any]] = []
    for task in all_tasks:
        output_dir = root / f'ggpt_{str(task["dataset"])}'
        if (not bool(args.skip_existing)) or not _task_done(
                task=task,
                output_dir=output_dir,
                ba_camera_type=runner_ba_camera_type,
                ba_shared_camera=runner_ba_shared_camera,
                protocol_suffix=runner_protocol_suffix,
                expected_scene_names=_expected_scenes_for_task(task),
                expected_ckpt_fingerprint=_task_ckpt_fingerprint(task, args),
        ):
            pending.append(task)
    status = {
        "root": str(root),
        "datasets": datasets,
        "methods": methods,
        "task_manifest_json": task_manifest_path,
        "sfm_points_n": int(args.sfm_points_n),
        "dga_niter": int(args.dga_niter),
        "log_to_rerun": int(args.log_to_rerun),
        "freecam": bool(args.freecam),
        "gtpts_at_dlt": bool(args.gtpts_at_dlt),
        "gt_sfm_geo_input": bool(args.gt_sfm_geo_input),
        "protocol_variant": str(args.protocol_variant),
        "protocol_suffix": runner_protocol_suffix,
        "eval_preprocess": str(args.eval_preprocess),
        "shared_eval_mask_mode": str(args.shared_eval_mask_mode),
        "shared_eval_mask_stride": int(args.shared_eval_mask_stride),
        "pending": [
            _task_id(
                task,
                ba_camera_type=runner_ba_camera_type,
                ba_shared_camera=runner_ba_shared_camera,
                protocol_suffix=runner_protocol_suffix,
            )
            for task in pending
        ],
        "running": {},
        "completed": [
            _task_id(
                task,
                ba_camera_type=runner_ba_camera_type,
                ba_shared_camera=runner_ba_shared_camera,
                protocol_suffix=runner_protocol_suffix,
            )
            for task in all_tasks
            if _task_done(
                task=task,
                output_dir=root / f'ggpt_{str(task["dataset"])}',
                ba_camera_type=runner_ba_camera_type,
                ba_shared_camera=runner_ba_shared_camera,
                protocol_suffix=runner_protocol_suffix,
                expected_scene_names=_expected_scenes_for_task(task),
                expected_ckpt_fingerprint=_task_ckpt_fingerprint(task, args),
            )
        ],
        "failed": {},
        "updated_at": time.time(),
    }
    _append_controller_log(controller_log, f"startup pending={len(pending)} completed={len(status['completed'])} gpus={gpu_ids} jobs_per_gpu={int(args.jobs_per_gpu)}")
    _write_status(status_path, status)

    active: Dict[int, List[Dict]] = {gpu_id: [] for gpu_id in gpu_ids}

    def _active_jobs() -> List[Dict]:
        return [job for jobs in active.values() for job in jobs]

    def _pick_pending_index() -> int | None:
        active_datasets = {str(job["dataset"]) for job in _active_jobs()}
        for idx, task in enumerate(pending):
            if str(task["dataset"]) not in active_datasets:
                return idx
        if len(pending) == 0:
            return None
        return 0

    def refresh_status() -> None:
        status["pending"] = [
            _task_id(
                task,
                ba_camera_type=runner_ba_camera_type,
                ba_shared_camera=runner_ba_shared_camera,
                protocol_suffix=runner_protocol_suffix,
            )
            for task in pending
        ]
        status["running"] = {}
        for gpu_id, jobs in active.items():
            if len(jobs) == 0:
                continue
            status["running"][str(gpu_id)] = [
                {
                    "dataset": str(job["dataset"]),
                    "method": str(job["method"]),
                    "effective_name": str(job["effective_name"]),
                    "pid": int(job["proc"].pid),
                    "log_path": str(job["log_path"]),
                    "output_dir": str(job["output_dir"]),
                    "elapsed_sec": float(time.time() - job["start_time"]),
                }
                for job in jobs
            ]
        status["updated_at"] = time.time()
        _write_status(status_path, status)

    while len(pending) > 0 or any(len(jobs) > 0 for jobs in active.values()):
        for gpu_id in gpu_ids:
            while len(active[gpu_id]) < int(args.jobs_per_gpu) and len(pending) > 0:
                pick_idx = _pick_pending_index()
                if pick_idx is None:
                    break
                task = pending.pop(pick_idx)
                job = _start_job(
                    task=task,
                    gpu_id=gpu_id,
                    args=args,
                    root=root,
                    log_dir=log_dir,
                )
                active[gpu_id].append(job)
                _append_controller_log(
                    controller_log,
                    f"launch gpu={gpu_id} dataset={job['dataset']} method={job['method']} effective={job['effective_name']} pid={job['proc'].pid}",
                )
                refresh_status()

        rebuilt = False
        for gpu_id in gpu_ids:
            still_running: List[Dict] = []
            for job in active[gpu_id]:
                ret = job["proc"].poll()
                if ret is None:
                    still_running.append(job)
                    continue
                job["fh"].close()
                dataset = str(job["dataset"])
                method = str(job["method"])
                effective_name = str(job["effective_name"])
                if ret == 0 and _task_done(
                        task=job["task"],
                        output_dir=Path(job["output_dir"]),
                        ba_camera_type=runner_ba_camera_type,
                        ba_shared_camera=runner_ba_shared_camera,
                        protocol_suffix=runner_protocol_suffix,
                        expected_scene_names=_expected_scenes_for_task(job["task"]),
                ):
                    task_key = f"{dataset}::{effective_name}"
                    if task_key not in status["completed"]:
                        status["completed"].append(task_key)
                    rebuilt = True
                    _append_controller_log(controller_log, f"done gpu={gpu_id} dataset={dataset} effective={effective_name} rc=0")
                else:
                    status["failed"][f"{dataset}::{effective_name}"] = {
                        "returncode": int(ret),
                        "log_path": str(job["log_path"]),
                    }
                    _append_controller_log(controller_log, f"fail gpu={gpu_id} dataset={dataset} effective={effective_name} rc={ret}")
                refresh_status()
            active[gpu_id] = still_running
        refresh_status()

        if rebuilt and bool(args.rebuild_report):
            source_roots = [str(root / f"ggpt_{d}") for d in datasets if (root / f"ggpt_{d}").exists()]
            try:
                _rebuild_report(source_roots, protocol_variant=str(args.protocol_variant))
            except Exception as exc:
                status["failed"]["__report_rebuild__"] = {"error": repr(exc)}
                _append_controller_log(controller_log, f"report_rebuild_error error={repr(exc)}")
                refresh_status()

        if len(pending) == 0 and not any(len(jobs) > 0 for jobs in active.values()):
            break
        time.sleep(float(args.poll_seconds))

    refresh_status()
    _append_controller_log(controller_log, f"exit completed={len(status['completed'])} failed={len(status['failed'])} pending={len(status['pending'])}")
    return 0 if len(status["failed"]) == 0 else 1


if __name__ == "__main__":
    try:
        exit_code = main()
    except BaseException:
        traceback.print_exc()
        raise
    raise SystemExit(exit_code)

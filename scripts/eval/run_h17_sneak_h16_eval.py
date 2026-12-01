#!/usr/bin/env python3

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ggpt_evaluation.ggpt_eval import IterativeSelfBootstrapRunner, ModelRunner, run_eval  # noqa: E402
from ggpt_evaluation.methods import GgptPipelineRunner, _load_model_exact_from_ckpt  # noqa: E402
from scripts.slurm.H.H16.h16_protocol import (  # noqa: E402
    H16_CKPT,
    H16_DEFAULT_ROOT_BASE,
    SC_SP_PROTOCOL,
    normalize_threshold_decile,
    threshold_decile_to_min_score,
)
from scripts.slurm.H.H16.run_h16_dataset_compare import _load_h16_model  # noqa: E402


@contextlib.contextmanager
def _temporary_env(updates: dict[str, str | None]):
    old = {key: os.environ.get(key) for key in updates}
    for key, value in updates.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class _EnvWrappedRunner(ModelRunner):
    def __init__(self, inner: ModelRunner, env_updates: dict[str, str | None]):
        self.inner = inner
        self.env_updates = dict(env_updates)

    def predict(self, batch):
        with _temporary_env(self.env_updates):
            return self.inner.predict(batch)

    def close(self) -> None:
        self.inner.close()


def _load_abs_or_repo_ckpt(path: str) -> str:
    raw = Path(path)
    ckpt = raw if raw.is_absolute() else (REPO_ROOT / raw)
    if ckpt.is_file() is False:
        raise FileNotFoundError(str(ckpt))
    return str(ckpt.resolve())


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "One-off H17 checkpoint sneak-peek under the H16 eval protocol. "
            "The second-pass model is loaded from --h17_ckpt, while the injected "
            "scaffold is the usual H16 ggpt_dlt_h10dga_11 prior."
        )
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--h17_ckpt", required=True)
    parser.add_argument("--root_base", default=H16_DEFAULT_ROOT_BASE)
    parser.add_argument("--sfm_points_n", type=int, default=131072)
    parser.add_argument("--dga_niter", type=int, default=300)
    parser.add_argument("--bootstrap_init_backend", choices=["h10dga", "pi3", "pi3x", "vggt"], default="h10dga")
    parser.add_argument("--dlt_reproj", type=int, default=None)
    parser.add_argument("--match_cycle", type=int, default=None)
    parser.add_argument("--match_score", type=int, default=None)
    parser.add_argument("--anchor_weight", type=float, default=3.0)
    parser.add_argument("--log_to_rerun", type=int, default=0)
    parser.add_argument("--scene_ordinals", default="")
    parser.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--gtpts_at_dlt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Oracle diagnostic only: replace DLT scaffold point values with GT points "
            "at the DLT support. Default is false for realistic sneak-peek evals."
        ),
    )
    parser.add_argument("--lock_token", default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = str(Path(args.output_dir).resolve())
    os.makedirs(output_dir, exist_ok=True)
    json_path = Path(output_dir) / f"{args.model_name}_{args.dataset}.json"
    lock_path = json_path.with_suffix(f"{json_path.suffix}.lock")
    if json_path.is_file():
        print(f"[h17-sneak] skip existing json: {json_path}")
        return 0
    lock_fd: int | None = None
    lock_token = str(args.lock_token).strip()
    owns_existing_lock = False
    if lock_path.exists() and lock_token:
        try:
            owns_existing_lock = f"token={lock_token}" in lock_path.read_text(errors="replace")
        except OSError:
            owns_existing_lock = False
    if not owns_existing_lock:
        try:
            lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            msg = f"pid={os.getpid()} time={time.time()}"
            if lock_token:
                msg += f" token={lock_token}"
            os.write(lock_fd, (msg + "\n").encode("utf-8"))
        except FileExistsError:
            print(f"[h17-sneak] skip locked task: {lock_path}")
            return 0

    try:
        dlt_reproj_decile = normalize_threshold_decile("dlt_reproj", args.dlt_reproj)
        match_cycle_decile = normalize_threshold_decile("match_cycle", args.match_cycle)
        match_score_decile = normalize_threshold_decile("match_score", args.match_score)
        dlt_reproj_min = threshold_decile_to_min_score(dlt_reproj_decile)
        match_cycle_min = threshold_decile_to_min_score(match_cycle_decile)
        match_score_min = threshold_decile_to_min_score(match_score_decile)

        h17_model = _load_model_exact_from_ckpt(_load_abs_or_repo_ckpt(args.h17_ckpt), device=device)
        h10_model = None
        if str(args.bootstrap_init_backend) == "h10dga":
            h10_model = _load_h16_model(
                repo_root=REPO_ROOT,
                ckpt_rel=H16_CKPT,
                device=device,
                scaffold_score_variant_override="",
            )

        runner = IterativeSelfBootstrapRunner(
            name=str(args.model_name),
            model=h17_model,
            device=device,
            ggpt_output_dir=output_dir,
            ba_camera_type=SC_SP_PROTOCOL.ba_camera_type,
            ba_shared_camera=SC_SP_PROTOCOL.ba_shared_camera,
            dlt_reproj_min=dlt_reproj_min,
            match_cycle_min=match_cycle_min,
            match_score_min=match_score_min,
            gt_points_at_dlt_support=bool(args.gtpts_at_dlt),
            log_to_rerun=bool(int(args.log_to_rerun)),
            sfm_iters=2,
            sfm_points_n=int(args.sfm_points_n),
            sfm_points_pct=0.0,
            sfm_backend="ggptsfm-precomputed",
            sfm_min_point_score=0.0,
            sfm_scale_mode="pred",
            alignment_verbose=0,
            sfm_input_reg_weight=0.0,
            bootstrap_init_backend=str(args.bootstrap_init_backend),
            bootstrap_init_model_override=h10_model,
        )
        runner.final_alignment = "dga-fixedcam-dltanchor"
        wrapped = _EnvWrappedRunner(
            inner=runner,
            env_updates={
                "GGPT_DGA_DLT_ANCHOR_WEIGHT": format(float(args.anchor_weight), "g"),
                "GGPT_DGA_NITER": str(int(args.dga_niter)),
                "STREAM_RERUN": "0",
                "RERUN_VIZ": "1" if int(args.log_to_rerun) else "0",
                "GGPT_DISABLE_RERUN": "0" if int(args.log_to_rerun) else "1",
            },
        )

        print(f"[h17-sneak] dataset={args.dataset}")
        print(f"[h17-sneak] model_name={args.model_name}")
        print(f"[h17-sneak] h17_ckpt={_load_abs_or_repo_ckpt(args.h17_ckpt)}")
        print(f"[h17-sneak] output_dir={output_dir}")
        print(f"[h17-sneak] scaffold=ggpt_dlt_{args.bootstrap_init_backend}, final_dga=dga-fixedcam-dltanchor")
        if bool(args.gtpts_at_dlt):
            print("[h17-sneak] gtpts_at_dlt=1")

        with _temporary_env(
            {
                "GGPT_SCENE_ORDINALS": str(args.scene_ordinals).strip() or None,
                "GGPT_SAVE_ERRORMAPS": "0",
                "GGPT_WRITE_ERRORMAP_PLY": "0",
            }
        ):
            run_eval(
                models=[str(args.model_name)],
                runners={str(args.model_name): wrapped},
                datasets=[str(args.dataset)],
                root_base=str(args.root_base),
                output_dir=output_dir,
                skip_existing=bool(args.skip_existing),
                device=device,
                stream_rerun=False,
                eval_preprocess="mast3r_512x384",
            )
        print(f"[done] {args.model_name} {args.dataset}")
        return 0
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        if lock_fd is not None or owns_existing_lock:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())

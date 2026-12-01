#!/usr/bin/env python3

import argparse
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ggpt_evaluation.ggpt_eval import run_eval
from ggpt_evaluation.methods import GgptPipelineRunner, _load_model_exact_from_ckpt


def main() -> int:
    parser = argparse.ArgumentParser("Run one GGPT pipeline row on one dataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--row_name", required=True)
    parser.add_argument("--mode", required=True, choices=["ggpt_init", "ggpt_dlt", "ggpt_post", "ggpt_post_no_gt_input_filters", "ggpt_dummy"])
    parser.add_argument(
        "--init_backend",
        default="vggt",
        choices=["vggt", "vggtomega", "da3", "pi3", "pi3x", "pi3x_with_pi3x_dlt", "pi3x_with_dlt_cams_and_points", "pi3x_with_pi3x_dlt_cams", "h10dga"],
    )
    parser.add_argument("--ckpt", default="")
    parser.add_argument(
        "--ggpt_train_run_dir",
        default="",
        help="Optional GGPT train run directory whose Hydra config defines the ggpt_post model/dataset contract.",
    )
    parser.add_argument(
        "--ggpt_ckpt_path",
        default="",
        help="Optional GGPT post checkpoint path. Relative paths are resolved by the GGPT post loader against the train run dir.",
    )
    parser.add_argument(
        "--eval_preprocess",
        default="mast3r_512x384",
        choices=["ggpt_518", "mast3r_512x384", "fullres"],
        help="Input preprocessing contract used by ggpt_eval before running the row.",
    )
    parser.add_argument(
        "--protocol",
        default="dense",
        choices=["dense", "stride4"],
        help="Metric support protocol. Use stride4 for plain-PT comparisons against dense baselines.",
    )
    parser.add_argument("--root_base", default="datasets/ggpt_datasets")
    parser.add_argument("--scene_ordinals", default="")
    parser.add_argument("--log_to_rerun", type=int, default=1)
    parser.add_argument("--ba_camera_type", default="PINHOLE", choices=["PINHOLE", "SIMPLE_PINHOLE"])
    parser.add_argument("--ba_shared_camera", type=int, default=0)
    parser.add_argument("--pi3x_dlt_chain_iters", type=int, default=1)
    parser.add_argument("--gt_mask_geo_input", type=int, default=0)
    parser.add_argument("--gt_sfm_geo_input", type=int, default=0)
    parser.add_argument("--gtpts_at_dlt", type=int, default=0)
    parser.add_argument("--dlt_reproj_min", type=float, default=None)
    parser.add_argument("--match_cycle_min", type=float, default=None)
    parser.add_argument("--match_score_min", type=float, default=None)
    args = parser.parse_args()
    if bool(int(args.gt_sfm_geo_input)) and bool(int(args.gtpts_at_dlt)):
        raise ValueError("--gt_sfm_geo_input and --gtpts_at_dlt are mutually exclusive oracle scaffold modes.")

    os.makedirs(args.output_dir, exist_ok=True)
    os.environ["RERUN_VIZ"] = "1" if int(args.log_to_rerun) != 0 else "0"
    os.environ["STREAM_RERUN"] = "0"
    os.environ["GGPT_DISABLE_RERUN"] = "0" if int(args.log_to_rerun) != 0 else "1"
    os.environ.pop("GGPT_MAX_SCENES", None)
    if str(args.scene_ordinals).strip():
        os.environ["GGPT_SCENE_ORDINALS"] = str(args.scene_ordinals).strip()
    else:
        os.environ.pop("GGPT_SCENE_ORDINALS", None)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_root = Path(args.output_dir).resolve() / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    init_model_override = None
    if str(args.init_backend) == "h10dga":
        ckpt = str((REPO_ROOT / args.ckpt).resolve())
        if os.path.isfile(ckpt) is False:
            raise FileNotFoundError(f"missing checkpoint: {ckpt}")
        init_model_override = _load_model_exact_from_ckpt(ckpt_path=ckpt, device=device)

    runner = GgptPipelineRunner(
        mode=str(args.mode),
        device=device,
        init_backend=str(args.init_backend),
        init_model_override=init_model_override,
        ba_camera_type=str(args.ba_camera_type),
        ba_shared_camera=bool(int(args.ba_shared_camera)),
        pi3x_dlt_chain_iters=int(args.pi3x_dlt_chain_iters),
        ggpt_train_run_dir=str(args.ggpt_train_run_dir).strip() or None,
        ggpt_ckpt_path=str(args.ggpt_ckpt_path).strip() or None,
        gt_mask_geo_input=bool(int(args.gt_mask_geo_input)),
        gt_sfm_geo_input=bool(int(args.gt_sfm_geo_input)),
        gt_points_at_dlt_support=bool(int(args.gtpts_at_dlt)),
        dlt_reproj_min=args.dlt_reproj_min,
        match_cycle_min=args.match_cycle_min,
        match_score_min=args.match_score_min,
        disk_cache_root=str(cache_root),
    )

    run_eval(
        models=[str(args.row_name)],
        runners={str(args.row_name): runner},
        datasets=[str(args.dataset)],
        root_base=str(args.root_base),
        output_dir=str(args.output_dir),
        skip_existing=False,
        device=device,
        stream_rerun=False,
        shared_eval_mask_mode=str(args.protocol),
        shared_eval_mask_stride=4,
        eval_preprocess=str(args.eval_preprocess),
        shared_eval_cache_root=str(cache_root),
    )
    print(f"[done] output_dir={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Read one pair per named validation root and run both native validation backends, without training."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from ggpt_evaluation.utils.scaffold_checkpoint import load_scaffold_model
    import train_mast3r  # registers the native model/loss constructors
    import dust3r.training as trainer
    from dust3r.datasets import custom_collate
    from dust3r.datasets.precomputed import PrecomputedDataset
    from dust3r.inference import loss_of_one_batch
    from scripts.benchmark_scaffold3d import TABLE
    from scripts.precompute.prepare_final_validation import SPLITS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--precomputed", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path, help="Scaffold3D checkpoint to validate.")
    p.add_argument("--splits", nargs="+", choices=SPLITS, required=True)
    args = p.parse_args()
    recipe = {r[0]: r[1] for r in json.loads((ROOT / "configs/scaffold3d/final-stage.json").read_text()) if len(r) == 2}
    point_fraction = float(recipe.get("--sfm_points_pct", train_mast3r.get_args_parser().get_default("sfm_points_pct")))
    device = torch.device("cuda")
    torch.manual_seed(0)
    model = load_scaffold_model(args.checkpoint, device)
    test_criterion = eval(recipe["--test_criterion"], vars(trainer)).to(device)
    with torch.no_grad():
        for key in args.splits:
            # Select the unchanged validation term from the trusted release config.
            token = "{PRECOMPUTED}/test_h10_" + key
            term, = [t for t in recipe["--test_dataset"].split(" + ") if token + "'" in t]
            # Replace only trusted *string literals*, not Python code from a CLI path.
            draw = args.precomputed.resolve() / f"test_h10_{key}"
            term = term.replace(repr(token), repr(str(draw))).replace(
                repr(token + "/shard_all/ggptsfm_dlt"), repr(str(draw / "shard_all/ggptsfm_dlt")))
            dataset = eval(term, {"PrecomputedDataset": PrecomputedDataset})
            views, pairs = dataset[0]
            if len(views) != 2 or any(v["dataset"] != "GGPT/" + key or v["label"] not in TABLE["splits"][key]
                                     or v["scaffold_selected_source"] != "ggptsfm_dlt" or v["scaffold_fallback_to_gt"]
                                     for v in views):
                raise ValueError(f"{key}: unexpected validation views or scaffold source")
            for v in views:
                pts = torch.as_tensor(v["scaffold_cache"]["pts3d"])
                if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not pts.isfinite().all():
                    raise ValueError(f"{key}: empty or invalid cached geometry")
            if not torch.as_tensor(pairs[0, 1][2]).any():
                raise ValueError(f"{key}: missing validation correspondences")
            for backend in recipe["--sfm_eval_backends"].split(","):
                loss, detail = loss_of_one_batch(
                    custom_collate([(views, pairs)]), model, test_criterion, device,
                    symmetrize_batch=True, ret="loss", sfm_iters=int(recipe["--sfm_iters"]),
                    sfm_points_n=int(recipe["--sfm_points_n"]), sfm_points_pct=point_fraction,
                    sfm_backend=backend, sfm_gt_overlap_mode=recipe["--sfm_gt_overlap_mode"],
                    sfm_scale_mode=recipe["--sfm_scale_mode"],
                    sfm_min_point_score=float(recipe["--sfm_min_point_score"]),
                    iteration_idx=0)
                n = detail.get("iter01/sfm_points_count", 0)
                if loss.numel() != 1 or not loss.isfinite().item() or not n > 0:
                    raise ValueError(f"{key}/{backend}: invalid validation loss or no conditioning points")
                print(json.dumps(dict(split=key, scene=views[0]["label"], views=[v["instance"] for v in views],
                                      backend=backend, iter01_mean_support=n, validation_loss=loss.item())), flush=True)


if __name__ == "__main__":
    main()

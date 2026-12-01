"""Check a trusted, locally prepared stage-4 draw without training or writing weights."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_pair(draw, index, known):
    import torch
    from dust3r.datasets.precomputed import PrecomputedDataset

    caches = draw / "shard_all"
    base, calibrated = caches / "ggptsfm_dlt", caches / "ggptsfm_dlt_known_intr"
    expected = calibrated if known else base
    dataset = PrecomputedDataset(
        ROOT=str(draw), pair_sampling="first", allow_missing_scaffold=False,
        scaffold_dir=str(base), scaffold_known_intr_dir=str(calibrated),
        scaffold_known_intr_prob=float(known), scaffold_fallback_mode="none",
    )
    views, pairs = dataset[index]
    for view in views:
        if view["scaffold_selected_source"] != expected.name:
            raise ValueError(f"Expected {expected.name}, got {view['scaffold_selected_source']}")
        points = torch.as_tensor(view["scaffold_cache"]["pts3d"])
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not torch.isfinite(points).all():
            raise ValueError("Selected pair has no usable finite scaffold points")
        print(f"{expected.name}: {view['label']}, {len(points)} points")
    if not torch.as_tensor(pairs[0, 1][2]).any():
        raise ValueError("Selected pair has no valid ground-truth correspondences")
    return views, pairs


def check_losses(pair, checkpoint, check_point_gradients=False):
    """Exercise each training supervision path on the same pair, with no optimizer."""
    import json
    import torch
    import train_mast3r  # registers the original MASt3R model and training criterion
    import dust3r.training as trainer
    from dust3r.datasets import custom_collate
    from dust3r.inference import loss_of_one_batch
    from ggpt_evaluation.utils.scaffold_checkpoint import load_scaffold_model

    if not torch.cuda.is_available():
        raise RuntimeError("--checkpoint requires CUDA")
    # The expressions below are from the checked-in recipe, not from the weight file.
    rows = json.loads((ROOT / "configs/scaffold3d/final-stage.json").read_text())
    recipe = {row[0]: row[1] for row in rows if len(row) == 2}
    device = torch.device("cuda")
    model = load_scaffold_model(checkpoint, device).train()
    criterion = eval(recipe["--train_criterion"], vars(trainer)).to(device)
    budget = trainer._sample_train_sfm_points_n(
        0, 0, 0, int(recipe["--sfm_points_n_min"]), int(recipe["--sfm_points_n_max"]),
        float(recipe["--sfm_points_n_div10_prob"]),
    )
    with torch.set_grad_enabled(check_point_gradients):
        for backend in ("gt", recipe["--sfm_backend"]):
            loss, _ = loss_of_one_batch(
                custom_collate([pair]), model, criterion, device, symmetrize_batch=True,
                ret="loss", sfm_iters=int(recipe["--sfm_iters"]), sfm_points_n=budget,
                sfm_gt_overlap_mode=recipe["--sfm_gt_overlap_mode"], sfm_backend=backend,
                iteration_idx=0,
            )
            if loss.numel() != 1 or not torch.isfinite(loss).item():
                raise ValueError(f"Non-finite or non-scalar training loss for {backend}")
            print(f"{backend}: finite training loss (no optimizer step)")
            if check_point_gradients:
                grads = torch.autograd.grad(loss, tuple(model.point_encoder.parameters()), allow_unused=True)
                active = [g for g in grads if g is not None]
                if not active or not all(torch.isfinite(g).all().item() for g in active):
                    raise ValueError(f"Missing or nonfinite point-encoder gradients for {backend}")
                if not any(torch.count_nonzero(g).item() for g in active):
                    raise ValueError(f"Zero point-encoder gradient for {backend}")
                print(f"{backend}: finite, nonzero gradient reaches the point encoder (no optimizer step)")
                del loss, grads, active


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("draw", type=Path)
    p.add_argument("--sample", type=int, default=0, help="Zero-based sample index in the prepared draw")
    p.add_argument("--checkpoint", type=Path, help="Also check the training loss on CUDA using trusted final-model weights")
    p.add_argument("--check-point-gradients", action="store_true", help="Also differentiate each loss with respect to the point encoder; does not update weights")
    args = p.parse_args()
    if args.sample < 0:
        p.error("--sample must be nonnegative")
    if args.check_point_gradients and not args.checkpoint:
        p.error("--check-point-gradients requires --checkpoint")
    check_pair(args.draw.resolve(), args.sample, False)
    calibrated_pair = check_pair(args.draw.resolve(), args.sample, True)
    if args.checkpoint:
        check_losses(calibrated_pair, args.checkpoint, args.check_point_gradients)


if __name__ == "__main__":
    main()

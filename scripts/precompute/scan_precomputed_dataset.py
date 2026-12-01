#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time

from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dust3r.datasets.precomputed import PrecomputedDataset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan a precomputed dataset end-to-end and report failures."
    )
    parser.add_argument("--root", required=True, help="Precomputed dataset root.")
    parser.add_argument("--index-path", help="Override index.jsonl path.")
    parser.add_argument("--scaffold-dir", help="Override GGPT-SfM output directory.")
    parser.add_argument("--scaffold-known-intr-dir", help="Optional GGPT-SfM known-intrinsics cache directory.")
    parser.add_argument(
        "--scaffold-known-intr-prob",
        type=float,
        default=0.0,
        help="Fixed per-sample probability of using the known-intrinsics cache dir.",
    )
    parser.add_argument(
        "--pair-sampling",
        choices=("random", "first"),
        default="random",
        help="Pair sampling mode.",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed.")
    parser.add_argument(
        "--no-scaffold",
        action="store_true",
        help="Disable GGPT-SfM loading.",
    )
    parser.add_argument(
        "--strict-scaffold",
        action="store_true",
        help="Fail if a GGPT-SfM cache file is missing.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1000,
        help="Progress log frequency.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=288,
        help="Dataloader worker processes.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Dataloader batch size.",
    )
    parser.add_argument(
        "--print-traceback",
        action="store_true",
        help="Print full traceback on failure.",
    )
    return parser.parse_args()


def _collate(batch):
    return batch


def main() -> int:
    args = _parse_args()
    dataset = PrecomputedDataset(
        ROOT=args.root,
        pair_sampling=args.pair_sampling,
        seed=args.seed,
        index_path=args.index_path,
        scaffold_dir=args.scaffold_dir,
        scaffold_known_intr_dir=args.scaffold_known_intr_dir,
        scaffold_known_intr_prob=args.scaffold_known_intr_prob,
        use_scaffold=not args.no_scaffold,
        allow_missing_scaffold=not args.strict_scaffold,
    )

    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        persistent_workers=int(args.num_workers) > 0,
        prefetch_factor=2 if int(args.num_workers) > 0 else None,
        collate_fn=_collate,
    )

    total = len(dataset)
    start = time.time()
    processed = 0

    pbar = tqdm(total=total, desc="scan_precomputed", unit="sample")
    for batch in loader:
        processed += len(batch)
        pbar.update(len(batch))
        if processed % args.log_every == 0 or processed >= total:
            elapsed = time.time() - start
            rate = processed / elapsed if elapsed > 0 else 0.0
            print(f"[OK] {processed}/{total} ({rate:.1f} it/s)")
            pbar.set_postfix(rate=f"{rate:.1f}/s")
    pbar.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate per-shard GGPT-SfM cache coverage against shard manifests."
    )
    parser.add_argument("--root", type=Path, required=True, help="Precomputed dataset root")
    parser.add_argument("--kind", required=True, help="Cache kind, e.g. ggptsfm_dlt")
    parser.add_argument(
        "--min_fill_pct",
        type=float,
        default=1.0,
        help="Minimum required fill ratio per shard and globally",
    )
    parser.add_argument(
        "--print_limit",
        type=int,
        default=20,
        help="Max number of incomplete shard examples to print",
    )
    parser.add_argument(
        "--write_json",
        type=Path,
        default=None,
        help="Optional path to write the summary JSON",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    shards_dir = root / "shards"
    if not shards_dir.exists():
        raise FileNotFoundError(f"Missing shards dir: {shards_dir}")
    if not (0.0 < args.min_fill_pct <= 1.0):
        raise ValueError(f"--min_fill_pct must be in (0, 1], got {args.min_fill_pct}")

    shard_paths = sorted(shards_dir.glob("shard_*.jsonl"))
    if not shard_paths:
        raise FileNotFoundError(f"No shard jsonl files found under {shards_dir}")

    expected_total = 0
    matched_total = 0
    actual_files_total = 0
    extra_total = 0
    shards_gt0 = 0
    shards_ge95 = 0
    shards_full = 0
    required_min = args.min_fill_pct
    bad_shards: list[dict[str, object]] = []
    missing_by_dataset: Counter[str] = Counter()
    incomplete_examples: list[str] = []

    for shard_path in shard_paths:
        shard_id = shard_path.stem.replace("shard_", "")
        cache_dir = root / f"shard_{shard_id}" / args.kind
        actual_names: set[str] = set()
        if cache_dir.exists():
            with os.scandir(cache_dir) as it:
                for ent in it:
                    if ent.is_file() and ent.name.endswith(".pt"):
                        actual_names.add(Path(ent.name).stem)

        expected_names: set[str] = set()
        with shard_path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                sample_id = rec["id_str"]
                expected_names.add(sample_id)
                if sample_id not in actual_names:
                    missing_by_dataset[rec["dataset"]] += 1

        expected = len(expected_names)
        matched = len(actual_names & expected_names)
        missing_names = expected_names - actual_names
        extra_names = actual_names - expected_names
        fill = (matched / expected) if expected else 1.0
        expected_total += expected
        matched_total += matched
        actual_files_total += len(actual_names)
        extra_total += len(extra_names)
        if matched > 0:
            shards_gt0 += 1
        if fill >= 0.95 and len(extra_names) == 0:
            shards_ge95 += 1
        if len(missing_names) == 0 and len(extra_names) == 0:
            shards_full += 1
        if fill + 1e-12 < required_min or len(extra_names) > 0:
            bad_shards.append(
                {
                    "shard_id": shard_id,
                    "expected": expected,
                    "matched": matched,
                    "actual_files": len(actual_names),
                    "missing": len(missing_names),
                    "extra": len(extra_names),
                    "fill_pct": 100.0 * fill,
                }
            )
        elif (len(missing_names) > 0 or len(extra_names) > 0) and len(incomplete_examples) < args.print_limit:
            suffix = ""
            if len(extra_names) > 0:
                suffix = f" (+{len(extra_names)} extra)"
            incomplete_examples.append(f"{shard_id}:{matched}/{expected}{suffix}")

    global_fill = (matched_total / expected_total) if expected_total else 1.0
    summary = {
        "root": str(root),
        "kind": args.kind,
        "shards": len(shard_paths),
        "expected_total": expected_total,
        "actual_total": matched_total,
        "actual_files_total": actual_files_total,
        "missing_total": expected_total - matched_total,
        "extra_total": extra_total,
        "global_fill_pct": 100.0 * global_fill,
        "shards_gt0": shards_gt0,
        "shards_ge95": shards_ge95,
        "shards_full": shards_full,
        "min_fill_pct_required": 100.0 * args.min_fill_pct,
        "bad_shard_count": len(bad_shards),
        "bad_shards": bad_shards[: args.print_limit],
        "incomplete_examples": incomplete_examples,
        "missing_by_dataset_top20": missing_by_dataset.most_common(20),
    }

    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return 0 if not bad_shards and global_fill + 1e-12 >= args.min_fill_pct else 1


if __name__ == "__main__":
    raise SystemExit(main())

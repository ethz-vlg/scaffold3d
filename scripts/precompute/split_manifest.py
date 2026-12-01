#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path
from typing import List, Dict, Any


def _load_index(index_path: Path) -> List[Dict[str, Any]]:
    records = []
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Split manifest index.jsonl into shards.")
    parser.add_argument("--manifest_dir", required=True)
    parser.add_argument("--index", default=None, help="Override index.jsonl path.")
    parser.add_argument("--out_dir", default=None, help="Output shards directory.")
    parser.add_argument("--num_shards", type=int, default=0)
    parser.add_argument("--shard_size", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir)
    index_path = Path(args.index) if args.index else manifest_dir / "index.jsonl"
    out_dir = Path(args.out_dir) if args.out_dir else manifest_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = _load_index(index_path)
    total = len(records)
    if total == 0:
        raise ValueError(f"No records found in {index_path}")

    if args.shuffle:
        import random

        rng = random.Random(args.seed)
        rng.shuffle(records)

    if args.num_shards <= 0 and args.shard_size <= 0:
        raise ValueError("Provide --num_shards or --shard_size.")
    if args.num_shards <= 0:
        args.num_shards = int(math.ceil(total / args.shard_size))
    if args.shard_size <= 0:
        args.shard_size = int(math.ceil(total / args.num_shards))

    shard_meta = {
        "total_records": total,
        "num_shards": args.num_shards,
        "shard_size": args.shard_size,
        "index_path": str(index_path),
        "shards": [],
    }

    for shard_id in range(args.num_shards):
        start = shard_id * args.shard_size
        end = min(total, (shard_id + 1) * args.shard_size)
        if start >= total:
            break
        shard_records = records[start:end]
        shard_path = out_dir / f"shard_{shard_id:05d}.jsonl"
        with shard_path.open("w", encoding="utf-8") as f:
            for rec in shard_records:
                f.write(json.dumps(rec) + "\n")
        shard_meta["shards"].append(
            {
                "shard_id": shard_id,
                "count": len(shard_records),
                "path": str(shard_path),
            }
        )

    (out_dir / "shards_meta.json").write_text(json.dumps(shard_meta, indent=2), encoding="utf-8")
    print(f"Wrote {len(shard_meta['shards'])} shards to {out_dir}")


if __name__ == "__main__":
    main()

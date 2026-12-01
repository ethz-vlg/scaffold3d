#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge manifest part indices into one index.jsonl.")
    parser.add_argument("--manifest_dir", required=True)
    parser.add_argument("--index_glob", default="index.part*.jsonl")
    parser.add_argument("--meta_glob", default="index_meta.part*.json")
    parser.add_argument("--out_index", default="index.jsonl")
    parser.add_argument("--out_meta", default="index_meta.json")
    parser.add_argument("--require_parts", type=int, default=0)
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir)
    index_paths = sorted(manifest_dir.glob(args.index_glob))
    if not index_paths:
        raise FileNotFoundError(f"No part indices found with glob '{args.index_glob}' in {manifest_dir}")
    if args.require_parts > 0 and len(index_paths) != args.require_parts:
        raise RuntimeError(f"Expected {args.require_parts} part indices, found {len(index_paths)}")

    records: List[Dict[str, Any]] = []
    seen_id: set[int] = set()
    seen_id_str: set[str] = set()
    seen_sample_path: set[str] = set()

    for index_path in index_paths:
        part_records = _load_jsonl(index_path)
        for rec in part_records:
            sample_path = str(rec.get("sample_path", ""))
            rec_id = int(rec["id"])
            rec_id_str = str(rec["id_str"])

            if rec_id in seen_id:
                raise RuntimeError(f"Duplicate id={rec_id} across part indices")
            if rec_id_str in seen_id_str:
                raise RuntimeError(f"Duplicate id_str={rec_id_str} across part indices")
            if sample_path in seen_sample_path:
                raise RuntimeError(f"Duplicate sample_path={sample_path} across part indices")

            seen_id.add(rec_id)
            seen_id_str.add(rec_id_str)
            seen_sample_path.add(sample_path)
            records.append(rec)

    records.sort(key=lambda x: int(x["id"]))

    counts_by_dataset: Dict[str, int] = {}
    counts_by_views: Dict[str, int] = {}
    for rec in records:
        dataset = str(rec.get("dataset", "unknown"))
        nviews = int(rec.get("num_views", 0))
        counts_by_dataset[dataset] = counts_by_dataset.get(dataset, 0) + 1
        counts_by_views[str(nviews)] = counts_by_views.get(str(nviews), 0) + 1

    out_index_path = manifest_dir / args.out_index
    with out_index_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    meta_paths = sorted(manifest_dir.glob(args.meta_glob))
    if args.require_parts > 0 and meta_paths and len(meta_paths) != args.require_parts:
        raise RuntimeError(f"Expected {args.require_parts} part meta files, found {len(meta_paths)}")
    if not meta_paths:
        raise RuntimeError(f"No part metadata found with glob '{args.meta_glob}' in {manifest_dir}")

    datasets = set()
    seeds = set()
    num_parts_vals = set()
    id_offsets = set()
    batch_size_vals = set()
    part_total_samples = 0
    for meta_path in meta_paths:
        meta = _load_json(meta_path)
        datasets.add(str(meta.get("dataset", "")))
        seeds.add(int(meta.get("seed", 0)))
        num_parts_vals.add(int(meta.get("num_parts", 1)))
        id_offsets.add(int(meta.get("id_offset", 0)))
        if "batch_size" not in meta:
            raise RuntimeError(f"Part metadata missing batch_size: {meta_path}")
        batch_size_vals.add(int(meta["batch_size"]))
        part_total_samples += int(meta.get("total_samples", 0))

    if len(datasets) != 1:
        raise RuntimeError(f"Part metadata disagree on dataset strings: {sorted(datasets)}")
    if len(seeds) != 1:
        raise RuntimeError(f"Part metadata disagree on seeds: {sorted(seeds)}")
    if len(num_parts_vals) != 1:
        raise RuntimeError(f"Part metadata disagree on num_parts: {sorted(num_parts_vals)}")
    declared_num_parts = next(iter(num_parts_vals))
    if declared_num_parts != len(index_paths):
        raise RuntimeError(
            f"Part metadata declares num_parts={declared_num_parts}, but found {len(index_paths)} part indices"
        )
    if len(batch_size_vals) != 1:
        raise RuntimeError(f"Part metadata disagree on batch_size: {sorted(batch_size_vals)}")
    batch_size = next(iter(batch_size_vals))

    if meta_paths and part_total_samples != len(records):
        raise RuntimeError(
            f"Merged record count mismatch: records={len(records)} vs sum(meta.total_samples)={part_total_samples}"
        )
    if batch_size <= 0:
        raise RuntimeError(f"Invalid batch_size={batch_size}")
    if len(records) % batch_size != 0:
        raise RuntimeError(
            f"total_samples={len(records)} must be divisible by batch_size={batch_size} for ChunkSampler."
        )

    out_meta = {
        "merged_from_indices": [p.name for p in index_paths],
        "merged_from_meta": [p.name for p in meta_paths],
        "dataset": next(iter(datasets)) if datasets else "",
        "seed": next(iter(seeds)) if seeds else 0,
        "num_parts": len(index_paths),
        "num_parts_declared": next(iter(num_parts_vals)) if num_parts_vals else 0,
        "id_offsets": sorted(id_offsets),
        "total_samples": len(records),
        "batch_size": batch_size,
        "counts_by_dataset": counts_by_dataset,
        "counts_by_views": counts_by_views,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_meta_path = manifest_dir / args.out_meta
    out_meta_path.write_text(json.dumps(out_meta, indent=2), encoding="utf-8")

    print(f"Merged {len(index_paths)} parts -> {out_index_path}")
    print(f"Total samples: {len(records)}")
    print(f"Meta: {out_meta_path}")


if __name__ == "__main__":
    main()

"""Materialize one stage-4 validation root with the original manifest and SfM builders."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from ggpt_evaluation.dataset_specs import DATASETS
from scripts.benchmark_scaffold3d import ROOT, TABLE, input_tree


SPLITS = ("scannetpp_4", "eth3d_4", "tandt_4", "4ddress")


def call(module, args):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True, type=Path, help="Extracted GGPT evaluation data, never a training root.")
    p.add_argument("--precomputed", required=True, type=Path, help="Parent for NEW test_h10_* outputs.")
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--smoke-one", action="store_true", help="Write only one scene under PRECOMPUTED/smoke/test_h10_*.")
    a = p.parse_args()
    raw, key = a.data_root.resolve(), a.split
    split = raw / DATASETS[key].rel_root
    expected = set(TABLE["splits"][key])
    ids = {x.name for x in split.iterdir() if x.is_dir()}
    if ids != expected or input_tree(split) != TABLE["input_trees"][key]:
        raise ValueError(f"{key}: wrong scenes or input bytes for the pinned GGPT split")
    count = len(ids)
    print(f"{key}: verified {count} scenes and pinned input tree {TABLE['input_trees'][key]}", flush=True)
    dest = a.precomputed.resolve()
    if dest.is_relative_to(raw):
        p.error("output must be outside the input dataset")
    dest = (dest / "smoke" if a.smoke_one else dest) / f"test_h10_{key}"
    dest.mkdir(parents=True, exist_ok=False)
    expr = (f"{count} @ GGPTEval(ROOT={str(raw)!r}, dataset_key={key!r}, split='test', "
            "resolution=(512,384), num_views=4, n_corres=8192, nneg=0.5, seed=72, how_to_get_to_landscape='rotate')")
    # With drop_last=True one batch of exactly count covers the full split. For
    # a smoke avoid decoding the entire split only to discard all but one scene.
    call("scripts.precompute.build_manifest",
         ["--out_root", dest, "--dataset", expr, "--seed", 0, "--batch_size", 1 if a.smoke_one else count,
          "--num_workers", 0, "--batch_workers", 1] + (["--max_samples", 1] if a.smoke_one else []))
    records = [json.loads(row) for row in (dest / "index.jsonl").read_text().splitlines()]
    labels = {r["label"] for r in records}
    if ((len(records) != (1 if a.smoke_one else count)) or len(labels) != len(records)
            or not labels <= expected or any(r["dataset"] != f"GGPT/{key}" or r["num_views"] != 4
                                            or r["num_pairs"] != 6 for r in records)):
        raise ValueError(f"{key}: incomplete, duplicate or unexpected validation draw")
    call("scripts.precompute.precompute_ggptsfm",
         ["--manifest_dir", dest, "--out_root", dest, "--feedforward_model", "vggt-point",
          "--match_models", "romav2-base", "--camera_type", "PINHOLE", "--variants", "dlt", "--num_workers", 0])
    missing = [r["id_str"] for r in records
               if not (dest / "shard_all" / "ggptsfm_dlt" / (r["id_str"] + ".pt")).is_file()]
    if missing:
        raise RuntimeError(f"{key}: missing required estimated DLT caches: {missing}")
    print(f"{dest}: {len(records)} four-view samples and estimated DLT cache files")


if __name__ == "__main__":
    main()

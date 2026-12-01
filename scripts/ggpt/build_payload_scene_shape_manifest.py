#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
import json
import os
from pathlib import Path


REQUIRED_OUTPUTS = (
    "gt.bin",
    "ff_outputs.bin",
    "vggt_cnn_features.bin",
    "vggt_dpt_tokens.bin",
)


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build a DenseTrainDataset version-2 scene-shape manifest directly "
            "from shard payload roots plus extracted scene metadata."
        )
    )
    parser.add_argument(
        "--payload-root-base",
        required=True,
        help="Root containing shard_*/save/<dataset_name>/<scene_name> payload scenes.",
    )
    parser.add_argument(
        "--extracted-root-base",
        required=True,
        help="Root containing shard_*/<scene_name>/scene_meta.json extracted scenes.",
    )
    parser.add_argument(
        "--scene-root",
        required=True,
        help=(
            "Logical DenseTrainDataset scene_root. The manifest is written under "
            "this directory, but scene_data_path entries point at the payload scenes."
        ),
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Payload dataset name under shard_*/save/. Defaults to basename(scene_root).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path. Defaults to <scene_root>/scene_shape_manifest.json.",
    )
    parser.add_argument(
        "--output-width",
        type=int,
        default=518,
        help="FeedForward preprocess output width. Use 504 for DA3, 518 otherwise.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=64,
        help="Parallel workers used while walking payload shards.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing chunk files and final manifest.",
    )
    args = parser.parse_args()

    args.payload_root_base = Path(os.path.realpath(os.path.expanduser(args.payload_root_base)))
    args.extracted_root_base = Path(os.path.realpath(os.path.expanduser(args.extracted_root_base)))
    args.scene_root = Path(os.path.realpath(os.path.expanduser(args.scene_root)))
    args.scene_root.mkdir(parents=True, exist_ok=True)
    if args.dataset_name is None:
        args.dataset_name = args.scene_root.name
    if args.output is None:
        args.output = args.scene_root / "scene_shape_manifest.json"
    else:
        args.output = Path(os.path.realpath(os.path.expanduser(args.output)))
    if args.output_width <= 0:
        raise ValueError(f"output_width must be positive, got {args.output_width}")
    if args.num_workers <= 0:
        raise ValueError(f"num_workers must be positive, got {args.num_workers}")
    if not args.payload_root_base.is_dir():
        raise ValueError(f"payload_root_base does not exist: {args.payload_root_base}")
    if not args.extracted_root_base.is_dir():
        raise ValueError(f"extracted_root_base does not exist: {args.extracted_root_base}")
    return args


def _infer_ff_hw(true_h, true_w, output_width):
    # FeedForward preprocess canonically rotates portrait views to landscape,
    # fixes the long side to output_width, and snaps the short side to a 14-pixel grid.
    if true_w == output_width and true_h % 14 == 0:
        return int(true_h), int(true_w)
    if true_w < true_h:
        true_w, true_h = true_h, true_w
    ff_h = round(output_width * true_h / true_w / 14) * 14
    return int(ff_h), int(output_width)


def _iter_complete_payload_scenes(payload_scene_root):
    for scene_dir in sorted(payload_scene_root.iterdir()):
        if not scene_dir.is_dir():
            continue
        if not all((scene_dir / name).is_file() for name in REQUIRED_OUTPUTS):
            continue
        yield scene_dir


def _build_shard_chunk(shard_root, *, extracted_root_base, dataset_name, output_width, chunk_root, overwrite):
    payload_scene_root = shard_root / "save" / dataset_name
    if not payload_scene_root.is_dir():
        return shard_root.name, 0

    chunk_path = chunk_root / f"{shard_root.name}.jsonl"
    if chunk_path.exists() and not overwrite:
        with open(chunk_path, "r", encoding="utf-8") as f:
            count = sum(1 for _ in f)
        return shard_root.name, count

    extracted_scene_root = extracted_root_base / shard_root.name
    count = 0
    with open(chunk_path, "w", encoding="utf-8") as out:
        for payload_scene in _iter_complete_payload_scenes(payload_scene_root):
            extracted_scene = extracted_scene_root / payload_scene.name
            meta_path = extracted_scene / "scene_meta.json"
            if not meta_path.is_file():
                raise ValueError(f"missing scene_meta.json for payload scene {payload_scene}")
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            frames = meta.get("frames")
            if not isinstance(frames, list) or len(frames) == 0:
                raise ValueError(f"scene_meta.json has no frames for {payload_scene}")
            true_h, true_w = frames[0]["true_shape_hw"]
            ff_h, ff_w = _infer_ff_hw(int(true_h), int(true_w), output_width)
            record = {
                "scene_data_path": str(payload_scene.resolve()),
                "scene_name": payload_scene.name,
                "view_count": int(meta["num_views"]),
                "height": ff_h,
                "width": ff_w,
                "has_sfm_dlt": bool((payload_scene / "sfm_dlt_outputs.bin").is_file()),
            }
            out.write(json.dumps(record, separators=(",", ":")))
            out.write("\n")
            count += 1
    return shard_root.name, count


def _write_manifest(output_path, *, scene_root, chunk_root, num_entries):
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as out:
        out.write("{\n")
        out.write('  "version": 2,\n')
        out.write(f'  "scene_root": {json.dumps(str(scene_root))},\n')
        out.write(f'  "num_entries": {int(num_entries)},\n')
        out.write('  "entries": [\n')
        first = True
        for chunk_path in sorted(chunk_root.glob("shard_*.jsonl")):
            with open(chunk_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n")
                    if line == "":
                        continue
                    if not first:
                        out.write(",\n")
                    out.write("    ")
                    out.write(line)
                    first = False
        out.write("\n  ]\n}\n")
    tmp_path.replace(output_path)


def main():
    args = _parse_args()
    if args.output.exists() and not args.overwrite:
        raise ValueError(f"output already exists: {args.output} (pass --overwrite)")

    chunk_root = args.scene_root / ".scene_shape_manifest_chunks"
    chunk_root.mkdir(parents=True, exist_ok=True)

    shard_roots = sorted(path for path in args.payload_root_base.glob("shard_*") if path.is_dir())
    if not shard_roots:
        raise ValueError(f"no shard roots found under {args.payload_root_base}")

    total_entries = 0
    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        future_to_shard = {
            executor.submit(
                _build_shard_chunk,
                shard_root,
                extracted_root_base=args.extracted_root_base,
                dataset_name=args.dataset_name,
                output_width=args.output_width,
                chunk_root=chunk_root,
                overwrite=args.overwrite,
            ): shard_root.name
            for shard_root in shard_roots
        }
        for done_idx, future in enumerate(as_completed(future_to_shard), start=1):
            shard_name, count = future.result()
            total_entries += int(count)
            print(
                f"manifest chunk {done_idx}/{len(future_to_shard)} "
                f"{shard_name}: {count} scenes (running total {total_entries})"
            )

    _write_manifest(
        args.output,
        scene_root=str(args.scene_root.resolve()),
        chunk_root=chunk_root,
        num_entries=total_entries,
    )
    print(
        "Wrote payload-backed scene-shape manifest with "
        f"{total_entries} scenes to {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm


DATASET_SOURCES = {
    "scannetpp_4": Path("outputs/benchmark/sfm_vggt-depth-romav2-base/save/scannetpp_4views"),
    "eth3d_4": Path("outputs/benchmark/sfm_vggt-depth-romav2-base/save/eth3d_4views"),
    "tandt_4": Path("outputs/benchmark/sfm_vggt-depth-romav2-base/save/tandt_4views"),
    "dexycb_4a": Path("outputs/benchmark/sfm_vggt-depth-romav2-base/save/dexycb_4a"),
    "4ddress": Path("outputs/benchmark/sfm_vggt-point-romav2-base/save/4ddress"),
    "mvdvrk": Path("outputs/benchmark/sfm_vggt-depth-romav2-base/save/mvdvrk"),
}

REQUIRED_PAYLOADS = ("ff_outputs.bin", "gt.bin", "sfm_dlt_outputs.bin")
OPTIONAL_PAYLOADS = ("vggt_cnn_features.bin", "vggt_dpt_tokens.bin")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare the canonical six GGPT eval sets as DenseEvalDataset payload roots."
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Destination root containing one subdirectory per eval dataset.",
    )
    parser.add_argument(
        "--overwrite-links",
        action="store_true",
        help="Replace stale payload symlinks inside the destination root.",
    )
    return parser.parse_args()


def _iter_source_scenes(source_root: Path):
    if not source_root.is_dir():
        raise ValueError(f"source root does not exist: {source_root}")
    for scene_dir in sorted(source_root.iterdir()):
        if not scene_dir.is_dir():
            continue
        missing = [name for name in REQUIRED_PAYLOADS if not (scene_dir / name).is_file()]
        if missing:
            raise ValueError(f"source scene {scene_dir} is missing required payloads: {missing}")
        yield scene_dir


def _link_payload(src: Path, dst: Path, *, overwrite_links: bool):
    target = os.path.relpath(src, start=dst.parent)
    if dst.is_symlink():
        if os.readlink(dst) == target:
            return
        if overwrite_links:
            dst.unlink()
        else:
            raise ValueError(f"stale symlink exists at {dst}; rerun with --overwrite-links")
    elif dst.exists():
        raise ValueError(f"refusing to overwrite non-symlink payload at {dst}")
    dst.symlink_to(target)


def _load_scene_shape(scene_dir: Path):
    payload_path = scene_dir / "ff_outputs.bin"
    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    points = payload.get("points") if isinstance(payload, dict) else None
    if not torch.is_tensor(points) or points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError(
            f"expected points [V,H,W,3] in {payload_path}, got "
            f"{None if not torch.is_tensor(points) else tuple(points.shape)}"
        )
    return int(points.shape[0]), int(points.shape[1]), int(points.shape[2])


def main():
    args = _parse_args()
    repo_root = _repo_root()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    sources_record = {}
    manifest_entries = []
    dataset_counts = {}
    for dataset_name, source_rel in DATASET_SOURCES.items():
        source_root = (repo_root / source_rel).resolve()
        target_dataset_root = output_root / dataset_name
        target_dataset_root.mkdir(parents=True, exist_ok=True)
        sources_record[dataset_name] = str(source_root)

        scene_dirs = list(_iter_source_scenes(source_root))
        dataset_counts[dataset_name] = len(scene_dirs)
        for source_scene in tqdm(scene_dirs, desc=f"link {dataset_name}"):
            target_scene = target_dataset_root / source_scene.name
            target_scene.mkdir(parents=True, exist_ok=True)
            for payload_name in REQUIRED_PAYLOADS:
                _link_payload(
                    source_scene / payload_name,
                    target_scene / payload_name,
                    overwrite_links=bool(args.overwrite_links),
                )
            for payload_name in OPTIONAL_PAYLOADS:
                source_payload = source_scene / payload_name
                if source_payload.is_file():
                    _link_payload(
                        source_payload,
                        target_scene / payload_name,
                        overwrite_links=bool(args.overwrite_links),
                    )
            view_count, height, width = _load_scene_shape(target_scene)
            manifest_entries.append(
                {
                    "scene_data_path": str(target_scene.resolve()),
                    "dataset_name": dataset_name,
                    "scene_name": source_scene.name,
                    "view_count": view_count,
                    "height": height,
                    "width": width,
                }
            )

    manifest_entries.sort(key=lambda item: (item["dataset_name"], item["scene_name"]))
    manifest_path = output_root / "scene_shape_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": 1,
                "scene_root": str(output_root),
                "num_entries": len(manifest_entries),
                "entries": manifest_entries,
            },
            f,
            indent=2,
        )
        f.write("\n")

    with open(output_root / "sources.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "output_root": str(output_root),
                "required_payloads": list(REQUIRED_PAYLOADS),
                "optional_payloads": list(OPTIONAL_PAYLOADS),
                "dataset_sources": sources_record,
                "dataset_counts": dataset_counts,
                "num_entries": len(manifest_entries),
            },
            f,
            indent=2,
        )
        f.write("\n")

    print(f"Wrote {manifest_path} with {len(manifest_entries)} scenes")
    for dataset_name, count in dataset_counts.items():
        print(f"{dataset_name}: {count}")


if __name__ == "__main__":
    main()

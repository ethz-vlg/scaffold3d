"""Build the final-mix index from native Game samples and per-UID test split IDs."""
import argparse
import csv
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def read_policy(csv_path):
    """A present, blank test-list cell means no designated test splits for this UID."""
    policy = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        keys = {"UID", "Split Num", "Test Split Index", "Metric Scale"}
        fields = reader.fieldnames or []
        if not keys.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError("Missing or duplicate CSV header")
        for row in reader:
            if None in row or any(row[k] is None for k in keys):
                raise ValueError(f"Malformed metadata row {reader.line_num}")
            uid = row["UID"].strip()
            try:
                count = int(row["Split Num"])
                scale = float(row["Metric Scale"])
                cell = row["Test Split Index"].strip()
                test = [int(i) for i in cell.split(",")] if cell else []
            except ValueError as exc:
                raise ValueError(f"{uid}: invalid split metadata or metric scale") from exc
            if (not uid or uid in policy or count <= 0 or not math.isfinite(scale) or scale <= 0
                    or len(set(test)) != len(test) or any(i < 0 or i >= count for i in test)):
                raise ValueError(f"{uid!r}: ambiguous UID, invalid split metadata or metric scale")
            policy[uid] = count, set(test)
    return policy


def write_train_index(prepared, csv_path):
    """Keep selectable rows only. The global scene and image catalogs must not be renumbered."""
    policy = read_policy(csv_path)
    with np.load(prepared / "omniworld_game_all_splits.npz", allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    if not (a["is_metric_scale"].item() and a["z_far_m"].item() == 72 and a["source_subset"].item() == "OmniWorld-Game"):
        raise ValueError("Expected the metric OmniWorld-Game index prepared at 72 m")
    names = a["sample_scene_name"]
    image_ids, frames = a["sample_image_ids"], a["sample_frame_ids"]
    if (names.ndim != 1 or image_ids.ndim != 2 or image_ids.shape != frames.shape
            or any(a[k].shape != names.shape for k in ("sample_scene_id", "sample_split_idx", "sample_num_views"))
            or any(v.shape[:1] != names.shape for k, v in a.items() if k.startswith("sample_"))
            or any(a[k].dtype.kind not in "iu" for k in (
                "sample_image_ids", "sample_frame_ids", "sample_scene_id", "sample_split_idx", "sample_num_views"))):
        raise ValueError("Invalid native sample arrays")

    keep = np.zeros(len(names), dtype=bool)
    for i, name in enumerate(names):
        uid = str(name).split("/", 1)[0]
        if uid not in policy:
            raise ValueError(f"Unmapped prepared UID: {uid!r}")
        count, test = policy[uid]
        split, scene, n = a["sample_split_idx"][i], a["sample_scene_id"][i], a["sample_num_views"][i]
        if not (0 <= split < count and name == f"{uid}/split_{split:04d}"
                and 0 <= scene < len(a["scenes"]) and a["scenes"][scene] == name
                and 2 <= n <= min(32, image_ids.shape[1])):
            raise ValueError(f"Invalid scene/split/view count at row {i}: {name}")
        # A mislabeled row pointing into another split would bypass a name-only filter.
        for gid, frame in zip(image_ids[i, :n], frames[i, :n]):
            if not (0 <= gid < len(a["images"]) and frame >= 0
                    and a["images"][gid] == f"{name}/frame_{frame:06d}"):
                raise ValueError(f"Wrong global frame reference at {name}: {gid}")
        keep[i] = split not in test
    if not keep.any():
        raise ValueError("No eligible training split rows")
    out = {k: v[keep] if k.startswith("sample_") else v for k, v in a.items()}
    out["max_supported_num_views"] = out["sample_num_views"].max()
    # Publish only a complete NPZ, without replacing a previous draw's index.
    with NamedTemporaryFile(dir=prepared) as f:
        np.savez_compressed(f, **out)
        f.flush()
        os.link(f.name, prepared / "omniworld_game_train.npz")
    return int(keep.sum()), int((~keep).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="fresh root containing omniworld_game_all_splits.npz")
    parser.add_argument("metadata_csv", type=Path, help="metadata/omniworld_game_metadata.csv from the same raw revision")
    args = parser.parse_args()
    kept, excluded = write_train_index(args.prepared, args.metadata_csv)
    print(f"{kept} eligible split rows; {excluded} designated test rows excluded")

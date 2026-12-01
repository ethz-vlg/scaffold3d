"""Validate completed full-GT shards; never treat partial aggregates as final."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

SCENES = json.loads((Path(__file__).resolve().parents[2] / "configs/scaffold3d/table1.json").read_text())["splits"]


def collect(root):
    records = defaultdict(dict)
    sources = defaultdict(list)
    for path in sorted(root.glob("*/*/*/part*/*.json")):
        group, dataset, phase, shard, _ = path.relative_to(root).parts
        data = json.loads(path.read_text())
        assert data["dataset"] == dataset, path
        assert data["protocol"] == "dense", path
        assert data["eval_preprocess"] == "mast3r_512x384", path
        assert ("GTSfM" in data["model"]) == (phase == "gt"), path
        assert data["unit"] == ("mm" if dataset == "mvdvrk" else "cm"), path
        model = data["model"].replace("_GTSfM", "")
        key = group, dataset, phase, model
        metric = f"points/auc@10{data['unit']}(%)"
        for scene, values in data["per_scene"].items():
            if scene not in SCENES[dataset]:
                raise ValueError(f"{path}: scene {scene!r} is not in the published {dataset} split")
            assert scene not in records[key], (path, scene, "duplicate")
            assert not values.get("eval_error"), (path, scene)
            assert metric in values and math.isfinite(values[metric]), (path, scene)
            records[key][scene] = values[metric]
        sources[key].append(str(path))
    return records, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    records, _ = collect(args.root)
    if not records:
        parser.error(f"no result shards found under {args.root}")
    for key, scenes in sorted(records.items()):
        group, dataset, phase, model = key
        count = len(scenes)
        expected = len(SCENES[dataset])
        if count != expected:
            print(f"PARTIAL {group} {dataset} {phase}: {count}/{expected}")
            continue
        value = sum(scenes.values()) / count
        delta = ""
        baseline = records.get((group, dataset, "estimated", model))
        if phase == "gt" and baseline and len(baseline) == count:
            assert scenes.keys() == baseline.keys(), key
            delta = f" ({value - sum(baseline.values()) / count:+.2f})"
        print(f"OK {group} {dataset} {phase} {model}: {value:.4f}{delta} n={count}")


if __name__ == "__main__":
    main()

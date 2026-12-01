"""Evaluate the matched-filter GGPT rows using standard or full-resolution matching."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ggpt_evaluation.dataset_specs import DATASETS
from scripts.benchmark_scaffold3d import FILTER, ROOT, TABLE, input_tree, native_env
from scripts.release.dependencies.post_weights import FILENAME, verify
from scripts.slurm.H.H16.h16_protocol import h16_protocol_variant

METHODS = ("ggpt_dlt_h10dga_11", "ggpt_post_h10dga_11")
PROTOCOLS = {"standard": "sc_sp", "fullres": "fullres_romav2"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("scannetpp_4", "eth3d_4", "tandt_4"))
    p.add_argument("--protocol", required=True, choices=PROTOCOLS)
    p.add_argument("--data-root", type=Path, required=True, help="Extracted GGPT_eval directory")
    p.add_argument("--output", type=Path, required=True, help="New result directory for this invocation")
    p.add_argument("--cache-root", type=Path, required=True, help="Exact native scaffold cache directory")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "weights/scaffold3d.safetensors")
    p.add_argument("--scene-ordinals", type=int, nargs="+", help="One-based indices in paper order (default: all)")
    a = p.parse_args(argv)
    data, out, cache, checkpoint = (v.resolve() for v in (a.data_root, a.output, a.cache_root, a.checkpoint))
    scenes = sorted(TABLE["splits"][a.dataset])
    ordinals = a.scene_ordinals or list(range(1, len(scenes) + 1))
    if ordinals != sorted(set(ordinals)) or not 1 <= ordinals[0] <= ordinals[-1] <= len(scenes):
        p.error(f"Use distinct, ascending scene ordinals from 1 to {len(scenes)}")
    if out.exists() or out == cache or out.is_relative_to(data) or cache.is_relative_to(data):
        p.error("Use a new output directory and a separate cache outside the input data")
    split = data / DATASETS[a.dataset].rel_root
    if not split.is_dir() or input_tree(split) != TABLE["input_trees"][a.dataset]:
        p.error(f"Files at {split} do not match the published split")
    if not checkpoint.is_file():
        p.error(f"Missing published Scaffold3D checkpoint: {checkpoint}")
    try:
        env = native_env(ggpt_post=True)
        verify(ROOT / "third_party/GGPT/ckpts" / FILENAME)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    env.update(OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3")
    protocol = PROTOCOLS[a.protocol]
    cmd = [sys.executable, "-u", "-m", "scripts.slurm.H.H16.run_h16_dataset_compare",
           "--dataset", a.dataset, "--root_base", str(data), "--output_dir", str(out),
           "--runner_cache_root", str(cache), "--scaffold3d_checkpoint", str(checkpoint),
           "--scene_ordinals", ",".join(map(str, ordinals)), "--methods_csv", ",".join(METHODS),
           "--dlt_reproj", "6", "--match_cycle", "7", "--match_score", "7", "--eval_preprocess",
           "mast3r_512x384", "--shared_eval_mask_mode", "dense", "--log_to_rerun", "0",
           "--skip_existing", "--protocol_variant", protocol]
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    expected = {scenes[i - 1] for i in ordinals}
    for method in METHODS:
        row = h16_protocol_variant(protocol).row(method) + FILTER
        result = json.loads((out / f"{row}_{a.dataset}.json").read_text())
        per_scene = result["per_scene"]
        if (set(per_scene) != expected or result["average"].get("scene_failures", 0)
                or any(scene.get("eval_error") or scene.get("error") for scene in per_scene.values())):
            raise ValueError(f"Incomplete or failed scenes in {row}")


if __name__ == "__main__":
    main()

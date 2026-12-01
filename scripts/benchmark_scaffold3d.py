"""Run or check one complete camera-ready Table 1 row with the original evaluator."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in ("", None):
    sys.path.insert(0, str(ROOT))

TABLE = json.loads((ROOT / "configs/scaffold3d/table1.json").read_text())
OMEGA_512_SHA256 = "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934"
FILTER = "__dltreproj6__matchcycle7__matchscore7"
STOCK_CHECKPOINTS = {
    "dust3r": ("DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth", "9f194a32e34fc124ed10f64115b8e848b7da87c2d1ed131d34b4806721c19dbd"),
    "mast3r": ("MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth", "e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2"),
}


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def check_stock_checkpoint(method, root):
    if method in STOCK_CHECKPOINTS:
        name, digest = STOCK_CHECKPOINTS[method]
        path = root / "checkpoints" / name
        if not path.is_file() or file_digest(path).hex() != digest:
            raise ValueError(f"Expected the official {method} checkpoint at {path} (SHA-256 {digest}); see BENCHMARK.md")


def input_tree(split):
    """Hash sorted visible relative filenames, NUL-delimited, paired with their SHA-256 bytes."""
    files = sorted(p.relative_to(split).as_posix() for p in split.rglob("*") if p.is_file()
                   and not any(s.startswith(".") for s in p.relative_to(split).parts))
    h = hashlib.sha256()
    for rel in files:
        h.update(rel.encode() + b"\0" + file_digest(split / rel))
    return [len(files), h.hexdigest()]


def native_env(*, ggpt_post=False):
    # Keep dependency locations, but not old checkout paths or experiment switches.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GGPT_", "GGPTSFM_"))
           and k not in ("DEV", "SCAFFOLD3D_ALLOW_UNVALIDATED_RESOLUTION", "SCAFFOLD3D_MAST3RSFM_REPLAY")}
    paths = [ROOT, ROOT / "third_party/GGPT/RoMaV2/src", ROOT / "third_party/pi3"]
    if ggpt_post:
        # GGPT utils.points otherwise overrides the robust fit before chunking.
        env.pop("UMEYAMA_MAX_ERROR", None)
        ggpt = ROOT / "third_party/GGPT"
        pointcept = ggpt / "Pointcept"
        if not (pointcept / "pointcept/models/modules.py").is_file() or not (ggpt / "ggpt/model/base.py").is_file():
            raise ValueError("Install the --ggpt-post source profile in a fresh checkout; see scripts/release/dependencies/GGPT-POST.md")
        paths.append(pointcept)
    if env.get("SCAFFOLD3D_RUNTIME"):
        prefix = Path(env["SCAFFOLD3D_RUNTIME"]).expanduser().resolve()
        site, torch_home = prefix / "site-packages", prefix / "torch"
        if not (site / "lightglue/__init__.py").is_file() or not (torch_home / "hub").is_dir():
            raise ValueError("SCAFFOLD3D_RUNTIME must be the runtime.py installation containing LightGlue and Torch Hub")
        paths.append(site)
        env["TORCH_HOME"] = str(torch_home)
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    env.update(GGPT_MATCH_MODEL="romav2-base", GGPT_DGA_NITER="300", GGPT_DGA_DLT_ANCHOR_WEIGHT="3",
               GGPT_DISABLE_RERUN="1", STREAM_RERUN="0", RERUN_VIZ="0")
    return env


def native_command(row, dataset, data_root, output, checkpoint=None):
    common = ["--root_base", str(data_root)] if data_root is not None else []
    common += ["--output_dir", str(output), "--eval_preprocess", "mast3r_512x384"]
    if row == "ggpt_post":  # Historical unsuffixed GGPT (VGGT) row, shared cameras.
        return [sys.executable, "-m", "ggpt_evaluation.ggpt_eval",
                "--models", row, "--datasets", dataset, "--protocol", "dense",
                "--ggpt_ba_camera_type", "SIMPLE_PINHOLE", "--ggpt_ba_shared_camera",
                "--no-stream_rerun", *common]
    stem, settings = row.split("__SC_SP")
    if settings not in ("", FILTER):
        raise ValueError(f"Unsupported protocol suffix on {row}")
    cmd = [sys.executable, "-m", "scripts.slurm.H.H16.run_h16_dataset_compare",
           "--methods_csv", stem, "--dataset", dataset, "--protocol_variant", "sc_sp",
           "--shared_eval_mask_mode", "dense", "--sfm_points_n", "131072",
           "--dga_niter", "300", "--anchor_weight", "3", "--log_to_rerun", "0", *common]
    if settings:
        cmd.extend(["--dlt_reproj", "6", "--match_cycle", "7", "--match_score", "7"])
    if checkpoint:
        cmd.extend(["--scaffold3d_checkpoint", str(checkpoint)])
    return cmd


def metric_keys(unit):
    all_pixels = [f"points/auc@{n:02d}{unit}(%)" for n in (1, 5, 10)]
    return [*all_pixels, "overlap@1/" + all_pixels[-1]]


def table1_run_row(method, dataset):
    row = TABLE["rows"][method][dataset][0]
    # These historical filenames listed cutoffs that chunked GGPT never applied.
    if method == "ggpt-mast3r" and dataset in {"scannetpp_4", "eth3d_4", "tandt_4"}:
        if row != "ggpt_post_h10dga_11__SC_SP" + FILTER:
            raise ValueError(f"Unexpected archived GGPT row for {dataset}: {row}")
        return row.removesuffix(FILTER)
    return row


def check_result(result, method, dataset, *, source_sha256=None):
    archive_row, published = TABLE["rows"][method][dataset]
    row = table1_run_row(method, dataset)
    if row != archive_row and result["model"] == archive_row:
        archive = json.loads((ROOT / "configs/scaffold3d/table1-scene-scores.json").read_text())
        if source_sha256 not in archive[method][dataset]["source_sha256"]:
            raise ValueError("This row label is ambiguous: a current run with it applies additional scaffold filters; "
                             "use the Table 1 launcher or supply the unmodified archived JSON.")
        row = archive_row
    unit = "mm" if dataset == "mvdvrk" else "cm"
    header = (result["model"], result["dataset"], result["unit"], result["thresholds"],
              result["protocol"], result["eval_preprocess"])
    if header != (row, dataset, unit, [1, 5, 10], "dense", "mast3r_512x384"):
        raise ValueError(f"Unexpected result header: {header}")
    scenes, avg = result["per_scene"], result["average"]
    expected = TABLE["splits"][dataset]
    if set(scenes) != set(expected) or avg.get("scene_failures"):
        raise ValueError("Incomplete or substituted split, or failed scenes")
    metrics = metric_keys(unit)
    mono = metrics[-1]
    for scene, (points, contributes) in expected.items():
        s = scenes[scene]
        if s.get("eval_error") or s.get("error"):
            raise ValueError(f"Evaluation failed for {scene}")
        if s.get("eval_points_used") != points or (mono in s) != contributes:
            raise ValueError(f"Changed evaluation support or failed prediction for {scene}")
    scores = []
    for key in metrics:
        vals = [s[key] for scene, s in scenes.items() if key != mono or expected[scene][1]]
        if not all(math.isfinite(x) and 0 <= x <= 100 for x in vals):
            raise ValueError(f"Invalid per-scene score for {key}")
        value = avg[key]
        if not math.isclose(value, sum(vals) / len(vals), rel_tol=0, abs_tol=0.000051):
            raise ValueError(f"Incorrect mean for {key}")
        scores.append(value)
    return scores, published


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=TABLE["rows"], required=True)
    p.add_argument("--dataset", choices=TABLE["splits"], required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", type=Path, metavar="NEW_DIR", help="Run inference and scoring; keep logs and caches here")
    action.add_argument("--check", type=Path, metavar="JSON", help="Check an existing full-split result (CPU only)")
    compare = p.add_mutually_exclusive_group()
    compare.add_argument("--compare-to", type=Path, metavar="REFERENCE_JSON",
                         help="With --check, compare unrounded scores to another run, returning nonzero if any differ")
    compare.add_argument("--compare-to-paper-scenes", action="store_true",
                         help="With --check, compare unrounded scores to the archived Table 1 run where available")
    p.add_argument("--data-root", type=Path, help="Directory containing GGPT_eval ind_data/ and ood_data/")
    p.add_argument("--checkpoint", type=Path, help="Scaffold3D weights (.safetensors or a training .pth)")
    p.add_argument("--omega-checkpoint", type=Path, help="Original VGGT-Omega 512 checkpoint")
    p.add_argument("--require-paper-match", action="store_true", help="Return nonzero for a score mismatch at paper precision")
    p.add_argument("--mast3rsfm-graphs-from", type=Path, metavar="DIR",
                   help="Explicit paired replay: read DIR/<ordered RGB key>/graph.json instead of sampling a graph")
    args = p.parse_args(argv)
    if (args.compare_to or args.compare_to_paper_scenes) and not args.check:
        p.error("Per-scene comparisons are read-only and require --check")
    if args.mast3rsfm_graphs_from and (not args.run or args.method != "mast3r-sfm"):
        p.error("--mast3rsfm-graphs-from requires --run --method mast3r-sfm")
    row = table1_run_row(args.method, args.dataset)
    if args.run is not None:
        try:
            check_stock_checkpoint(args.method, ROOT)
        except ValueError as exc:
            p.error(str(exc))
        sys.path.insert(0, str(ROOT))
        from ggpt_evaluation.dataset_specs import DATASETS
        if not args.data_root:
            p.error("--run needs --data-root")
        data = args.data_root.resolve()
        split = data / DATASETS[args.dataset].rel_root
        out = args.run.resolve()
        if out.is_relative_to(data):
            p.error("Choose an output directory outside the input data root")
        if out.exists():
            p.error(f"Output already exists, please choose a new directory: {out}")
        if not split.is_dir() or input_tree(split) != TABLE["input_trees"][args.dataset]:
            p.error(f"Input files at {split} differ from the published split; check for missing, modified or extra files")
        ckpt = args.checkpoint.resolve() if args.checkpoint else None
        if "h10dga_11" in row:
            if not ckpt or not ckpt.is_file():
                p.error("This row requires --checkpoint pointing to your Scaffold3D weights")
        elif ckpt:
            p.error("This method does not use --checkpoint")
        is_post = row.startswith("ggpt_post")
        try:
            env = native_env(ggpt_post=is_post)
            if is_post:
                from scripts.release.dependencies.post_weights import FILENAME, verify
                verify(ROOT / "third_party/GGPT/ckpts" / FILENAME)
        except (ValueError, FileNotFoundError) as exc:
            p.error(str(exc))
        if args.mast3rsfm_graphs_from:
            graphs = args.mast3rsfm_graphs_from.resolve()
            if not any(graphs.glob("*/graph.json")):
                p.error("No recorded graphs in --mast3rsfm-graphs-from directory")
            env["SCAFFOLD3D_MAST3RSFM_REPLAY"] = str(graphs)
        if args.method == "vggt-omega":
            omega = args.omega_checkpoint
            if not omega or not omega.is_file() or file_digest(omega).hex() != OMEGA_512_SHA256:
                p.error("Use --omega-checkpoint with the historical vggt_omega_1b_512.pt, not the 416 replacement")
            env["VGGT_OMEGA_CKPT"] = str(omega.resolve())
            env.pop("VGGT_OMEGA_IMAGE_RESOLUTION", None)
        elif args.omega_checkpoint:
            p.error("--omega-checkpoint applies only to --method vggt-omega")
        out.mkdir(parents=True, exist_ok=False)
        subprocess.run(native_command(row, args.dataset, data, out, ckpt), check=True, cwd=ROOT, env=env)
        result_file = out / f"{row}_{args.dataset}.json"
    else:
        if args.data_root or args.checkpoint or args.omega_checkpoint:
            p.error("Input and checkpoint paths apply to --run only")
        result_file = args.check
    raw = result_file.read_bytes()
    result = json.loads(raw)
    scores, paper = check_result(result, args.method, args.dataset, source_sha256=hashlib.sha256(raw).hexdigest())
    if "scaffold3d_checkpoint" in result:
        print(f"Scaffold3D weights: {result['scaffold3d_checkpoint']}")
    print(f"{args.method} on {args.dataset}: reported GT pixel counts and monocular contributors match the reference for all {len(TABLE['splits'][args.dataset])} scenes")
    print("Metric       Run     Paper")
    for k, val, target in zip(TABLE["metrics"], scores, paper):
        print(f"{k:<8} {val:8.4f} {target:7.1f}")
    match = all(f"{v:.1f}" == f"{t:.1f}" for v, t in zip(scores, paper))
    print("Matches Table 1 at printed precision." if match else "Scores differ from Table 1 at printed precision.")
    different = False
    if args.compare_to or args.compare_to_paper_scenes:
        keys = metric_keys(result["unit"])
        if args.compare_to_paper_scenes:
            archive = json.loads((ROOT / "configs/scaffold3d/table1-scene-scores.json").read_text())
            record = archive.get(args.method, {}).get(args.dataset)
            if record is None:
                p.error(f"No archived per-scene reference was recovered for {args.method} on {args.dataset}")
            reference_scenes = {s: dict(zip(keys, values)) for s, values in record["scenes"].items()}
            print("Compared with the archived Table 1 run (native JSON SHA-256: " + ", ".join(record["source_sha256"]) + "):")
        else:
            raw = args.compare_to.read_bytes()
            reference = json.loads(raw)
            check_result(reference, args.method, args.dataset, source_sha256=hashlib.sha256(raw).hexdigest())
            reference_scenes = reference["per_scene"]
            print("Compared with reference JSON (unrounded per-scene scores):")
        for label, key in zip(TABLE["metrics"], keys):
            deltas = {scene: values[key] - reference_scenes[scene][key]
                      for scene, values in result["per_scene"].items() if key in values}
            changed = [scene for scene in sorted(deltas) if deltas[scene] != 0]
            if changed:
                worst = max(changed, key=lambda scene: abs(deltas[scene]))
                print(f"{label}: {len(changed)}/{len(deltas)} differ; largest delta {deltas[worst]:+.8g} points at {worst}")
                different = True
            else:
                print(f"{label}: all {len(deltas)} identical")
    return int(different or (args.require_paper_match and not match))


if __name__ == "__main__":
    raise SystemExit(main())

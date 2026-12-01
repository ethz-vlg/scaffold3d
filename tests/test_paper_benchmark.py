import copy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.benchmark_scaffold3d import ROOT, STOCK_CHECKPOINTS, TABLE, check_result, check_stock_checkpoint, input_tree, main, metric_keys, native_command, native_env, table1_run_row
from scripts.slurm.H.H16.h16_protocol import H16_DUST3R_OFFICIAL_CKPT, H16_MAST3R_OFFICIAL_CKPT
from scripts.slurm.H.H16.h16_protocol import SC_SP_PROTOCOL, resolve_h16_cli_method_output_name


class PaperBenchmarkTest(unittest.TestCase):
    def test_ggpt_post_requires_its_own_pointcept_source(self):
        locations = {"CAPA_REPO_ROOT": "/deps/capa", "CAPA_VGGT_PYTHON": "/venv/capa/bin/python",
                     "MVSANYWHERE_REPO_ROOT": "/deps/mvs", "HF_HOME": "/cache/hf", "TORCH_HOME": "/cache/torch"}
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.benchmark_scaffold3d.ROOT", Path(tmp)), patch.dict(
                os.environ, {**locations, "UMEYAMA_MAX_ERROR": "0.5", "GGPT_DISABLE_GT_INPUT_FILTERS": "1"}, clear=True):
            ggpt = Path(tmp) / "third_party/GGPT"
            with self.assertRaisesRegex(ValueError, "--ggpt-post"):
                native_env(ggpt_post=True)
            for src in ("Pointcept/pointcept/models/modules.py", "ggpt/model/base.py"):
                f = ggpt / src
                f.parent.mkdir(parents=True)
                f.touch()
            env = native_env(ggpt_post=True)
            self.assertIn(str(ggpt / "Pointcept"), env["PYTHONPATH"].split(os.pathsep))
            self.assertNotIn("UMEYAMA_MAX_ERROR", env)
            self.assertNotIn("GGPT_DISABLE_GT_INPUT_FILTERS", env)
            self.assertEqual({k: env[k] for k in locations}, locations)
            self.assertEqual(os.environ["UMEYAMA_MAX_ERROR"], "0.5")
            self.assertNotIn(str(ggpt / "Pointcept"), native_env()["PYTHONPATH"].split(os.pathsep))

    def test_omega_child_uses_verified_weights_and_historical_raster(self):
        module = "scripts.benchmark_scaffold3d"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                "VGGT_OMEGA_IMAGE_RESOLUTION": "416", "VGGT_OMEGA_CKPT": "/wrong.pt",
                "VGGT_OMEGA_REPO_ROOT": "/deps/omega"}, clear=True):
            root = Path(tmp)
            data = root / "data"
            (data / "ind_data/eth3d/4").mkdir(parents=True)
            weights = root / "omega.pt"
            weights.write_bytes(b"fixture")
            with patch.object(sys, "path", sys.path.copy()), \
                 patch(f"{module}.input_tree", return_value=TABLE["input_trees"]["eth3d_4"]), \
                 patch(f"{module}.OMEGA_512_SHA256", hashlib.sha256(b"fixture").hexdigest()), \
                 patch("subprocess.run", side_effect=InterruptedError) as child, self.assertRaises(InterruptedError):
                main(["--run", str(root / "out"), "--data-root", str(data),
                      "--dataset", "eth3d_4", "--method", "vggt-omega", "--omega-checkpoint", str(weights)])
            env = child.call_args.kwargs["env"]
            self.assertNotIn("VGGT_OMEGA_IMAGE_RESOLUTION", env)
            self.assertEqual(env["VGGT_OMEGA_CKPT"], str(weights.resolve()))
            self.assertEqual(env["VGGT_OMEGA_REPO_ROOT"], "/deps/omega")

    def test_run_passes_custom_scaffold_weights_to_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", sys.path.copy()):
            root = Path(tmp)
            (root / "data/ind_data/eth3d/4").mkdir(parents=True)
            weights = root / "my-finetune.pth"
            weights.touch()
            with patch("scripts.benchmark_scaffold3d.input_tree", return_value=TABLE["input_trees"]["eth3d_4"]), \
                 patch("subprocess.run", side_effect=InterruptedError) as child, self.assertRaises(InterruptedError):
                main(["--run", str(root / "out"), "--data-root", str(root / "data"),
                      "--dataset", "eth3d_4", "--method", "scaffold3d", "--checkpoint", str(weights)])
            cmd, = child.call_args.args
            self.assertEqual(cmd[cmd.index("--scaffold3d_checkpoint") + 1], str(weights.resolve()))

    def test_archived_scene_scores_reproduce_published_means(self):
        data = json.loads((ROOT / "configs/scaffold3d/table1-scene-scores.json").read_text())
        self.assertEqual(sum(map(len, data.values())), 123)
        for method, splits in data.items():
            for split, record in splits.items():
                with self.subTest(method=method, split=split):
                    rows = record["scenes"]
                    self.assertEqual(set(rows), set(TABLE["splits"][split]))
                    for scene, numbers in rows.items():
                        self.assertEqual(len(numbers), 3 + TABLE["splits"][split][scene][1])
                        self.assertTrue(all(0 <= x <= 100 for x in numbers))
                    for digest in record["source_sha256"]:
                        self.assertRegex(digest, r"^[0-9a-f]{64}$")
                    for i, published in enumerate(TABLE["rows"][method][split][1]):
                        vals = [vals[i] for vals in rows.values() if i < len(vals)]
                        self.assertAlmostEqual(sum(vals)/len(vals), published, delta=0.050051)

    def test_official_weights_match_native_paths_and_reject_other_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoints").mkdir()
            for method, native_path in (("dust3r", H16_DUST3R_OFFICIAL_CKPT), ("mast3r", H16_MAST3R_OFFICIAL_CKPT)):
                name, _ = STOCK_CHECKPOINTS[method]
                self.assertEqual(str(Path("checkpoints") / name), native_path)
                with patch.dict(STOCK_CHECKPOINTS, {method: (name, hashlib.sha256(b"stock").hexdigest())}):
                    with self.assertRaises(ValueError):
                        check_stock_checkpoint(method, root)
                    (root / native_path).write_bytes(b"different")
                    with self.assertRaises(ValueError):
                        check_stock_checkpoint(method, root)
                    (root / native_path).write_bytes(b"stock")
                    check_stock_checkpoint(method, root)
            check_stock_checkpoint("mast3r-unconditioned", root)

    def test_input_fingerprint_covers_names_and_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = root / "000001.jpg"
            frame.write_bytes(b"abc")
            before = input_tree(root)
            (root / ".DS_Store").write_bytes(b"ignored")
            self.assertEqual(input_tree(root), before)
            frame.write_bytes(b"abd")
            self.assertNotEqual(input_tree(root), before)
            frame.write_bytes(b"abc")
            frame.rename(root / "000002.jpg")
            self.assertNotEqual(input_tree(root), before)

    def test_all_rows_select_native_method_and_flags(self):
        self.assertEqual(len(TABLE["rows"]), 26)
        for method, rows in TABLE["rows"].items():
            self.assertEqual(set(rows), set(TABLE["splits"]))
            for dataset, (row, _) in rows.items():
                with self.subTest(method=method, dataset=dataset):
                    run_row = table1_run_row(method, dataset)
                    historical_exception = method == "ggpt-mast3r" and dataset in {"scannetpp_4", "eth3d_4", "tandt_4"}
                    self.assertEqual(run_row, "ggpt_post_h10dga_11__SC_SP" if historical_exception else row)
                    cmd = native_command(run_row, dataset, Path("/input"), Path("/output"), Path("/weights"))
                    if method == "ggpt-vggt":
                        self.assertEqual(cmd[cmd.index("--models") + 1], "ggpt_post")
                        self.assertIn("--ggpt_ba_shared_camera", cmd)
                        self.assertEqual(cmd[cmd.index("--ggpt_ba_camera_type") + 1], "SIMPLE_PINHOLE")
                        self.assertEqual(row, "ggpt_post")
                        continue
                    def get(k):
                        return int(cmd[cmd.index(k) + 1]) if k in cmd else None
                    effective = resolve_h16_cli_method_output_name(
                        cmd[cmd.index("--methods_csv") + 1], ba_camera_type=SC_SP_PROTOCOL.ba_camera_type,
                        ba_shared_camera=SC_SP_PROTOCOL.ba_shared_camera, protocol_suffix=SC_SP_PROTOCOL.suffix,
                        dlt_reproj=get("--dlt_reproj"), match_cycle=get("--match_cycle"), match_score=get("--match_score"),
                    )
                    self.assertEqual(effective, run_row)
                    self.assertEqual(cmd[cmd.index("--scaffold3d_checkpoint") + 1], "/weights")

    def test_ambiguous_ggpt_threshold_label_requires_original_artifact(self):
        method, split = "ggpt-mast3r", "eth3d_4"
        keys = metric_keys("cm")
        result = dict(model=table1_run_row(method, split), dataset=split, unit="cm", thresholds=[1,5,10],
                      protocol="dense", eval_preprocess="mast3r_512x384", average=dict.fromkeys(keys, 50.),
                      per_scene={s: dict(dict.fromkeys(keys if mono else keys[:-1], 50.), eval_points_used=n)
                                 for s,(n,mono) in TABLE["splits"][split].items()})
        self.assertEqual(check_result(result, method, split)[0], [50.]*4)
        result["model"] = TABLE["rows"][method][split][0]
        with self.assertRaisesRegex(ValueError, "additional scaffold filters"):
            check_result(result, method, split)

    def test_cpu_comparison_catches_scene_changes_that_cancel_in_the_mean(self):
        dataset, method = "mvdvrk", "scaffold3d"
        keys = metric_keys("mm")
        expected = TABLE["splits"][dataset]
        result = dict(model=TABLE["rows"][method][dataset][0], dataset=dataset, unit="mm", thresholds=[1,5,10],
                      protocol="dense", eval_preprocess="mast3r_512x384", average=dict.fromkeys(keys, 50.),
                      per_scene={s: dict(dict.fromkeys(keys if mono else keys[:-1], 50.), eval_points_used=n)
                                 for s,(n,mono) in expected.items()})
        with tempfile.TemporaryDirectory() as tmp:
            current, reference = (Path(tmp)/name for name in ("current.json", "reference.json"))
            reference.write_text(json.dumps(result))
            current.write_text(reference.read_text())
            args = ["--method", method, "--dataset", dataset, "--check", str(current), "--compare-to", str(reference)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            a,b = sorted(expected)[:2]
            result["per_scene"][a][keys[0]] -= 0.001
            result["per_scene"][b][keys[0]] += 0.001
            current.write_text(json.dumps(result))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(args), 1)
            self.assertIn(f"2/{len(expected)} differ", output.getvalue())
            del result["per_scene"][a]
            reference.write_text(json.dumps(result))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                main(args)

    def test_reject_changed_denominators_even_if_average_unchanged(self):
        d, method = "4ddress", "scaffold3d"
        expected = TABLE["splits"][d]
        scores = {f"points/auc@{t:02d}cm(%)": 50. for t in (1, 5, 10)}
        mono = "overlap@1/points/auc@10cm(%)"
        result = dict(model=TABLE["rows"][method][d][0], dataset=d, unit="cm", thresholds=[1,5,10],
                      protocol="dense", eval_preprocess="mast3r_512x384", average={**scores, mono: 50.},
                      per_scene={s: dict(scores, eval_points_used=p, **({mono:50.} if m else {}))
                                 for s, (p,m) in expected.items()})
        self.assertEqual(check_result(result,method,d)[0], [50.]*4)
        empty_m = next(s for s in expected if not expected[s][1])
        for kind in ("missing", "mono", "pixels", "failure", "per_scene_failure", "mean", "units"):
            with self.subTest(kind=kind):
                bad = copy.deepcopy(result)
                if kind == "missing": del bad["per_scene"][empty_m]
                elif kind == "mono": bad["per_scene"][empty_m][mono] = 50.
                elif kind == "pixels": bad["per_scene"][empty_m]["eval_points_used"] -= 1
                elif kind == "failure": bad["average"]["scene_failures"] = 1
                elif kind == "per_scene_failure": bad["per_scene"][empty_m]["eval_error"] = "native evaluation failed"
                elif kind == "mean": bad["average"][mono] = 50.5
                else: bad["unit"] = "mm"
                with self.assertRaises(ValueError):
                    check_result(bad,method,d)


if __name__ == "__main__":
    unittest.main()

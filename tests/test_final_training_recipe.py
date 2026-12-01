"""Exercise the launcher without loading a model, opening a dataset or using a GPU."""

import ast
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/train_scaffold3d_final.py"


def _validation_worker(rank, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist
    from dust3r.validation import validation_statistics

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        batches = {"loss": [1., 100., 101.]} if rank == 0 else {"extra": [8.], "loss": [2., 3., 4.]}
        stats = validation_statistics(batches)
        assert stats == {"loss_med": 3., "loss_avg": 211 / 6, "extra_avg": 8., "extra_med": 8.}, stats
    finally:
        dist.destroy_process_group()


class FinalRecipeTests(unittest.TestCase):
    def test_distributed_validation_aggregates_minibatches(self):
        try:
            import torch.distributed as dist
        except ImportError:
            self.skipTest("requires PyTorch")
        if not dist.is_gloo_available():
            self.skipTest("requires Gloo")
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_validation_worker, args=((Path(tmp) / "store").as_uri(),), nprocs=2)

    def test_new_mix_matches_each_published_count(self):
        helper = runpy.run_path(str(LAUNCHER.parent / "precompute/final_mix_expression.py"))
        rows = helper["SOURCES"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train data's roots"
            for _, directory, index, _ in rows:
                metadata = root / directory / index
                metadata.parent.mkdir(parents=True, exist_ok=True)
                metadata.touch()
            expr = helper["final_mix_expression"](root)
            nodes = {n.right.func.id: n for n in ast.walk(ast.parse(expr, mode="eval"))
                     if isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult)}
            self.assertEqual(len(nodes), 11)
            self.assertEqual(sum(n.left.value for n in nodes.values()), 179616)
            for name, directory, _, count in rows:
                self.assertEqual(nodes[name].left.value, count)
                kw = {k.arg: k.value for k in nodes[name].right.keywords}
                self.assertEqual(Path(kw["ROOT"].value), (root / directory).resolve())
                if name != "StaticThings3D":
                    self.assertEqual(kw["split"].value, "train")
            metadata.unlink()  # OmniWorld Game is last; an all-splits index is not a substitute.
            metadata.with_name("omniworld_game_samples.npz").touch()
            with self.assertRaisesRegex(ValueError, "per-UID training split"):
                helper["final_mix_expression"](root)

    def test_native_batch_shapes_and_all_source_indices_are_preserved(self):
        from collections import Counter
        import random
        helper = runpy.run_path(str(LAUNCHER.parent / "precompute/final_mix_expression.py"))
        # Plan a full epoch without reading images and count the labels the native loaders emit.
        counts = {"Co3d_v2": 11445, "arkitscenes": 21656, "ScanNet++": 18122, "BlendedMVS": 27324,
                  "Habitat": 16959, "MegaDepth": 27267, "StaticThings3D": 9089, "WildRGBD": 9091,
                  "Waymo": 17719, "VirtualKitti2": 464, "OmniWorldGame": 20480}
        labels = [name for name, count in counts.items() for _ in range(count)]
        ids = list(range(len(labels)))
        random.Random(720).shuffle(ids)
        pairs = [(None, views) for views in (3, 4, 5, 6)]
        native = [(idx, (i // 32) % 4) for i, idx in enumerate(ids)]
        draw = helper["final_mix_indices"](native, pairs, 720)
        self.assertEqual(sorted(idx for idx, _ in draw), list(range(len(ids))))
        self.assertEqual([f for _, f in native], [f for _, f in draw])
        self.assertTrue(all(pairs[f][1] <= 5 for idx, f in draw if labels[idx] == "Habitat"))
        actual = Counter(labels[idx] for idx, _ in draw)
        helper["check_final_counts"](actual)
        actual["Habitat"] -= 1
        with self.assertRaisesRegex(ValueError, "differs from Table B2"):
            helper["check_final_counts"](actual)

    def test_archived_training_flags_and_quoted_paths(self):
        from dust3r.validation import validation_datasets
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / """data's "ScanNet++" roots"""
            options = ["--precomputed", str(root), "--pretrained", str(root / "prior"),
                       "--output", str(root / "out"), "--print-only"]
            raw = subprocess.check_output([sys.executable, "-B", str(LAUNCHER), *options], text=True)
            argv = shlex.split(raw)
            self.assertEqual(argv[1:5], ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8"])
            self.assertEqual(Path(argv[5]).name, "train_mast3r.py")
            flags = argv[6:]
            self.assertIn("--strict_pretrained", flags)
            def actual(name):
                return flags[flags.index(name) + 1]

            self.assertEqual([actual(k) for k in ("--sfm_backend", "--batch_size", "--epochs", "--freeze",
                                                  "--sfm_train_gt_prob", "--sfm_points_n_max")],
                             ["ggptsfm-precomputed", "2", "6", "encoder", "0.4", "65536"])
            self.assertEqual(actual("--sfm_min_point_score"), "0.0")
            self.assertEqual(actual("--sfm_scale_mode"), "pred")
            for flag, n in (("--train_dataset", 1), ("--test_dataset", 4)):
                tree = ast.parse(actual(flag), mode="eval")
                roots = [k.value.value for c in ast.walk(tree) if isinstance(c, ast.Call)
                         for k in c.keywords if k.arg == "ROOT"]
                self.assertEqual(len(roots), n)
                self.assertTrue(all(Path(p).parent == root.resolve() for p in roots))
                if flag == "--test_dataset":
                    self.assertEqual([name for name, _ in validation_datasets(actual(flag))],
                                     [f"PrecomputedDataset::test_h10_{key}" for key in
                                      ("scannetpp_4", "eth3d_4", "tandt_4", "4ddress")])
            self.assertFalse(root.exists())

    def test_external_torchrun_preserves_native_recipe_and_never_spawns_workers(self):
        opts = ["--precomputed", "/data", "--pretrained", "/prior", "--output", "/output", "--print-only"]
        env = {k: v for k, v in os.environ.items() if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE")}
        def launch(*extra, **ranks):
            return subprocess.run([sys.executable, "-B", str(LAUNCHER), *opts, *extra],
                                  env={**env, **ranks}, text=True, capture_output=True)
        normal = shlex.split(launch().stdout)
        for rank in (0, 7):
            result = launch(RANK=str(rank), LOCAL_RANK=str(rank % 4), WORLD_SIZE="8")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(shlex.split(result.stdout), [normal[0], *normal[5:]])
            self.assertFalse(result.stderr)
        self.assertEqual(launch(RANK="0").returncode, 2)
        self.assertEqual(launch("--gpus", "4", RANK="0", LOCAL_RANK="0", WORLD_SIZE="8").returncode, 2)

    def test_missing_checkpoint_fails_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            output = path / "output"
            result = subprocess.run([sys.executable, "-B", str(LAUNCHER), "--precomputed", str(path),
                                     "--pretrained", str(path / "missing.pth"), "--output", str(output)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("missing initialization checkpoint", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

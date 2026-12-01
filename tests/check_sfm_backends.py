"""Run in the training environment: python -m unittest discover -s tests -p check_sfm_backends.py."""
import contextlib
import io
import json
import random
import unittest
from pathlib import Path

from dust3r.datasets.precomputed import _parse_scaffold_dirs
from dust3r.inference import SFM_BACKENDS, loss_of_one_batch
from dust3r.training import _parse_eval_sfm_backends, _sample_train_sfm_backend, get_args_parser
from ggpt_evaluation.ggpt_eval import _build_default_runner


class ScaffoldBackendTests(unittest.TestCase):
    def test_supported_sources_and_default_directory(self):
        self.assertEqual(SFM_BACKENDS, ("none", "gt", "ggptsfm-precomputed"))
        parser = get_args_parser()
        for name in SFM_BACKENDS:
            args = parser.parse_args(["--train_dataset", "unused", "--sfm_backend", name])
            self.assertEqual(args.sfm_backend, name)
            self.assertEqual(_parse_eval_sfm_backends("", name), [name])
        self.assertEqual(_parse_eval_sfm_backends("gt,ggptsfm-precomputed,gt", "none"),
                         ["gt", "ggptsfm-precomputed"])
        self.assertEqual(_parse_scaffold_dirs(Path("data"), None), [Path("data/shard_all/ggptsfm_dlt")])

    def test_unknown_sources_fail_even_without_conditioning(self):
        parser = get_args_parser()
        name = "unknown-backend"
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args(["--train_dataset", "unused", "--sfm_backend", name])
        for selection, default in [(name, "gt"), ("", name)]:
            with self.assertRaises(ValueError):
                _parse_eval_sfm_backends(selection, default)
        with self.assertRaisesRegex(ValueError, "Unknown sfm_backend"):
            loss_of_one_batch(None, None, None, "cpu", sfm_backend=name, sfm_points_n=0)
        with self.assertRaisesRegex(ValueError, "Unknown evaluation model"):
            _build_default_runner(name, device="cpu", cache_root=Path("."),
                                  ggpt_ba_camera_type="PINHOLE", ggpt_ba_shared_camera=False,
                                  pi3x_dlt_chain_iters=0)

    def test_final_stage_sampling_sequence(self):
        recipe = Path(__file__).resolve().parents[1] / "configs/scaffold3d/final-stage.json"
        args = get_args_parser().parse_args([v for group in json.loads(recipe.read_text()) for v in group])
        self.assertEqual((args.iter_loss_weights, args.sfm_points_pct, args.sfm_train_gt_prob), ("", 0, .4))
        seed, epoch = 42, 3
        expected = ["gt" if random.Random((seed << 33) ^ (epoch * 2654435761) ^ (step * 1000003)).random() < .4
                    else "ggptsfm-precomputed" for step in range(32)]
        self.assertEqual([_sample_train_sfm_backend(seed, epoch, step, "ggptsfm-precomputed", .4)
                          for step in range(32)], expected)


if __name__ == "__main__":
    unittest.main()

from argparse import Namespace
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from ggpt_evaluation.utils.scaffold_checkpoint import architecture, load_scaffold_model
from ggpt_evaluation.utils.cache_fingerprint import pair_model_cache_key
from scripts.benchmark_scaffold3d import ROOT


class CheckpointTest(unittest.TestCase):
    def test_shared_cache_detects_replaced_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "checkpoint-final.pth"
            weights.write_bytes(b"abc")
            normal = Namespace(_checkpoint_path=str(weights))
            override = Namespace(_checkpoint_scaffold_score_variant_ckpt=str(weights))
            old = pair_model_cache_key(normal)
            self.assertEqual(old, pair_model_cache_key(override))
            replacement = weights.with_suffix(".new")
            replacement.write_bytes(b"def")
            os.utime(replacement, ns=(weights.stat().st_atime_ns, weights.stat().st_mtime_ns + 1_000_000_000))
            replacement.replace(weights)
            self.assertNotEqual(old, pair_model_cache_key(normal))
            self.assertEqual(pair_model_cache_key(normal), pair_model_cache_key(override))

    def test_constructor_matches_native_recipe(self):
        rows = json.loads((ROOT / "configs/scaffold3d/final-stage.json").read_text())
        expr, = (r[1] for r in rows if r[0] == "--model")
        # Use the original training expression with a recorder in place of the model.
        expected = eval(expr, {"__builtins__": {}, "inf": float("inf"),
                               "AsymmetricMASt3RWithPointsInputV4": lambda **kw: kw})
        self.assertEqual(architecture(), expected)

    def test_custom_weights_load_strictly_in_both_formats(self):
        try:
            import torch
            from safetensors.torch import save_file
        except ModuleNotFoundError:
            self.skipTest("requires the model environment")
        module = ModuleType("mast3r.model")
        module.AsymmetricMASt3RWithPointsInputV4 = lambda **kw: torch.nn.Linear(2, 1)
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {"mast3r.model": module}):
            state = {"weight": torch.tensor([[3., 5.]]), "bias": torch.tensor([7.])}
            tensors, training = (Path(temp) / name for name in ("custom.safetensors", "checkpoint-final.pth"))
            save_file(state, str(tensors))
            torch.save({"args": Namespace(), "model": state}, training)
            for path in (tensors, training):
                model = load_scaffold_model(path, "cpu")
                self.assertEqual(model(torch.ones(1, 2)).item(), 15.)
            save_file({"weight": state["weight"]}, str(tensors))
            with self.assertRaisesRegex(RuntimeError, "bias"):
                load_scaffold_model(tensors, "cpu")

"""The paper adapter pins the backbone without editing the CAPA checkout."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from ggpt_evaluation.utils.benchmark_weights import VGGT_REVISION


@unittest.skipUnless(all(find_spec(name) for name in ("torch", "yaml", "huggingface_hub")),
                     "CAPA adapter checks need the RGB evaluator environment")
class CapaWeightsTest(unittest.TestCase):
    def test_only_checkpoint_location_changes(self):
        import yaml
        from ggpt_evaluation.utils.capa_official import pinned_capa_vggt_config
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "official.yaml"
            original = "ckpt_path: facebook/VGGT-1B\nlora_rank: 4\nalignment: {seed: 47}\n"
            config.write_text(original)
            snapshot = root / "snapshot"
            snapshot.mkdir()
            (snapshot / "config.json").write_text("{}")
            with patch("huggingface_hub.hf_hub_download",
                       side_effect=lambda repo, name, revision: str(snapshot / name)) as download:
                with self.assertRaises(FileNotFoundError):
                    pinned_capa_vggt_config(config, root)
                (snapshot / "model.safetensors").touch()
                patched = pinned_capa_vggt_config(config, root)
                download.assert_has_calls([call("facebook/VGGT-1B", name, revision=VGGT_REVISION)
                                           for name in ("config.json", "model.safetensors")])
            expected = yaml.safe_load(original)
            expected["ckpt_path"] = str(snapshot)
            self.assertEqual(yaml.safe_load(patched.read_text()), expected)
            self.assertEqual(config.read_text(), original)

    def test_explicit_custom_checkpoint_is_not_replaced(self):
        from ggpt_evaluation.utils.capa_official import pinned_capa_vggt_config
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "custom.yaml"
            config.write_text("ckpt_path: /my/local/checkpoint\n")
            with patch("huggingface_hub.hf_hub_download", side_effect=AssertionError):
                self.assertEqual(pinned_capa_vggt_config(config, Path(tmp)), config)

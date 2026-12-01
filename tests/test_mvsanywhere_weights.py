import hashlib
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "MVSAnywhere adapter requires PyTorch")
class MVSAnywhereWeightsTest(unittest.TestCase):
    def test_hero_checks_downloads_and_existing_cache(self):
        from ggpt_evaluation.utils import mvsanywhere_official as api
        weights = b"fixture"
        expected = hashlib.sha256(weights).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "_HERO_SHA256", expected):
            root = Path(tmp)
            def download(url, dest, *, hash_prefix):
                self.assertTrue(url.endswith("/mvsanywhere_hero.ckpt"))
                self.assertEqual(hash_prefix, expected)
                Path(dest).write_bytes(weights)

            with patch.object(api.torch.hub, "download_url_to_file", side_effect=download) as fetch:
                path = api._download_checkpoint(root, dot_model=False)
                self.assertEqual(api._download_checkpoint(root, dot_model=False), path)
                path.write_bytes(b"not the paper weights")
                with self.assertRaisesRegex(ValueError, "Hero checkpoint"):
                    api._download_checkpoint(root, dot_model=False)
                self.assertEqual(path.read_bytes(), b"not the paper weights")
                fetch.assert_called_once()

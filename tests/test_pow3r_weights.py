import hashlib
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "Pow3R adapter requires PyTorch")
class OfficialWeightsTest(unittest.TestCase):
    def test_cache_and_download_validate_same_bytes(self):
        from ggpt_evaluation.utils import pow3r_official as api
        good = b"test weights"
        def download(data):
            return lambda _url, dest: Path(dest).write_bytes(data)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "upstream.pth"
            with patch.object(api, "POW3R_CKPT_CACHE_PATH", dest), \
                 patch.object(api, "POW3R_CKPT_SHA256", hashlib.sha256(good).hexdigest()):
                with patch.object(api.urllib.request, "urlretrieve", download(b"wrong")):
                    with self.assertRaises(ValueError):
                        api.get_pow3r_checkpoint_path()
                self.assertEqual(list(dest.parent.iterdir()), [])
                with patch.object(api.urllib.request, "urlretrieve", download(good)):
                    self.assertEqual(api.get_pow3r_checkpoint_path(), dest)
                with patch.object(api.urllib.request, "urlretrieve", side_effect=AssertionError):
                    self.assertEqual(api.get_pow3r_checkpoint_path(), dest)
                    dest.write_bytes(b"new invalid checkpoint")
                    with self.assertRaises(ValueError):
                        api.get_pow3r_checkpoint_path()
                    self.assertEqual(dest.read_bytes(), b"new invalid checkpoint")

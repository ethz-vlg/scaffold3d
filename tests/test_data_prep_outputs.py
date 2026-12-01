import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class DataPrepOutputTests(unittest.TestCase):
    def test_new_draw_preserves_an_existing_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "index.jsonl"
            index.write_text("original")
            run = subprocess.run([sys.executable, "-m", "scripts.precompute.build_manifest",
                                  "--dataset", "unused", "--out_root", tmp],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("not empty", run.stderr)
            self.assertEqual(index.read_text(), "original")

    def test_overwrite_links_never_unlinks_a_regular_payload(self):
        from scripts.ggpt.prepare_dense_eval_main6 import _link_payload
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "source", Path(tmp) / "payload"
            src.touch()
            dst.write_text("original")
            with self.assertRaisesRegex(ValueError, "non-symlink"):
                _link_payload(src, dst, overwrite_links=True)
            self.assertFalse(dst.is_symlink())
            self.assertEqual(dst.read_text(), "original")

    def test_subset_overwrite_refuses_input_symlink_and_unrelated_output(self):
        from scripts.eval.build_two_view_subsets import build_two_view_subsets
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst = (root / "ind_data/eth3d" / n for n in ("4", "2"))
            src.mkdir(parents=True)
            def build():
                build_two_view_subsets(root_base=root, datasets=["eth3d_4"],
                                       min_symmetric_overlap=0, overlap_max_dim=320, overwrite=True)
            dst.symlink_to(src, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                build()
            self.assertTrue(src.is_dir())
            dst.unlink()
            dst.mkdir()
            (dst / "notes").write_text("original")
            with self.assertRaisesRegex(ValueError, "subset summary"):
                build()
            self.assertEqual((dst / "notes").read_text(), "original")

import contextlib
import io
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import reconstruct_scaffold3d as photos


class PhotoCommand(unittest.TestCase):
    def test_photo_graph_matches_paper(self):
        from itertools import combinations
        from dust3r.inference import _pointmap_pairs

        with patch.dict(os.environ, {"GGPT_SPARSE_PAIR_WINDOW": ""}):
            for n, count in ((16, 120), (17, 44), (32, 89), (50, 143)):
                all_pairs = list(combinations(range(n), 2))
                expected = [(a, b) for a, b in all_pairs
                            if n <= 16 or b == a + 1 or a == 0 or n // 2 in (a, b)]
                self.assertEqual(len(expected), count)
                self.assertEqual(_pointmap_pairs(n, None, photo_graph=True), expected)
                self.assertEqual(_pointmap_pairs(n, None), all_pairs)

    def test_explicit_runtime_does_not_inherit_an_old_checkout(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SCAFFOLD3D_RUNTIME":tmp, "PYTHONPATH":"/other/checkout"}):
            prefix = Path(tmp).resolve()
            with self.assertRaises(ValueError):
                photos.native_env()
            (prefix/"site-packages/lightglue").mkdir(parents=True)
            (prefix/"site-packages/lightglue/__init__.py").touch()
            (prefix/"torch/hub").mkdir(parents=True)
            env = photos.native_env()
            self.assertNotIn("/other/checkout", env["PYTHONPATH"].split(os.pathsep))
            self.assertIn(str(prefix/"site-packages"), env["PYTHONPATH"].split(os.pathsep))
            self.assertIn(str(photos.ROOT/"third_party/pi3"), env["PYTHONPATH"].split(os.pathsep))
            self.assertEqual(env["TORCH_HOME"], str(prefix/"torch"))

    def test_standard_row_without_dataset_or_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            a, b, ck = (path / s for s in ("a.jpg", "b.jpg", "my-finetune.pth"))
            for f in (a, b, ck):
                f.touch()
            with patch.dict(os.environ, {"GGPT_BUILD_GT_PAIR_CORRES":"1", "GGPT_TEST_BAD":"1"}), \
                    patch.object(photos.subprocess, "run") as run:
                photos.main(["--output", str(path/"out"), "--checkpoint", str(ck), str(a), str(b)])
                cmd, = run.call_args.args
                self.assertEqual(cmd[cmd.index("--scaffold3d_checkpoint")+1], str(ck.resolve()))
                self.assertEqual(cmd[cmd.index("--dataset")+1], "photos")
                self.assertEqual(cmd[cmd.index("--methods_csv")+1], "ours_h10dga_11__ggpt_dlt_h10dga_11")
                self.assertEqual(cmd[cmd.index("--photos")+1:], [str(a.resolve()), str(b.resolve())])
                for k in ("--root_base", "--gtpts_at_dlt", "--gt_sfm_geo_input"):
                    self.assertNotIn(k,cmd)
                self.assertNotIn("GGPT_TEST_BAD", run.call_args.kwargs["env"])
                self.assertNotIn("GGPT_BUILD_GT_PAIR_CORRES", run.call_args.kwargs["env"])
                (path/"out").mkdir()  # the native child normally reserves this directory
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    photos.main(["--output", str(path/"out"), "--checkpoint", str(ck), str(a), str(b)])
                self.assertEqual(run.call_count, 1)

    def test_color_pointcloud_agrees_with_valid_pointmaps(self):
        try:
            import numpy as np
            import torch
        except ModuleNotFoundError:
            self.skipTest("requires the model environment")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            xyz = torch.arange(12, dtype=torch.float32).reshape(2, 1, 2, 3)
            mask = torch.tensor([[[True, False]], [[False, True]]])
            rgb = torch.tensor([[[[1., 0., 0.], [0., 1., 0.]]], [[[0., 0., 1.], [0., 1., 1.]]]])
            result = {"points": xyz, "mask": mask, "dlt_points": xyz, "dlt_mask": mask,
                      "camera_intrinsics": torch.eye(3).repeat(2,1,1), "camera_extrinsics":torch.eye(4).repeat(2,1,1)}
            with patch.object(photos, "photo_batch", return_value={"images":rgb}):
                runner = Mock()
                runner.predict.return_value = result
                photos.predict_photos(runner, [Path("a.png"), Path("b.png")], path)
            with np.load(path / "reconstruction.npz", allow_pickle=False) as data:
                self.assertEqual(data["images"].tolist(), ["a.png","b.png"])
                np.testing.assert_equal(data["points"][data["mask"]], [[0,1,2],[9,10,11]])
            header, body = (path/"scene.ply").read_bytes().split(b"end_header\n", 1)
            self.assertIn(b"element vertex 2\n", header)
            self.assertEqual(list(struct.iter_unpack("<fffBBB", body)), [(0,1,2,255,0,0),(9,10,11,0,255,255)])

"""CPU-only integration check with generated PNGs/cameras; needs the training environment."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from mast3r.datasets import OmniWorldGame
from scripts.precompute.owg_train_index import read_policy, write_train_index


class TrainIndexTest(unittest.TestCase):
    header = "UID,Split Num,Test Split Index,Metric Scale\n"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        cls.out = root / "prepared"
        cls.csv = root / "metadata.csv"
        cls.csv.write_text(cls.header + "a,2,0,1\nb,2,1,1\n")
        # Two UIDs designate opposite test splits. Raw frame number != global image ID.
        for uid in ("a", "b"):
            scene = root / "extracted" / uid
            for sub in ("camera", "color", "depth"):
                (scene / sub).mkdir(parents=True)
            splits = [[10, 12], [21, 25]]
            (scene / "split_info.json").write_text(json.dumps({"split": splits}))
            for j, ids in enumerate(splits):
                cam = dict(focals=[85], cx=[47.5], cy=[31.5], quats=[[1, 0, 0, 0]] * 2,
                           trans=[[0, 0, 0], [0.001, 0, 0]])
                (scene / "camera" / f"split_{j}.json").write_text(json.dumps(cam))
                for frame in ids:
                    stem = f"{frame:06d}.png"
                    if not (cv2.imwrite(str(scene / "color" / stem), np.full((64, 96, 3), frame, np.uint8))
                            and cv2.imwrite(str(scene / "depth" / stem), np.full((64, 96), 40000, np.uint16))):
                        raise RuntimeError("Could not build fixture PNGs")
        subprocess.run([sys.executable, "-m", "dust3r.datasets_preprocess.preprocess_omniworld",
                        "--omniworld_dir", str(root / "extracted"), "--output_dir", str(cls.out),
                        "--metadata_csv", str(cls.csv), "--metadata_filename", "omniworld_game_all_splits.npz",
                        "--max_frames_per_split", "32", "--num_workers", "1"], check=True)

    def test_native_loader(self):
        self.assertEqual(write_train_index(self.out, self.csv), (2, 2))
        dataset = OmniWorldGame(ROOT=str(self.out), split="train", metadata_filename="omniworld_game_train.npz", resolution=(64, 48),
                                num_views=[2], n_corres=8, seed=72)
        expected = {"a/split_0001": {21, 25}, "b/split_0000": {10, 12}}
        self.assertEqual(len(dataset), 2)
        self.assertEqual(set(dataset.sample_scene_name), expected.keys())
        with np.load(self.out / "omniworld_game_all_splits.npz") as old:
            rows = np.isin(old["sample_scene_name"], list(expected))
            np.testing.assert_array_equal(dataset.all_images, old["images"])
            np.testing.assert_array_equal(dataset.all_scenes, old["scenes"])
            for key in ("sample_image_ids", "sample_scene_id", "sample_frame_ids"):
                np.testing.assert_array_equal(getattr(dataset, key), old[key][rows])
        for i, scene in enumerate(dataset.sample_scene_name):
            views, _ = dataset[i]
            self.assertEqual({v["label"] for v in views}, {scene})
            self.assertEqual({v["instance"] for v in views}, {f"frame_{n:06d}" for n in expected[scene]})
            for v in views:
                self.assertTrue(v["is_metric_scale"] and v["valid_mask"].any())
                self.assertTrue(np.isfinite(v["camera_pose"]).all())
        with self.assertRaises(FileExistsError):
            write_train_index(self.out, self.csv)

    def test_bad_policy_writes_nothing(self):
        for rows, reason in (("a,2,0,1\n", "Unmapped"), ("a,2,2,1\n", "invalid split"),
                             ("a,2,-1,1\n", "invalid split"), ('a,2,"0,",1\n', "invalid split"),
                             ('a,2,"0,0",1\n', "invalid split"), ("a,2,0,1\na,2,1,1\n", "ambiguous UID"),
                             ('a,2,"0,1",1\nb,2,"0,1",1\n', "No eligible")):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                all_index = "omniworld_game_all_splits.npz"
                (d / all_index).symlink_to(self.out / all_index)
                csv_path = d / "policy.csv"
                csv_path.write_text(self.header + rows)
                with self.assertRaisesRegex(ValueError, reason):
                    write_train_index(d, csv_path)
                self.assertFalse((d / "omniworld_game_train.npz").exists())

    def test_blank_cell_is_not_a_missing_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "policy.csv"
            p.write_text("UID,Split Num,Metric Scale,Test Split Index\na,3,1,\n")
            self.assertEqual(read_policy(p), {"a": (3, set())})
            p.write_text("UID,Split Num,Metric Scale,Test Split Index\na,3,1\n")
            with self.assertRaisesRegex(ValueError, "Malformed"):
                read_policy(p)

    def test_mislabeled_frame_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            filename = "omniworld_game_all_splits.npz"
            with np.load(self.out / filename) as f:
                a = dict(f)
            # Label still says train; its first pixel payload now resolves to a test split.
            target = list(a["sample_scene_name"]).index("a/split_0001")
            other = list(a["sample_scene_name"]).index("a/split_0000")
            a["sample_image_ids"][target, 0] = a["sample_image_ids"][other, 0]
            np.savez(d / filename, **a)
            with self.assertRaisesRegex(ValueError, "Wrong global frame"):
                write_train_index(d, self.csv)
            self.assertFalse((d / "omniworld_game_train.npz").exists())

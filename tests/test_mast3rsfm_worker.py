"""CPU-only graph and provenance contract tests. Run with python -m unittest from the release root."""
import json
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import Mock

from scripts.release.mast3rsfm import worker


class GraphTest(unittest.TestCase):
    def test_recorded_control_has_one_ordered_graph_per_eth3d_scene(self):
        root = Path(__file__).resolve().parents[1]
        reference = json.loads((root / "configs/scaffold3d/table1.json").read_text())
        inputs = set()
        archive = root / "configs/scaffold3d/mast3rsfm-eth3d-control-graphs.tar.gz"
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                self.assertTrue(member.isfile())
                info = json.load(tar.extractfile(member))
                key = worker.image_key(info["images"])
                self.assertEqual(member.name, f"{key}/graph.json")
                self.assertNotIn(key, inputs)
                inputs.add(key)
                self.assertEqual(info["raster"], [384, 512])
                self.assertEqual(info["pairing"], "retrieval-4-3")
                header = {k:v for k,v in info.items() if k != "pairs"}
                self.assertEqual(worker.ordered_pairs(info, header, 4), info["pairs"])
        self.assertEqual(len(inputs), len(reference["splits"]["eth3d_4"]))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.imgs = [{"idx": i} for i in range(3)]
        self.header = dict(schema=1, images=["a", "b", "c"], raster=[384, 512],
                           pairing="retrieval-3-2", symmetrize=True, retrieval_sha256="matrix")
        # Tied FPS distances can even repeat an anchor; do not sanitize its edges.
        first = [[2, 0], [0, 1], [2, 0], [2, 2]]
        self.edges = first + [e[::-1] for e in first]

    def test_default_samples_once_and_replay_preserves_duplicates(self):
        sim = object()
        expected = [(self.imgs[i], self.imgs[j]) for i, j in self.edges]
        upstream = Mock(return_value=expected)
        pairs, graph = worker.select_graph(self.imgs, sim, self.header, upstream, None)
        upstream.assert_called_once_with(self.imgs, scene_graph="retrieval-3-2", prefilter=None, symmetrize=True, sim_mat=sim)
        self.assertEqual(pairs, expected)
        self.assertEqual(graph["pairs"], self.edges)
        path = self.root / "graph.json"
        path.write_text(json.dumps(graph))
        no_sampling = Mock(side_effect=AssertionError("Replay must not generate another graph"))
        self.assertEqual(worker.select_graph(self.imgs, sim, self.header, no_sampling, path), (expected, graph))

    def test_rejects_changed_input_or_broken_graph(self):
        graph = dict(self.header, pairs=self.edges)
        for k, wrong in [("images", ["b", "a", "c"]), ("raster", [512, 384]), ("retrieval_sha256", "other"),
                         ("pairing", "complete"), ("pairs", [[0, 1], [1, 0]]), ("pairs", self.edges[:-1]),
                         ("pairs", [[0, 3], [3, 0]]), ("pairs", self.edges[:3] * 2)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                worker.ordered_pairs(dict(graph, **{k: wrong}), self.header, 3)

    def test_result_is_bound_to_source_weights_and_graph(self):
        graph, result = self.root / "graph.json", self.root / "result.npz"
        graph.write_text("{}")
        result.write_bytes(b"raw output")
        info = dict(model_revision=worker.PIN, weights=worker.WEIGHTS,
                    graph_sha256=worker.digest(graph), result_sha256=worker.digest(result))
        manifest = self.root / "provenance.json"
        manifest.write_text(json.dumps(info))
        self.assertEqual(worker.verify_outputs(self.root), info)
        for field in info:
            with self.subTest(field=field), self.assertRaises(ValueError):
                manifest.write_text(json.dumps(dict(info, **{field: "other"})))
                worker.verify_outputs(self.root)
        manifest.write_text(json.dumps(info))
        for path in (result, graph):
            previous = path.read_bytes()
            path.write_bytes(previous + b"!")
            with self.assertRaises(ValueError):
                worker.verify_outputs(self.root)
            path.write_bytes(previous)

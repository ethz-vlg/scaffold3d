from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class ScaffoldScaleTest(unittest.TestCase):
    def test_signed_ratios_and_pair_median(self):
        import torch
        from dust3r.utils.scaffold_scale import scaffold_depth_ratio_map, estimate_scaffold_scale
        pred = torch.zeros(1, 5, 3)
        pred[0, :, 2] = torch.tensor([4., -6., 5., 0., float("nan")])
        xyz = torch.zeros(5, 3)
        xyz[:, 2] = torch.tensor([2., -2., -1., 2., 1.])
        uv = torch.stack((torch.arange(5), torch.zeros(5)), 1)
        mask = torch.ones(5, dtype=torch.bool)
        ratios, valid = scaffold_depth_ratio_map(pred, uv, xyz, mask)
        self.assertEqual(valid.tolist(), [True, True, False, False, False])
        self.assertEqual(ratios[valid].tolist(), [2., 3.])
        self.assertTrue(torch.isnan(ratios[~valid]).all())
        self.assertEqual(estimate_scaffold_scale(pred,uv,xyz,mask, pred*2,uv,xyz,mask), 3.)
        empty = torch.zeros_like(mask)
        self.assertIsNone(estimate_scaffold_scale(pred,uv,xyz,empty, pred,uv,xyz,empty))

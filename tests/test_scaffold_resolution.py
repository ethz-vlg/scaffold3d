import os
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

from ggpt_evaluation.utils.scaffold_resolution import check_scaffold_resolution, TRAINING_HW


class ResolutionContractTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(_is_scaffold3d_release=True)

    def test_paper_canvas_is_silent(self):
        with warnings.catch_warnings(record=True) as seen:
            check_scaffold_resolution(self.model, 384, 512)
        self.assertFalse(seen)

    def test_other_training_sizes_warn(self):
        for hw in TRAINING_HW - {(384, 512)}:
            with self.assertWarns(UserWarning):
                check_scaffold_resolution(self.model, *hw)

    def test_untrained_size_raises_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            for hw in [(512, 512), (512, 384), (480, 640)]:
                with self.assertRaises(ValueError):
                    check_scaffold_resolution(self.model, *hw)

    def test_explicit_override_still_warns(self):
        with patch.dict(os.environ, {'SCAFFOLD3D_ALLOW_UNVALIDATED_RESOLUTION': '1'}):
            with self.assertWarns(UserWarning):
                check_scaffold_resolution(self.model, 512, 512)

    def test_other_checkpoints_unaffected(self):
        check_scaffold_resolution(SimpleNamespace(), 512, 512)

if __name__ == '__main__':
    unittest.main()

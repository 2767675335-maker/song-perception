"""Protect small and occluded markings when extending background supervision."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from expand_arrow_surroundings_review import model_mask, reviewed_background


class SurroundingsReviewTests(unittest.TestCase):
    def test_arrow_margin_and_uncertain_region_have_no_background(self):
        known = reviewed_background((540, 960), [[450, 330, 500, 370]], [[300, 250, 600, 300]])
        self.assertFalse(known[318:382, 438:512].any())
        self.assertFalse(known[250:300, 300:600].any())
        self.assertTrue(known[:240].all())
        self.assertTrue(known[400:].all())

    def test_partly_uncertain_source_footprint_is_ignored_after_scaling(self):
        known = np.ones((540, 960), dtype=bool)
        known[0, 0] = False
        exported = model_mask(known)
        self.assertFalse(exported[:140].any())
        self.assertFalse(exported[500:].any())
        self.assertFalse(exported[140:142, :2].any())
        self.assertTrue(exported[140:142, 2:].all())


if __name__ == '__main__':
    unittest.main()

"""Check that foreground supervision cannot relabel protected arrows as negatives."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from expand_arrow_foreground_background import review_mask


class ForegroundBackgroundTests(unittest.TestCase):
    def test_only_explicitly_reviewed_foreground_becomes_background(self):
        known = review_mask((540, 960), [])
        self.assertFalse(known[:350].any())
        self.assertTrue(known[350:].all())

    def test_positive_and_ambiguous_regions_keep_twelve_pixel_margin(self):
        known = review_mask((540, 960), [[450, 370, 520, 420]], [[0, 310, 405, 432]])
        self.assertFalse(known[358:432, 438:532].any())
        self.assertFalse(known[298:444, :417].any())
        self.assertTrue(known[444:, :417].all())
        self.assertTrue(known[350:358, 438:532].all())

    def test_wrong_resolution_or_outside_box_rejected(self):
        with self.assertRaises(ValueError):
            review_mask((360, 640), [])
        with self.assertRaises(ValueError):
            review_mask((540, 960), [[-1, 350, 20, 420]])

    def test_export_adds_only_reviewed_training_negatives(self):
        source = ROOT/'data/processed/company_arrow_yolo_sparse_crossclip_640_v3'
        exported = ROOT/'data/processed/company_arrow_yolo_foreground_640_v4'
        review_path = ROOT/'outputs/road_training/arrow_foreground_review_v1/review.json'
        if not review_path.exists():
            self.skipTest('Local company development copies are not distributed')
        review = json.loads(review_path.read_text())
        records = {r['frame']: r for r in review['records']}
        manifest = json.loads((exported/'manifest.json').read_text())
        total_added, changed = 0, 0
        for row in manifest['images']:
            self.assertNotEqual(row['source_clip'], '2026-08-26-16-33-35')
            for key in ('image', 'labels'):
                self.assertEqual((source/row[key]).read_bytes(), (exported/row[key]).read_bytes())
            mask_path = exported/row['known_background_mask']
            self.assertEqual(hashlib.sha256(mask_path.read_bytes()).hexdigest(), row['known_background_sha256'])
            before = cv2.imread(str(source/row['known_background_mask']), cv2.IMREAD_UNCHANGED)
            after = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            self.assertTrue(np.isin(after, [0, 255]).all())
            self.assertTrue((after[before == 0] == 0).all())
            self.assertTrue((after[:140] == 255).all())
            self.assertTrue((after[500:] == 255).all())
            added = (before == 255) & (after == 0)
            if row['source_frame'] in records:
                r = records[row['source_frame']]
                known = review_mask((540, 960), r['protected_arrow_boxes'], r['extra_ambiguous_regions'])
                reduced = known.reshape(180, 3, 320, 3).all(axis=(1, 3))
                allowed = np.zeros((640, 640), bool)
                allowed[140:500] = np.repeat(np.repeat(reduced, 2, axis=0), 2, axis=1)
                self.assertFalse((added & ~allowed).any())
                self.assertEqual(int(added.sum()), r['new_negative_pixels_at_model_resolution'])
                changed += int(added.any())
            else:
                self.assertFalse(added.any())
            total_added += int(added.sum())
        self.assertEqual(changed, 8)
        self.assertEqual(total_added, review['total_new_negative_pixels_at_640'])


if __name__ == '__main__':
    unittest.main()

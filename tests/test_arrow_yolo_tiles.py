import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_arrow_yolo_pilot import label_for_tile
from evaluate_arrow_yolo_pilot import match_boxes, wholly_inside, sparse_full_image_input, restore_full_image_box, restore_full_image_detections


class ArrowTileTests(unittest.TestCase):
    def test_half_open_box_and_normalization(self):
        mask = np.zeros((80, 120), np.uint16)
        mask[30:50, 50:90] = 2
        box, normalized = label_for_tile(mask, 2, [40, 20, 100, 60])
        self.assertEqual(box, [50, 30, 90, 50])
        np.testing.assert_allclose(normalized, [.5, .5, 2/3, .5])

    def test_clipped_or_unlabelled_instance_rejected(self):
        mask = np.zeros((60, 100), np.uint16)
        mask[10:30, 20:60] = 1
        with self.assertRaisesRegex(ValueError, 'cuts'):
            label_for_tile(mask, 1, [30, 0, 100, 60])
        with self.assertRaisesRegex(ValueError, 'Missing'):
            label_for_tile(mask, 2, [0, 0, 100, 60])

    def test_second_instance_must_not_be_silently_dropped(self):
        mask = np.zeros((60, 100), np.uint16)
        mask[10:30, 20:40] = 1
        mask[40:50, 80:90] = 2
        with self.assertRaisesRegex(ValueError, 'another'):
            label_for_tile(mask, 1, [0, 0, 100, 60])

    def test_one_prediction_cannot_match_two_annotations(self):
        targets = [[10, 10, 40, 40], [11, 11, 41, 41]]
        self.assertEqual(len(match_boxes([[10, 10, 40, 40]], targets)), 1)

    def test_known_negative_requires_entire_prediction_inside_review(self):
        review = [0, 0, 100, 100]
        self.assertTrue(wholly_inside([10, 10, 80, 80], review))
        self.assertFalse(wholly_inside([90, 90, 110, 110], review))
        self.assertEqual(match_boxes([], [[1, 1, 10, 10]]), [])

    def test_full_frame_resize_and_box_restore_share_training_geometry(self):
        image = np.arange(540*960*3, dtype=np.uint8).reshape(540, 960, 3)
        result, ratios, padding = sparse_full_image_input(image, 320)
        self.assertEqual(result.shape, (320, 320, 3))
        self.assertEqual(padding, (0, 70))
        self.assertTrue(np.all(result[:70] == 114))
        import cv2
        np.testing.assert_array_equal(result[70:250], cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA))
        restored = restore_full_image_box([10, 90, 30, 110], ratios, padding, (540, 960))
        np.testing.assert_allclose(restored, [30, 60, 90, 120])

    def test_padding_only_boxes_excluded_but_partial_image_boxes_retained(self):
        boxes = [[10, 0, 20, 50], [10, 70, 20, 80], [10, 60, 20, 75], [10, 250, 20, 300]]
        detections, discarded = restore_full_image_detections(boxes, [.9, .8, .7, .6], (1/3, 1/3), (0, 70), (540, 960))
        self.assertEqual(discarded, 2)
        self.assertEqual([d['score'] for d in detections], [.8, .7])
        np.testing.assert_allclose(detections[0]['box'], [30, 0, 60, 30])
        np.testing.assert_allclose(detections[1]['box'], [30, 0, 60, 15])

    def test_portrait_padding_and_mismatched_prediction_lengths(self):
        detections, discarded = restore_full_image_detections([[0, 10, 50, 20]], [.9], (1/3, 1/3), (70, 0), (960, 540))
        self.assertEqual((detections, discarded), ([], 1))
        with self.assertRaises(ValueError):
            restore_full_image_detections([[0, 0, 10, 10]], [], (1, 1), (0, 0), (32, 32))


if __name__ == '__main__':
    unittest.main()

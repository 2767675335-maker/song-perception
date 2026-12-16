import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

import merge_2d_camera_wbf as m2d


class TestMerge2DCameraWBF(unittest.TestCase):
    def _packet(self, split, frames, sha='abc', imgsz=1024):
        return {
            'split': split,
            'weights_sha256': sha,
            'imgsz': imgsz,
            'confidence_floor': 0.1,
            'nms_iou': 0.7,
            'frames': frames,
        }

    def test_identical_boxes_keep_weighted_average_and_consensus_score(self):
        p1 = self._packet('val', {'000001': [{'category': 1, 'score': 0.8, 'bbox': [10.0, 20.0, 30.0, 40.0]}]})
        p2 = self._packet('val', {'000001': [{'category': 1, 'score': 0.6, 'bbox': [12.0, 22.0, 32.0, 42.0]}]})
        out = m2d.merge_camera_packets([p1, p2], [0.4, 0.6], iou_thr=0.55, skip_box_thr=0.10)
        dets = out['frames']['000001']
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]['category'], 1)
        self.assertAlmostEqual(dets[0]['score'], 0.4 * 0.8 + 0.6 * 0.6, places=6)
        w1 = 0.4 * 0.8
        w2 = 0.6 * 0.6
        expected_x1 = (10.0 * w1 + 12.0 * w2) / (w1 + w2)
        self.assertAlmostEqual(dets[0]['bbox'][0], expected_x1, places=6)
        self.assertEqual(out['imgsz'], 'ensemble')

    def test_non_overlapping_boxes_scaled_by_model_weight(self):
        p1 = self._packet('val', {'000001': [{'category': 0, 'score': 0.8, 'bbox': [0.0, 0.0, 10.0, 10.0]}]})
        p2 = self._packet('val', {'000001': [{'category': 0, 'score': 0.8, 'bbox': [100.0, 100.0, 120.0, 120.0]}]})
        out = m2d.merge_camera_packets([p1, p2], [0.4, 0.6], iou_thr=0.55, skip_box_thr=0.10)
        dets = out['frames']['000001']
        self.assertEqual(len(dets), 2)
        self.assertAlmostEqual(dets[0]['score'], 0.6 * 0.8, places=6)
        self.assertAlmostEqual(dets[1]['score'], 0.4 * 0.8, places=6)

    def test_different_categories_never_merge(self):
        p1 = self._packet('val', {'000001': [{'category': 1, 'score': 0.8, 'bbox': [10.0, 20.0, 30.0, 40.0]}]})
        p2 = self._packet('val', {'000001': [{'category': 2, 'score': 0.7, 'bbox': [10.0, 20.0, 30.0, 40.0]}]})
        out = m2d.merge_camera_packets([p1, p2], [0.4, 0.6], iou_thr=0.55, skip_box_thr=0.10)
        dets = out['frames']['000001']
        self.assertEqual(len(dets), 2)
        self.assertEqual({d['category'] for d in dets}, {1, 2})

    def test_frame_key_mismatch_raises(self):
        p1 = self._packet('val', {'000001': []})
        p2 = self._packet('val', {'000002': []})
        with self.assertRaises(ValueError):
            m2d.merge_camera_packets([p1, p2], [0.4, 0.6])

    def test_per_class_weights_routing(self):
        p1 = self._packet('val', {'000001': [
            {'category': 0, 'score': 0.9, 'bbox': [0.0, 0.0, 10.0, 10.0]},
            {'category': 2, 'score': 0.8, 'bbox': [20.0, 20.0, 30.0, 30.0]},
        ]})
        p2 = self._packet('val', {'000001': [
            {'category': 0, 'score': 0.7, 'bbox': [50.0, 50.0, 60.0, 60.0]},
            {'category': 2, 'score': 0.6, 'bbox': [70.0, 70.0, 80.0, 80.0]},
        ]})
        cw = {0: [0.0, 1.0], 1: [0.0, 1.0], 2: [1.0, 0.0]}
        out = m2d.merge_camera_packets([p1, p2], [0.5, 0.5], iou_thr=0.55, skip_box_thr=0.10, class_weights=cw)
        dets = out['frames']['000001']
        self.assertEqual(len(dets), 2)
        by_cat = {d['category']: d for d in dets}
        self.assertAlmostEqual(by_cat[0]['score'], 0.7, places=6)
        self.assertEqual(by_cat[0]['bbox'], [50.0, 50.0, 60.0, 60.0])
        self.assertAlmostEqual(by_cat[2]['score'], 0.8, places=6)
        self.assertEqual(by_cat[2]['bbox'], [20.0, 20.0, 30.0, 30.0])


if __name__ == '__main__':
    unittest.main()

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / 'tools'
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from evaluate_voxel_rcnn_val_fusion import (
    apply_flip_x_to_dataset,
    apply_tta_to_dataset,
    extract_voxel_rcnn_preds,
    parse_args,
)


class VoxelRcnnValFusionTests(unittest.TestCase):
    def test_extract_preds_two_stage_roi_labels(self):
        batch = {
            'batch_box_preds': torch.tensor([[[1.0, 2.0, 0.0, 4.0, 1.6, 1.5, 0.1],
                                              [5.0, -1.0, 0.2, 0.8, 0.6, 1.7, 0.5]]]),
            'batch_cls_preds': torch.tensor([[[2.0], [-1.0]]]),
            'cls_preds_normalized': False,
            'has_class_labels': True,
            'roi_labels': torch.tensor([[1, 2]]),
        }
        boxes, scores, labels = extract_voxel_rcnn_preds(batch)
        self.assertEqual(boxes.shape, (2, 7))
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertAlmostEqual(float(scores[0]), float(torch.sigmoid(torch.tensor(2.0))), places=5)
        self.assertAlmostEqual(float(scores[1]), float(torch.sigmoid(torch.tensor(-1.0))), places=5)

    def test_extract_preds_flip_x_unflips_y_and_yaw(self):
        batch = {
            'batch_box_preds': torch.tensor([[[10.0, -2.5, 0.0, 4.0, 1.6, 1.5, -0.35]]]),
            'batch_cls_preds': torch.tensor([[[3.0]]]),
            'cls_preds_normalized': False,
            'has_class_labels': True,
            'roi_labels': torch.tensor([[1]]),
        }
        boxes, _, _ = extract_voxel_rcnn_preds(batch, flip_x=True)
        self.assertAlmostEqual(float(boxes[0, 1]), 2.5, places=5)
        self.assertAlmostEqual(float(boxes[0, 6]), 0.35, places=5)

    def test_apply_flip_x_to_dataset_preserves_original_and_flips_y(self):
        class _DummyDs:
            def prepare_data(self, data_dict):
                return data_dict

        ds = _DummyDs()
        apply_flip_x_to_dataset(ds)
        pts = np.array([[10.0, 3.0, -1.0, 0.5, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        out = ds.prepare_data({'points': pts})
        self.assertAlmostEqual(float(out['points'][0, 1]), -3.0, places=5)
        self.assertAlmostEqual(float(pts[0, 1]), 3.0, places=5)

    def test_extract_preds_already_normalized_and_fallback_labels(self):
        batch = {
            'batch_box_preds': torch.zeros((1, 2, 7), dtype=torch.float16),
            'batch_cls_preds': torch.tensor([[[0.1, 0.8, 0.2], [0.9, 0.2, 0.1]]], dtype=torch.float16),
            'cls_preds_normalized': True,
            'has_class_labels': False,
        }
        boxes, scores, labels = extract_voxel_rcnn_preds(batch)
        self.assertEqual(boxes.dtype, torch.float32)
        self.assertEqual(labels.tolist(), [1, 0])
        self.assertAlmostEqual(float(scores[0]), 0.8, places=3)
        self.assertAlmostEqual(float(scores[1]), 0.9, places=3)

    def test_scale_tta_roundtrip(self):
        class _DummyDs:
            def prepare_data(self, data_dict):
                return data_dict

        ds = _DummyDs()
        apply_tta_to_dataset(ds, flip_x=True, scale=0.95)
        pts = np.array([[10.0, 2.0, -1.0, 0.5, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        out = ds.prepare_data({'points': pts})
        self.assertAlmostEqual(float(out['points'][0, 0]), 9.5, places=5)
        self.assertAlmostEqual(float(out['points'][0, 1]), -1.9, places=5)
        self.assertAlmostEqual(float(out['points'][0, 2]), -0.95, places=5)
        self.assertAlmostEqual(float(out['points'][0, 3]), 0.5, places=5)

        batch = {
            'batch_box_preds': torch.tensor([[[9.5, -1.9, -0.95, 3.8, 1.52, 1.425, -0.4]]]),
            'batch_cls_preds': torch.tensor([[[3.0]]]),
            'cls_preds_normalized': False,
            'has_class_labels': True,
            'roi_labels': torch.tensor([[1]]),
        }
        boxes, _, _ = extract_voxel_rcnn_preds(batch, flip_x=True, scale=0.95)
        self.assertAlmostEqual(float(boxes[0, 0]), 10.0, places=5)
        self.assertAlmostEqual(float(boxes[0, 1]), 2.0, places=5)
        self.assertAlmostEqual(float(boxes[0, 2]), -1.0, places=5)
        self.assertAlmostEqual(float(boxes[0, 3]), 4.0, places=5)
        self.assertAlmostEqual(float(boxes[0, 6]), 0.4, places=5)

    def test_cli_defaults_val_only_no_holdout(self):
        args = parse_args([])
        self.assertEqual(args.stage, 'all')
        self.assertNotIn('holdout', str(args.val_cam).lower())
        self.assertNotIn('holdout', str(args.train_cam).lower())
        self.assertIn('checkpoint_epoch_80.pth', str(args.ckpt))
        self.assertIn('painted_voxel_rcnn_3class_u1.yaml', str(args.config))


if __name__ == '__main__':
    unittest.main()

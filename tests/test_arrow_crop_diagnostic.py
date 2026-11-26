import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from diagnose_arrow_crops import crop_box,ArrowCropNet


class CropDiagnosticTests(unittest.TestCase):
    def test_border_box_is_clamped_and_contains_mask(self):
        mask=torch.zeros(12,20,dtype=torch.bool);mask[0:4,15:20]=True
        x1,y1,x2,y2=crop_box(mask)
        self.assertEqual([x1,y1,x2,y2],[12,0,20,7])
        self.assertEqual(int(mask[y1:y2,x1:x2].sum()),int(mask.sum()))

    def test_empty_mask_rejected(self):
        with self.assertRaises(ValueError):crop_box(torch.zeros(5,5,dtype=torch.bool))

    def test_rgb_only_forward_has_four_finite_logits(self):
        torch.set_num_threads(2)
        logits=ArrowCropNet()(torch.rand(2,3,64,64))
        self.assertEqual(tuple(logits.shape),(2,4))
        self.assertTrue(torch.isfinite(logits).all())


if __name__=='__main__':unittest.main()

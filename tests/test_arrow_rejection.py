import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from train_arrow_rejection import background_boxes,varied_positive_boxes


class RejectionSamplingTests(unittest.TestCase):
    def test_all_negative_crop_pixels_must_be_known_background(self):
        labels=torch.full((48,48),255)
        labels[:24,:24]=0;labels[2,2]=1
        boxes=background_boxes(labels)
        self.assertTrue(boxes)
        for x1,y1,x2,y2 in boxes:
            self.assertTrue(torch.all(labels[y1:y2,x1:x2]==0))
        self.assertEqual(background_boxes(torch.full((30,30),255)),[])

    def test_varied_boxes_always_include_complete_instance(self):
        mask=torch.zeros((50,90),dtype=torch.bool);mask[12:29,27:65]=True
        boxes=varied_positive_boxes(mask)
        self.assertEqual(len(boxes),7)
        for x1,y1,x2,y2 in boxes:
            self.assertEqual(int(mask[y1:y2,x1:x2].sum()),int(mask.sum()))
            self.assertTrue(0<=x1<x2<=90 and 0<=y1<y2<=50)

    def test_border_variants_are_unique_and_clamped(self):
        mask=torch.ones((20,30),dtype=torch.bool)
        self.assertEqual(varied_positive_boxes(mask),[[0,0,30,20]])


if __name__=='__main__':unittest.main()

"""Avoid learning unknown pixels as road background."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.datasets.road_pilot import masked_binary_loss


class RoadSupervisionTests(unittest.TestCase):
    def test_ignored_pixels_do_not_change_loss_or_gradient(self):
        labels=torch.tensor([[1,0,255]])
        a=torch.tensor([[.5,-.5,-100.]],requires_grad=True)
        b=torch.tensor([[.5,-.5,100.]],requires_grad=True)
        loss=masked_binary_loss(a,labels)
        self.assertTrue(torch.equal(loss,masked_binary_loss(b,labels)))
        loss.backward()
        self.assertEqual(float(a.grad[0,2]),0.)
        self.assertLess(float(a.grad[0,0]),0.)
        self.assertGreater(float(a.grad[0,1]),0.)

    def test_all_unknown_is_not_a_zero_loss_training_example(self):
        with self.assertRaisesRegex(ValueError,'No supervised'):
            masked_binary_loss(torch.zeros(2,2),torch.full((2,2),255))

    def test_invalid_label_and_shape_rejected(self):
        with self.assertRaisesRegex(ValueError,'Invalid label'):
            masked_binary_loss(torch.zeros(1),torch.tensor([2]))
        with self.assertRaisesRegex(ValueError,'shape'):
            masked_binary_loss(torch.zeros(2),torch.tensor([1]))


if __name__=='__main__':unittest.main()

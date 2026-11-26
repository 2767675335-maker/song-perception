import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from train_arrow_locator import make_targets,locator_loss,decode,ArrowLocator


class LocatorTests(unittest.TestCase):
    def test_unknown_cells_ignored_and_center_localized(self):
        arrow=torch.full((180,320),255,dtype=torch.long);arrow[:8,:8]=0
        mask=torch.zeros((1,180,320),dtype=torch.bool);mask[0,80:100,120:140]=True
        sample={'arrow':arrow,'instance_masks':mask,'directions':torch.tensor([[0.,0.,1.,0.]])}
        labels,objects=make_targets(sample)
        self.assertEqual(int((labels==1).sum()),1)
        self.assertEqual(int((labels==0).sum()),4)
        logits=torch.zeros((1,9,45,80),requires_grad=True)
        loss,_=locator_loss(logits,labels[None],[objects]);loss.backward()
        self.assertTrue(torch.all(logits.grad[0,0][labels==255]==0))
        cx,cy=objects[0]['cell']
        reg=logits.grad[0,1:].clone();reg[:,cy,cx]=0
        self.assertTrue(torch.all(reg==0))

    def test_grid_center_decodes_to_known_box(self):
        output=torch.full((9,45,80),-20.)
        output[0,22,32]=10.
        # Cell center (130,90); target box [120,80,140,100].
        target=torch.tensor([10/320,10/180,10/320,10/180])
        output[1:5,22,32]=torch.log(torch.expm1((target-1e-5)/.05))
        result=decode(output,320,180)
        self.assertEqual(len(result),1)
        self.assertTrue(torch.allclose(torch.tensor(result[0]['box']),torch.tensor([120.,80.,140.,100.]),atol=1e-4))

    def test_output_grid_matches_targets(self):
        torch.set_num_threads(2)
        self.assertEqual(tuple(ArrowLocator()(torch.zeros(1,3,180,320)).shape),(1,9,45,80))

    def test_peak_ranking_uses_logits_when_sigmoid_saturates(self):
        output=torch.full((9,8,8),-30.)
        output[0,2,2]=22.;output[0,2,3]=24.
        self.assertEqual(float(output[0,2,2].sigmoid()),float(output[0,2,3].sigmoid()))
        output[1:5]=0.
        result=decode(output,32,32,topk=1)
        self.assertEqual(len(result),1)
        # The higher raw peak is at (3,2), center=(14,10).
        box=result[0]['box']
        self.assertAlmostEqual((box[0]+box[2])/2,14.,places=4)

    def test_separate_review_adds_center_negatives_without_changing_semantics(self):
        labels=torch.full((180,320),255,dtype=torch.long)
        before=labels.clone()
        background=torch.zeros_like(labels,dtype=torch.bool);background[172:180,:]=True
        sample={'arrow':labels,'instance_masks':torch.empty((0,180,320),dtype=torch.bool),
                'directions':torch.empty((0,4)),'reviewed_center_background':background}
        center,_=make_targets(sample)
        self.assertEqual(int((center==0).sum()),160)
        self.assertTrue(torch.equal(labels,before))
        self.assertTrue(torch.all(center[:43]==255))

    def test_center_negative_review_cannot_overlap_known_arrow(self):
        mask=torch.zeros((1,180,320),dtype=torch.bool);mask[0,80:100,120:140]=True
        sample={'arrow':torch.full((180,320),255),'instance_masks':mask,
                'directions':torch.tensor([[1.,0.,0.,0.]]),
                'reviewed_center_background':mask[0].clone()}
        with self.assertRaisesRegex(ValueError,'intersects known arrow'):make_targets(sample)


if __name__=='__main__':unittest.main()

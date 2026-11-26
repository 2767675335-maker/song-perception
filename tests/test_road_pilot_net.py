import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models.road_pilot_net import RoadPilotNet,sparse_road_loss


class RoadPilotNetTests(unittest.TestCase):
    def test_joint_heads_and_unknown_gradients(self):
        logits=torch.zeros((1,6,9,13),requires_grad=True)
        label=torch.full((9,13),255,dtype=torch.long)
        label[2,3]=1;label[7,8]=0
        mask=torch.zeros((1,9,13),dtype=torch.bool);mask[0,2,3]=True
        sample={'lane':label,'arrow':label.clone(),'instance_masks':mask,
                'directions':torch.tensor([[1.,0.,0.,1.]])}
        loss,terms=sparse_road_loss(logits,[sample]);loss.backward()
        self.assertEqual(set(terms),{'lane','arrow','directions'})
        self.assertTrue(torch.all(logits.grad[0,:2][:,label==255]==0))
        self.assertTrue(torch.all(logits.grad[0,2:][:,~mask[0]]==0))
        self.assertLess(float(logits.grad[0,2,2,3]),0)
        self.assertGreater(float(logits.grad[0,3,2,3]),0)
        self.assertLess(float(logits.grad[0,5,2,3]),0)

    def test_all_unknown_batch_rejected(self):
        sample={'lane':torch.full((8,8),255),'arrow':torch.full((8,8),255),
                'instance_masks':torch.empty((0,8,8),dtype=torch.bool),'directions':torch.empty((0,4))}
        with self.assertRaisesRegex(ValueError,'No observed'):
            sparse_road_loss(torch.zeros((1,6,8,8)),[sample])

    def test_model_handles_odd_image_dimensions(self):
        torch.set_num_threads(2)
        model=RoadPilotNet()
        result=model(torch.zeros(1,3,27,49))
        self.assertEqual(tuple(result.shape),(1,6,27,49))
        result.mean().backward()
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())

    def test_direction_instances_have_equal_weight_despite_area(self):
        logits=torch.zeros((1,6,8,8),requires_grad=True)
        masks=torch.zeros((2,8,8),dtype=torch.bool)
        masks[0,1,1]=True;masks[1,4:6,4:6]=True
        unknown=torch.full((8,8),255)
        sample={'lane':unknown,'arrow':unknown,'instance_masks':masks,
                'directions':torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])}
        loss,_=sparse_road_loss(logits,[sample]);loss.backward()
        gradient=logits.grad[0,2]
        self.assertAlmostEqual(float(gradient[masks[0]].sum()),float(gradient[masks[1]].sum()))


if __name__=='__main__':
    unittest.main()

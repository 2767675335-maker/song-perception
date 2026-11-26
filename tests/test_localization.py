"""Check oracle geometry and ensure experiment changes only center weights."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import analyze_localization as loc
from prepare_localization_experiment import build_variant


class LocalizationTests(unittest.TestCase):
    def test_size_substitution_preserves_geometric_center(self):
        gt=np.array([2.,2.,4.,1.,2.,20.,.7])
        pred=np.array([1.5,1.6,3.6,1.2,1.8,20.3,.8])
        fixed=loc.substitute(pred,gt,'size')
        np.testing.assert_allclose(loc.center(fixed),loc.center(pred))
        np.testing.assert_allclose(fixed[:3],gt[:3])
        for component in ['center','size','yaw']:
            pred=loc.substitute(pred,gt,component)
        self.assertAlmostEqual(loc.iou(pred,gt),1.,places=4)

    def test_rotated_box_point_count(self):
        box=np.array([2.,2.,4.,0.,2.,10.,np.pi/2])
        points=np.array([[0,1,10],[0,1,11.5],[1.5,1,10],[0,-1,10]])
        self.assertEqual(loc.point_count(points,box),2)

    def test_only_center_loss_weights_change(self):
        baseline=yaml.safe_load((ROOT/'external/OpenPCDet/tools/cfgs/custom_models/song_pointpillar_car.yaml').read_text())
        before=copy.deepcopy(baseline)
        variant=build_variant(baseline)
        self.assertEqual(baseline,before)
        weights=variant['MODEL']['DENSE_HEAD']['LOSS_CONFIG']['LOSS_WEIGHTS']
        self.assertEqual(weights['code_weights'],[1.5,1.5,1.5,1,1,1,1])
        weights['code_weights']=[1.]*7
        self.assertEqual(variant,baseline)


if __name__=='__main__':unittest.main()

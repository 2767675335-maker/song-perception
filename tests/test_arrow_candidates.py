import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from arrow_candidate_pipeline import component_boxes


class CandidateTests(unittest.TestCase):
    def test_components_keep_border_and_filter_noise(self):
        p=np.zeros((20,30),np.float32);p[:4,:5]=.9;p[10,10]=.99
        result=component_boxes(p,min_area=4)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['component_area_pixels'],20)
        self.assertEqual(result[0]['box'],[0,0,6,5])

    def test_empty_image_has_no_candidates(self):
        self.assertEqual(component_boxes(np.zeros((10,12))),[])

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):component_boxes(np.full((4,4),np.nan))


if __name__=='__main__':unittest.main()

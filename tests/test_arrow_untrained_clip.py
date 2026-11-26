import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_arrow_untrained_clip import inside


class RegionAuditTests(unittest.TestCase):
    def test_review_rectangles_are_half_open(self):
        rectangle=[100,200,300,400]
        self.assertTrue(inside([100,200],rectangle))
        self.assertTrue(inside([299.9,399.9],rectangle))
        self.assertFalse(inside([300,300],rectangle))
        self.assertFalse(inside([200,400],rectangle))
        self.assertFalse(inside([99.9,250],rectangle))

if __name__=='__main__':unittest.main()

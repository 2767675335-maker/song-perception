"""Instrumentation must preserve original KITTI TP/FP/FN semantics."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import analyze_vehicle_errors as errors


class ErrorTraceTests(unittest.TestCase):
    def test_trace_preserves_matching_and_ignore_rules(self):
        original = errors.analysis.functions()['compute_statistics_jit']
        traced = errors.traced_matcher()
        rng = np.random.default_rng(42)
        for _ in range(100):
            ng, nd = int(rng.integers(0,8)), int(rng.integers(0,12))
            overlap = rng.random((nd,ng))
            gt = rng.random((ng,5)); dt = rng.random((nd,6))
            ignored_gt = rng.integers(-1,2,ng);ignored_det = rng.integers(-1,2,nd)
            args = (overlap,gt,dt,ignored_gt,ignored_det,np.empty((0,4)),2,.7,.3,True,False)
            expected = original(*args)
            traced['trace'].clear()
            actual = traced['compute_statistics_jit'](*args)
            self.assertEqual(actual[:4],expected[:4])
            np.testing.assert_array_equal(actual[4],expected[4])
            for index,status in enumerate(['TP','FP','FN']):
                self.assertEqual(sum(s == status for s,i,j in traced['trace']),expected[index])


if __name__ == '__main__':unittest.main()

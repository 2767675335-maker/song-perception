"""拒绝未完成、异帧和不同环境的测速结果。"""
import copy
import importlib.util
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('compare_benchmarks',ROOT/'tools/compare_benchmarks.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class ComparisonTests(unittest.TestCase):
    def test_comparison_conditions(self):
        a={'model':'pointpillars','status':'complete','gpu':'1060','torch':'2.5.1','cuda':'12.4',
           'sample_ids':['000001','000003'],'split_sha256':'hash','warmup':10,'repeats':3,'batch':1,
           'precision':'FP32','torch_cpu_threads':1,'cudnn_benchmark':False,'tf32':False,
           'score_threshold':.1,'timing':'same','summary':{'measurements':6}}
        b={**copy.deepcopy(a),'model':'yolo'}
        self.assertEqual(len(m.validate([a,b])),2)
        for key,value in [('status','failed'),('gpu','3050'),('sample_ids',['000001']),('precision','FP16')]:
            with self.assertRaises(ValueError):m.validate([a,{**b,key:value}])
        b['summary']['measurements']=5
        with self.assertRaises(ValueError):m.validate([a,b])
if __name__=='__main__':unittest.main()

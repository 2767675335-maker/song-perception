"""检查同帧样本约束、缺失YOLO与空预测的区分、非法框拒绝。"""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
spec=importlib.util.spec_from_file_location('visual_compare',ROOT/'tools/visualize_2d_comparison.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ComparisonTests(unittest.TestCase):
    def test_selection_enforces_validation_ids(self):
        ids=['000001','000002','000003']
        self.assertEqual(module.choose_samples(ids,None,2),['000001','000003'])
        with self.assertRaises(ValueError):module.choose_samples(ids,['000004'],2)
        with self.assertRaises(ValueError):module.choose_samples(ids,['000001','000001'],2)

    def test_missing_yolo_is_distinct_from_empty(self):
        image=np.zeros((80,200,3),dtype=np.uint8)
        gt={'name':np.array([]),'bbox':np.zeros((0,4))}
        pp={'name':np.array([]),'score':np.array([])}
        missing,n=module.render('000001',image,gt,pp,None,None,.3,cell_width=300)
        empty,m=module.render('000001',image,gt,pp,[],None,.3,cell_width=300)
        self.assertEqual(n,0);self.assertEqual(m,0)
        self.assertEqual(missing.shape,empty.shape)
        self.assertFalse(np.array_equal(missing,empty))

    def test_yolo_json_checks_and_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'000001.json'
            result={'frame_id':'000001','objects':[{'class':'Car','bbox_xyxy':[0,0,10,10],'score':.2}]}
            p.write_text(json.dumps(result));self.assertEqual(module.yolo_objects(p,'000001',.3),[])
            with self.assertRaises(ValueError):module.yolo_objects(p,'000002',.3)
            result['objects'][0]['bbox_xyxy']=[10,0,0,10];p.write_text(json.dumps(result))
            with self.assertRaises(ValueError):module.yolo_objects(p,'000001',.3)


if __name__=='__main__':unittest.main()

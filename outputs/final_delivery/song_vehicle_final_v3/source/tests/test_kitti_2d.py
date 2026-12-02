"""验证统一二维入口的忽略规则、空预测与两种格式一致性。"""
import importlib.util
import json
import pickle
from pathlib import Path
import tempfile
import unittest
import numpy as np
from src.evaluation.kitti_2d import annotation,official_functions,evaluate

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('evaluate_2d',ROOT/'tools/evaluate_2d.py')
tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)


class Kitti2dTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.functions=official_functions()

    def test_van_dontcare_and_small_detection_ignored(self):
        gt=annotation(['Car','Van','DontCare'],[[0,0,100,100],[200,0,300,100],[400,0,500,100]],occluded=[0,0,0],truncated=[0,0,0])
        dt=annotation(['Car']*4,[[0,0,100,100],[200,0,300,100],[410,10,490,90],[600,0,610,10]],[.9]*4)
        valid,ig,idt,dc=self.functions['clean_data'](gt,dt,0,1)
        self.assertEqual(valid,1);self.assertEqual(ig,[0,1,-1]);self.assertEqual(idt,[0,0,0,1])
        result=self.functions['compute_statistics_jit'](
            self.functions['image_box_overlap'](dt['bbox'],gt['bbox']),
            np.column_stack([gt['bbox'],gt['alpha']]),np.column_stack([dt['bbox'],dt['alpha'],dt['score']]),
            np.array(ig),np.array(idt),np.array(dc).reshape(-1,4),0,.7,.1,True,False)
        self.assertEqual(result[:3],(1,0,0))

    def test_kitti_and_yolo_loaders_equal_and_missing_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);k=root/'k';j=root/'j';k.mkdir();j.mkdir()
            (k/'000001.txt').write_text('Car -1 -1 0 0 0 100 100 1 1 1 0 0 1 0 0.9\nCar -1 -1 0 1 1 20 20 1 1 1 0 0 1 0 0.05\n')
            (j/'000001.json').write_text(json.dumps({'frame_id':'000001','objects':[
                {'class':'Car','bbox_xyxy':[0,0,100,100],'score':.9},
                {'class':'Car','bbox_xyxy':[1,1,20,20],'score':.05}]}))
            (k/'000002.txt').write_text('')
            (j/'000002.json').write_text(json.dumps({'frame_id':'000002','objects':[]}))
            a=tool.load_predictions(k,['000001','000002'],'kitti',.1)
            b=tool.load_predictions(j,['000001','000002'],'yolo-json',.1)
            for x,y in zip(a,b):
                for key in ['name','bbox','score']:np.testing.assert_array_equal(x[key],y[key])
            (j/'000002.json').unlink()
            with self.assertRaisesRegex(ValueError,'缺少1帧'):tool.load_predictions(j,['000001','000002'],'yolo-json',.1)

    def test_invalid_prediction_not_silently_accepted(self):
        with self.assertRaises(ValueError):annotation(['Car'],[[0,0,0,1]],[.9])
        with self.assertRaises(ValueError):annotation(['Car'],[[0,0,10,10]],[float('nan')])

    def test_ap_perfect_and_all_empty_predictions(self):
        gt=[annotation(['Car'],[[0,0,100,100]]) for _ in range(100)]
        dt=[annotation(['Car'],[[0,0,100,100]],[.99-i*.001]) for i in range(100)]
        ap,_=evaluate(gt,dt)
        for value in ap.values():self.assertAlmostEqual(value,100.)
        ap,_=evaluate(gt,[annotation([],[],[]) for _ in gt])
        for value in ap.values():self.assertEqual(value,0.)

    def test_pickle_preserves_precision_and_rejects_duplicate_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'result.pkl'
            row={'frame_id':'000001','name':np.array(['Car']),
                 'bbox':np.array([[.123456,0,100,100]],dtype=np.float32),
                 'score':np.array([.999123],dtype=np.float32),'alpha':np.array([0.],dtype=np.float32)}
            path.write_bytes(pickle.dumps([row]))
            actual=tool.load_predictions(path,['000001'],'pcdet-pkl',.1)[0]
            self.assertEqual(actual['bbox'].dtype,np.dtype('float32'))
            np.testing.assert_array_equal(actual['bbox'],row['bbox'])
            path.write_bytes(pickle.dumps([row,row]))
            with self.assertRaises(ValueError):tool.load_predictions(path,['000001'],'pcdet-pkl',.1)


if __name__=='__main__':unittest.main()

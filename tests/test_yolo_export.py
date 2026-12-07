"""回归检查逐帧数组输入，防止大图像路径列表耗尽文件句柄。"""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('yolo_eval',ROOT/'scripts/eval_yolo.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class FakeModel:
    def __init__(self):self.calls=0
    def predict(self,source,**kwargs):
        assert isinstance(source,np.ndarray), '不得传入全路径列表'
        assert source.shape==(10,20,3)
        self.calls+=1
        # Ultralytics数组输入默认path是image0.jpg；必须沿用输入文件帧ID。
        boxes=SimpleNamespace(xyxy=Array([]),conf=Array([]),cls=Array([]))
        return [SimpleNamespace(path='image0.jpg',boxes=boxes)]
class Array:
    def __init__(self,value):self.value=value
    def cpu(self):return self
    def tolist(self):return self.value
class ExportTests(unittest.TestCase):
    def test_exports_empty_frames_with_original_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'output';out.mkdir();files=[]
            for i in range(12):
                p=root/f'{i:06d}.png';cv2.imwrite(str(p),np.zeros((10,20,3),np.uint8));files.append(p)
            model=FakeModel();self.assertEqual(module.export_predictions(model,files,out),12)
            self.assertEqual(model.calls,12)
            for p in files:
                r=json.loads((out/f'{p.stem}.json').read_text())
                self.assertEqual(r,{'frame_id':p.stem,'objects':[]})
    def test_unreadable_image_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'000001.png';p.write_bytes(b'invalid')
            with self.assertRaises(ValueError):module.export_predictions(FakeModel(),[p],Path(tmp))
    def test_exports_all_three_classes(self):
        class ThreeClassModel(FakeModel):
            def predict(self, source, **kwargs):
                result=super().predict(source, **kwargs)[0]
                result.boxes=SimpleNamespace(xyxy=Array([[0,0,10,10]]*3),
                    conf=Array([.9,.8,.7]),cls=Array([0,1,2]))
                return [result]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'000001.png';output=root/'out';output.mkdir()
            cv2.imwrite(str(source),np.zeros((10,20,3),np.uint8))
            module.export_predictions(ThreeClassModel(),[source],output)
            result=json.loads((output/'000001.json').read_text())
            self.assertEqual([obj['class'] for obj in result['objects']],['Car','Pedestrian','Cyclist'])
if __name__=='__main__':unittest.main()

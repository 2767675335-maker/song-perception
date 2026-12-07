"""Check FOV parity against vendored KITTI and box matching semantics."""
import ast
import importlib.util
from pathlib import Path
import unittest
import numpy as np
from src.utils.kitti_input import calibration, crop_camera_fov

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('verify_inference', ROOT / 'tools/verify_inference.py')
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


class ConsistencyTests(unittest.TestCase):
    def test_fov_edges_match_official(self):
        tree = ast.parse((ROOT / 'external/OpenPCDet/pcdet/datasets/kitti/kitti_dataset.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'KittiDataset')
        function = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_fov_flag')
        function.decorator_list = []
        ctx = {'np': np}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'official_fov', 'exec'), ctx)
        c = calibration({'P2': np.array([[10,0,5,0],[0,10,5,0],[0,0,1,0]], dtype=np.float32),
                         'R0': np.eye(3, dtype=np.float32),
                         'Tr_velo2cam': np.eye(3, 4, dtype=np.float32)})
        points = np.array([[0,0,10,1], [-5,0,10,2], [5,0,10,3],
                           [0,-5,10,4], [0,5,10,5], [0,0,-10,6]], dtype=np.float32)
        expected = ctx['get_fov_flag'](c.lidar_to_rect(points[:,:3]), (10,10), c)
        np.testing.assert_array_equal(crop_camera_fov(points,c,(10,10)), points[expected])
        np.testing.assert_array_equal(points[expected,3], [1,2,4])

    def test_box_reordering_yaw_wrap_and_real_difference(self):
        boxes = np.array([[1,2,3,4,2,1,0], [10,0,1,4,2,1,.5]], dtype=float)
        ref = {'boxes_lidar':boxes,'score':np.array([.9,.8]),'name':np.array(['Car','Pedestrian'])}
        obj = [{'class':str(ref['name'][i]),'box_lidar':boxes[i].tolist(),'score':float(ref['score'][i])} for i in [1,0]]
        obj[1]['box_lidar'][6] += 2*np.pi
        self.assertTrue(verify.compare(obj,ref,.5)[0])
        obj[0]['class'] = 'Cyclist'
        self.assertFalse(verify.compare(obj,ref,.5)[0])
        obj[0]['class'] = 'Pedestrian'
        obj[0]['box_lidar'][0] += 1
        self.assertFalse(verify.compare(obj,ref,.5)[0])
        self.assertFalse(verify.compare(obj[:1],ref,.5)[0])


if __name__ == '__main__': unittest.main()

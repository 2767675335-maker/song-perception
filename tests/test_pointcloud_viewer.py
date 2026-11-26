"""验证LiDAR框几何和固定抽样，不依赖GPU或浏览器。"""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
spec=importlib.util.spec_from_file_location('pointcloud_export',ROOT/'tools/export_pointcloud_viewer.py')
viewer=importlib.util.module_from_spec(spec);spec.loader.exec_module(viewer)


class ViewerTests(unittest.TestCase):
    def test_lidar_corners_match_official_geometry(self):
        # 原工具函数会导入torch，所以提取纯NumPy corners_3d模板作独立对照。
        for yaw in [0,np.pi/2,-.6]:
            box=np.array([12.,-2.,-.5,4.,2.,1.5,yaw])
            corners=viewer.lidar_corners(box)
            np.testing.assert_allclose(corners.mean(axis=0),box[:3],atol=1e-12)
            self.assertAlmostEqual(np.linalg.norm(corners[0]-corners[1]),2.)
            self.assertAlmostEqual(np.linalg.norm(corners[1]-corners[2]),4.)
            self.assertAlmostEqual(np.linalg.norm(corners[0]-corners[4]),1.5)
            # 局部前端面中心沿heading，防止行列旋转号反向。
            forward=corners[[0,1,4,5]].mean(axis=0)-box[:3]
            np.testing.assert_allclose(forward,[2*np.cos(yaw),2*np.sin(yaw),0],atol=1e-12)
        with self.assertRaises(ValueError):viewer.lidar_corners([0,0,0,-1,1,1,0])

    def test_sampling_is_reproducible_and_preserves_input(self):
        points=np.arange(400).reshape(100,4);original=points.copy()
        a=viewer.sample_points(points,10,666);b=viewer.sample_points(points,10,666)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(points,original)
        self.assertEqual(len(a),10);self.assertEqual(len(np.unique(a[:,0])),10)
        np.testing.assert_array_equal(viewer.sample_points(points,100,1),points)

    def test_template_is_self_contained(self):
        text=(ROOT/'src/visualization/pointcloud_viewer.html').read_text()
        self.assertEqual(text.count('__SONG_DATA__'),1)
        self.assertNotIn('src="http',text)
        for name in ['prev','next','threshold','gt','pred','save','view']:
            self.assertIn(f'id="{name}"',text)


if __name__=='__main__':unittest.main()

"""低分边界零面积候选不阻塞统一阈值评估，损坏数据仍拒绝。"""
import unittest
from src.evaluation.kitti_2d import select_yolo_objects
class DegenerateTests(unittest.TestCase):
    def test_zero_area_below_floor_only(self):
        obj={'class':'Car','bbox_xyxy':[20,0,40,0],'score':.01}
        self.assertEqual(select_yolo_objects([obj],.1),[])
        with self.assertRaises(ValueError):select_yolo_objects([obj],.001)
        for box in [[20,0,10,0],[0,0,float('nan'),1]]:
            with self.assertRaises(ValueError):select_yolo_objects([{**obj,'bbox_xyxy':box}],.1)
        good={**obj,'bbox_xyxy':[0,0,20,20],'score':.5}
        self.assertEqual(select_yolo_objects([obj,good],.1),[good])
if __name__=='__main__':unittest.main()

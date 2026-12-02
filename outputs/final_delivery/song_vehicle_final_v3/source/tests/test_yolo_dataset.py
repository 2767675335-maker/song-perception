"""检查坐标转换、空标签及划分隔离，避免2D数据准备错误。"""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prepare_yolo',ROOT/'tools/prepare_yolo_dataset.py')
tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)


def label(name,box):return f'{name} 0 0 0 '+ ' '.join(map(str,box))+' 1 1 1 0 0 10 0'


class YoloDataTests(unittest.TestCase):
    def test_clip_and_noncar_policy(self):
        labels,stats=tool.convert_label('\n'.join([label('Car',[-10,10,100,50]),label('Van',[0,0,10,10]),
            label('DontCare',[0,0,10,10]),label('Car',[20,20,10,10])]),100,50)
        self.assertEqual(len(labels),1)
        np.testing.assert_allclose(list(map(float,labels[0].split())),[0,.5,.6,1,.8])
        self.assertEqual(stats['invalid_car_boxes'],1)
        self.assertEqual(stats['DontCare'],1)
        self.assertEqual(tool.convert_label('',100,50)[0],[])
        with self.assertRaises(ValueError):tool.convert_label(label('Car',[0,0,float('nan'),1]),100,50)

    def test_conversion_links_and_original_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'kitti';(root/'ImageSets').mkdir(parents=True)
            for folder in ['image_2','label_2']:(root/'training'/folder).mkdir(parents=True)
            for split,sample in [('train','000001'),('val','000002')]:
                (root/'ImageSets'/f'{split}.txt').write_text(sample+'\n')
                cv2.imwrite(str(root/'training/image_2'/f'{sample}.png'),np.zeros((50,100,3),np.uint8))
                (root/'training/label_2'/f'{sample}.txt').write_text(label('Car',[0,0,20,20]) if split=='train' else '')
            destination=Path(tmp)/'yolo';result=tool.prepare(root,destination)
            self.assertEqual(result['status'],'complete')
            self.assertTrue((destination/'images/train/000001.png').is_symlink())
            self.assertEqual((destination/'labels/val/000002.txt').read_text(),'')
            self.assertEqual(yaml.safe_load((destination/'dataset.yaml').read_text())['names'],{0:'Car'})
            with self.assertRaises(FileExistsError):tool.prepare(root,destination)
            (root/'ImageSets/val.txt').write_text('000001\n')
            with self.assertRaisesRegex(ValueError,'重叠'):tool.prepare(root,Path(tmp)/'invalid')


if __name__=='__main__':unittest.main()

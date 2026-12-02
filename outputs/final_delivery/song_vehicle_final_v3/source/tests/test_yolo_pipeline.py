"""检查一键流程顺序、跳过训练方式及试跑数据隔离。"""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


runner=load('yolo_pipeline','scripts/run_yolo_pipeline.py')
smoke=load('yolo_smoke','tools/yolo_smoke_test.py')


class PipelineTests(unittest.TestCase):
    def test_plan_order_and_existing_checkpoint_skip_training(self):
        output=Path('/tmp/song test output')
        plan=runner.commands(output)
        self.assertEqual([stage for stage,cmd in plan],['smoke','training','exporting','baseline_evaluation','yolo_evaluation','comparing','visualizing'])
        self.assertIn('--reference-log',plan[3][1])
        self.assertIn('yolo-json',plan[4][1])
        checkpoint=Path('/tmp/last.pt')
        reused=runner.commands(output,checkpoint)
        self.assertNotIn('training',[stage for stage,cmd in reused])
        self.assertEqual(reused[0][1][reused[0][1].index('--checkpoint')+1],str(checkpoint))
        self.assertEqual(plan[-1][1][-1],str(output/'visual_comparison'))

    def test_smoke_data_separate_and_nonoverlapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'Song'
            source=root/'data/processed/yolo_car'
            splitdir=root/'data/processed/kitti_format/ImageSets';splitdir.mkdir(parents=True)
            originals={}
            for split,start in [('train',0),('val',100)]:
                ids=[f'{i:06d}' for i in range(start,start+20)]
                (splitdir/f'{split}.txt').write_text('\n'.join(ids))
                for directory,ext in [('images','.png'),('labels','.txt')]:
                    (source/directory/split).mkdir(parents=True)
                    for sample in ids:
                        path=source/directory/split/(sample+ext);path.write_bytes(b'fixture');originals[path]=path.read_bytes()
            output=root/'outputs/smoke/data'
            with patch.object(smoke,'ROOT',root):chosen=smoke.prepare_data(output)
            self.assertEqual(len(chosen['train']),16);self.assertEqual(len(chosen['val']),8)
            self.assertFalse(set(chosen['train'])&set(chosen['val']))
            for path,content in originals.items():self.assertEqual(path.read_bytes(),content)
            for split in chosen:
                for sample in chosen[split]:self.assertTrue((output/'images'/split/f'{sample}.png').is_symlink())


if __name__=='__main__':unittest.main()

"""Verify experiment isolation and strict AP extraction before long training."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
import yaml

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('localization_runner',ROOT/'scripts/run_localization_experiment.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


class ExperimentLaunchTests(unittest.TestCase):
    def test_strict_ap_extraction_ignores_relaxed_result(self):
        strict='Car AP_R40@0.70, 0.70, 0.70:\nbbox AP:99, 95, 95\nbev  AP:97, 94, 92\n3d   AP:96, 88, 85\n'
        text=strict+'Car AP_R40@0.70, 0.50, 0.50:\nbbox AP:100,100,100\nbev AP:100,100,100\n3d AP:100,100,100\n'
        self.assertEqual(runner.parse_ap(text)['3D']['Moderate'],88)
        with self.assertRaises(ValueError):runner.parse_ap('Car AP@0.70, 0.70, 0.70:')

    def test_reject_changed_variant_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/'data/processed/kitti_format';(dataset/'ImageSets').mkdir(parents=True)
            for split in ['train','val']:
                (dataset/'ImageSets'/f'{split}.txt').write_text('000001' if split=='train' else '000002')
                (dataset/f'{split}.pkl').touch()
            (dataset/'kitti_dbinfos_train.pkl').touch()
            base_yaml=root/'data.yaml';base_yaml.write_text(yaml.safe_dump({'DATA_PATH':str(dataset),
                'INFO_PATH':{'train':['train.pkl'],'test':['val.pkl']}}))
            cfg={'DATA_CONFIG':{'_BASE_CONFIG_':str(base_yaml)},'MODEL':{'DENSE_HEAD':{
                'LOSS_CONFIG':{'LOSS_WEIGHTS':{'code_weights':[1.]*7}}}}}
            baseline=root/'baseline.yaml';baseline.write_text(yaml.safe_dump(cfg))
            variant=root/'variant.yaml';variant.write_text(yaml.safe_dump(runner.build_variant(cfg)))
            plan={'baseline_config':str(baseline),'variant_config':str(variant),
                  'baseline_config_sha256':runner.digest(baseline)}
            for split in ['train','val']:plan[f'{split}_split_sha256']=runner.digest(dataset/'ImageSets'/f'{split}.txt')
            runner.validate(plan,root)
            bad=copy.deepcopy(cfg);bad['MODEL']['DENSE_HEAD']['LOSS_CONFIG']['LOSS_WEIGHTS']['code_weights']=[2.]*7
            variant.write_text(yaml.safe_dump(bad))
            with self.assertRaisesRegex(ValueError,'中心残差'):runner.validate(plan,root)
            variant.write_text(yaml.safe_dump(runner.build_variant(cfg)))
            (dataset/'ImageSets/val.txt').write_text('000003')
            with self.assertRaisesRegex(ValueError,'划分已改变'):runner.validate(plan,root)


if __name__=='__main__':unittest.main()

"""CPU integration checks for relocation, bundle integrity and launch semantics."""
import contextlib
import importlib.util
import io
import json
import pickle
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import yaml
ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PortabilityTests(unittest.TestCase):
    def test_relocated_commands_use_relative_framework_config(self):
        with tempfile.TemporaryDirectory(prefix='song relocated ') as tmp:
            target = Path(tmp) / 'different-user' / 'Song'
            for name in ['scripts', 'src', 'configs']:
                shutil.copytree(ROOT / name, target / name)
            for script, args, expected in [
                ('train_pointpillars.py', [], 'cfgs/custom_models/song_pointpillar_car.yaml'),
                ('train_pointpillars.py', ['--smoke'], 'cfgs/custom_models/song_pointpillar_smoke.yaml'),
                ('eval_pointpillars.py', [], 'cfgs/custom_models/song_pointpillar_car.yaml'),
            ]:
                result = subprocess.run([sys.executable, str(target / 'scripts' / script), '--dry-run', *args], cwd='/tmp', capture_output=True, text=True, check=True)
                self.assertIn(expected, result.stdout)
                self.assertNotIn(str(ROOT), result.stdout)
            ckpts = target / 'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/ckpt'
            ckpts.mkdir(parents=True)
            for epoch in [5, 10, 80]:
                (ckpts / f'checkpoint_epoch_{epoch}.pth').touch()
            result = subprocess.run([sys.executable, str(target / 'scripts/eval_pointpillars.py'), '--dry-run'], cwd='/tmp', capture_output=True, text=True, check=True)
            self.assertIn('checkpoint_epoch_80.pth', result.stdout)
            self.assertIn('--save_to_file', result.stdout)
            self.assertIn('--eval_tag eval_', result.stdout)
            old_eval = ckpts.parent / 'eval/epoch_80/val/protected'
            old_eval.mkdir(parents=True)
            result = subprocess.run([sys.executable, str(target / 'scripts/eval_pointpillars.py'),
                                     '--execute', '--eval-tag', 'protected'],
                                    cwd='/tmp', capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('FileExistsError', result.stderr)
            self.assertNotIn('No module named', result.stderr)

    def test_bundle_materializes_data_and_detects_corruption(self):
        exporter = load_tool('export_training_bundle')
        verifier = load_tool('verify_training_bundle')
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = tmp / 'source'
            (root / 'data/processed/kitti_format/training/velodyne').mkdir(parents=True)
            source = tmp / 'original.bin'
            source.write_bytes(b'pointcloud fixture')
            (root / 'data/processed/kitti_format/training/velodyne/000000.bin').symlink_to(source)
            (root / 'external/OpenPCDet/data').mkdir(parents=True)
            (root / 'external/OpenPCDet/data/training').symlink_to(root / 'data/processed/kitti_format/training', target_is_directory=True)
            archive_path = tmp / 'bundle.tar'
            with contextlib.redirect_stdout(io.StringIO()):
                exporter.export(root, archive_path)
            destination = tmp / 'destination'
            destination.mkdir()
            with tarfile.open(archive_path) as archive:
                self.assertTrue(all(m.isfile() for m in archive.getmembers()))
                self.assertFalse(any('/external/OpenPCDet/data/' in m.name for m in archive.getmembers()))
                for member in archive.getmembers():
                    out = destination / member.name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(archive.extractfile(member).read())
            source.unlink()  # target machine cannot access the original source
            with contextlib.redirect_stdout(io.StringIO()):
                verifier.verify(destination / 'Song')
            data = destination / 'Song/data/processed/kitti_format/training/velodyne/000000.bin'
            data.write_bytes(b'X' * data.stat().st_size)
            with self.assertRaises(SystemExit):
                verifier.verify(destination / 'Song')

    def test_smoke_preserves_baseline_metadata(self):
        tool = load_tool('prepare_smoke_test')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            framework = root / 'external/OpenPCDet'
            data = framework / 'data/kitti'
            data.mkdir(parents=True)
            for split in ['train', 'val']:
                (data / f'kitti_infos_{split}.pkl').write_bytes(pickle.dumps(list(range(30))))
            cfgs = framework / 'tools/cfgs'
            (cfgs / 'dataset_configs').mkdir(parents=True)
            (cfgs / 'custom_models').mkdir()
            (cfgs / 'dataset_configs/song_kitti_dataset.yaml').write_text(yaml.safe_dump({'INFO_PATH': {'train': ['kitti_infos_train.pkl']}}))
            (cfgs / 'custom_models/song_pointpillar_car.yaml').write_text(yaml.safe_dump({'DATA_CONFIG': {}, 'OPTIMIZATION': {}}))
            before = (data / 'kitti_infos_train.pkl').read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                tool.prepare(root)
            self.assertEqual((data / 'kitti_infos_train.pkl').read_bytes(), before)
            for split, count in [('train', 16), ('val', 8)]:
                self.assertEqual(len(pickle.loads((data / f'kitti_infos_{split}_smoke.pkl').read_bytes())), count)

    def test_bridge_configuration_at_new_location(self):
        tool = load_tool('setup_openpcdet')
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tool.build_dataset_config({'dataset': {'class_names': ['Car']}}, Path(tmp))
            self.assertEqual(cfg['DATA_PATH'], str(Path(tmp) / 'data/kitti'))
            sampling = cfg['DATA_AUGMENTOR']['AUG_CONFIG_LIST'][0]
            self.assertFalse(sampling['USE_ROAD_PLANE'])
            model = tool.build_model_config({}, {'model': {'name': 'PointPillar'}}, {}, Path(tmp)/'data.yaml')
            self.assertEqual(model['MODEL']['NAME'], 'PointPillar')

    def test_lazy_registry_delays_optional_module_import(self):
        spec = importlib.util.spec_from_file_location('song_lazy_registry', ROOT / 'external/OpenPCDet/pcdet/models/lazy_registry.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        registry = module.LazyRegistry('', {'unused': ('not_installed_optional_model', 'Unused'), 'Path': ('pathlib', 'Path')})
        self.assertIs(registry['Path'], Path)
        self.assertIs(registry['Path'], Path)
        with self.assertRaises(ModuleNotFoundError):
            registry['unused']


if __name__ == '__main__':
    unittest.main()

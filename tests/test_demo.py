import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DemoTests(unittest.TestCase):
    def test_output_validation_accepts_empty_and_rejects_invalid_boxes(self):
        render = load('render_demo', 'tools/render_demo_acceptance.py')
        render.validate_objects([], 'bbox_xyxy', .5)
        render.validate_objects([{'class': 'Car', 'score': .9, 'box_lidar': [0, 0, 0, 4, 2, 1.5, 0]}], 'box_lidar', .5)
        for box, score in [([1, 1, 1, 2], .9), ([0, 0, 2, 2], float('nan')), ([0, 0, 2, 2], .4)]:
            with self.assertRaises(ValueError):
                render.validate_objects([{'class': 'Car', 'score': score, 'bbox_xyxy': box}], 'bbox_xyxy', .5)

    def test_kitti_file_symlink_keeps_fov_command(self):
        demo = load('demo', 'scripts/demo.py')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / 'data/processed/kitti_three_class_seed666/training/velodyne'
            folder.mkdir(parents=True)
            external = root / 'original.bin'
            external.write_bytes(b'fake input for command construction only')
            source = folder / '000003.bin'
            source.symlink_to(external)
            with patch.object(demo, 'ROOT', root), patch.object(demo, 'DATA', folder.parent.parent), patch.object(demo.shutil, 'which', return_value='/fake/conda'), patch.object(demo.subprocess, 'run') as run, patch('sys.argv', ['demo.py', 'pointpillars', '--input', str(source), '--dry-run']):
                demo.main()
            command = run.call_args.args[0]
            self.assertIn('--kitti-training-dir', command)
            self.assertIn('--dry-run', command)

    def test_existing_output_is_preserved(self):
        demo = load('demo_output', 'scripts/demo.py')
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / 'input.png'
            source.touch()
            with patch('sys.argv', ['demo.py', 'yolo', '--input', str(source), '--output', str(folder)]), patch.object(demo.subprocess, 'run') as run:
                with self.assertRaises(SystemExit):
                    demo.main()
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()

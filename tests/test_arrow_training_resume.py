import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/train_arrow_yolo.py'
SPEC = importlib.util.spec_from_file_location('song_arrow_train_resume', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ArrowTrainingResumeTests(unittest.TestCase):
    def test_duplicate_csv_epoch_keeps_resumed_result_without_claiming_extra_epoch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'results.csv'
            path.write_text('epoch,train/box_loss,train/cls_loss,train/dfl_loss\n'
                            '1,1.0,2.0,3.0\n2,0.8,1.0,2.0\n2,0.7,0.9,1.9\n3,0.6,0.8,1.8\n')
            rows, duplicates = MODULE.completed_training_rows(path, 3)
        self.assertEqual(len(rows), 3)
        self.assertEqual(duplicates, 1)
        self.assertEqual(rows[1]['train/box_loss'], '0.7')

    def test_missing_epoch_does_not_pass_as_completed_training(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'results.csv'
            path.write_text('epoch,train/box_loss,train/cls_loss,train/dfl_loss\n1,1,2,3\n3,1,2,3\n')
            with self.assertRaisesRegex(RuntimeError, 'missing'):
                MODULE.completed_training_rows(path, 3)


if __name__ == '__main__':
    unittest.main()

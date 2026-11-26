import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('sequence_audit', Path(__file__).resolve().parents[1] / 'tools/audit_sequence_split.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SequenceAuditTests(unittest.TestCase):
    def test_nearest_frames_and_unseen_drive(self):
        mapping = {'a': {'drive': 'one', 'raw_frame': 10},
                   'b': {'drive': 'one', 'raw_frame': 20},
                   'c': {'drive': 'one', 'raw_frame': 19},
                   'd': {'drive': 'one', 'raw_frame': 30},
                   'e': {'drive': 'two', 'raw_frame': 10}}
        result = module.audit(mapping, ['a', 'b'], ['c', 'd', 'e'])
        self.assertEqual(result['shared_drives'], ['one'])
        self.assertEqual(result['val_frames_in_unseen_drives'], 1)
        self.assertEqual(result['nearest_train_raw_frame_gap_median'], 5.5)
        self.assertEqual(result['val_frames_near_train'], {'1': 1, '5': 1, '10': 2, '30': 2})

    def test_reject_overlap_duplicate_and_incomplete_coverage(self):
        mapping = {'a': {'drive': 'one', 'raw_frame': 1}, 'b': {'drive': 'two', 'raw_frame': 2}}
        for train, val in [(['a'], ['a', 'b']), (['a', 'a'], ['b']), (['a'], [])]:
            with self.assertRaises(ValueError):
                module.audit(mapping, train, val)


if __name__ == '__main__':
    unittest.main()

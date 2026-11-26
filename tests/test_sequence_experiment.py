import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('prepare_sequence', Path(__file__).resolve().parents[1] / 'tools/prepare_sequence_experiment.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SequenceSplitTests(unittest.TestCase):
    def test_reproducible_complete_and_drive_disjoint(self):
        mapping = {f'{drive*5+frame:06d}': {'drive': f'drive{drive}', 'raw_frame': frame}
                   for drive in range(30) for frame in range(5)}
        splits, assigned = module.group_split(mapping)
        again, _ = module.group_split(dict(reversed(list(mapping.items()))))
        self.assertEqual(splits, again)
        self.assertEqual(set().union(*(set(v) for v in splits.values())), set(mapping))
        self.assertEqual(sum(map(len, splits.values())), len(mapping))
        drives = {name: {mapping[sample]['drive'] for sample in samples} for name, samples in splits.items()}
        self.assertTrue(drives['train'].isdisjoint(drives['val']))
        self.assertTrue(drives['train'].isdisjoint(drives['holdout']))
        self.assertTrue(drives['val'].isdisjoint(drives['holdout']))
        self.assertEqual(len(assigned), 30)


if __name__ == '__main__':
    unittest.main()

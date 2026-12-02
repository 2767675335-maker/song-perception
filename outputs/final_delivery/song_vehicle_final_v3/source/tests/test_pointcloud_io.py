"""Reject malformed inputs before expensive GPU inference."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from src.utils.pointcloud_io import collect_inputs, load_points


class PointcloudTests(unittest.TestCase):
    def test_bin_and_npy_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            points = np.array([[1, 2, -1, .5], [3, 0, 0, .1]], dtype=np.float32)
            points.tofile(p / 'a.bin')
            np.save(p / 'b.npy', points)
            np.testing.assert_array_equal(load_points(p / 'a.bin'), load_points(p / 'b.npy'))
            self.assertEqual(len(collect_inputs(p)), 2)

    def test_reject_bad_size_shape_nonfinite_empty_and_integer(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'bad.bin').write_bytes(b'12345')
            with self.assertRaises(ValueError): load_points(p / 'bad.bin')
            for points in [np.zeros((2, 3)), np.zeros((0, 4)), np.full((1, 4), np.nan),
                           np.full((1, 4), np.inf), np.zeros((1, 4), dtype=int)]:
                np.save(p / 'bad.npy', points)
                with self.assertRaises(ValueError): load_points(p / 'bad.npy')

    def test_reject_duplicate_stems_and_missing_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(ValueError): collect_inputs(p)
            with self.assertRaises(FileNotFoundError): collect_inputs(p / 'missing')
            (p / 'a.bin').touch()
            (p / 'a.npy').touch()
            with self.assertRaises(ValueError): collect_inputs(p)


if __name__ == '__main__': unittest.main()

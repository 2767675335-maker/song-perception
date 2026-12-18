import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.lane_clrernet import rescale_lines


class TestLaneClrernet(unittest.TestCase):
    def test_rescale_lines_roundtrip(self):
        lines = [{'points': [[240.0, 270.0], [480.0, 540.0]], 'confidence': 0.9}]
        for dst in ((1242, 375), (1920, 1080), (960, 540)):
            up = rescale_lines(lines, (960, 540), dst)
            back = rescale_lines(up, dst, (960, 540))
            self.assertEqual(len(back), 1)
            self.assertAlmostEqual(back[0]['points'][0][0], 240.0, places=1)
            self.assertAlmostEqual(back[0]['points'][0][1], 270.0, places=1)
            self.assertAlmostEqual(back[0]['points'][1][0], 480.0, places=1)
            self.assertAlmostEqual(back[0]['points'][1][1], 540.0, places=1)
            self.assertEqual(back[0]['confidence'], 0.9)

    def test_rescale_lines_empty(self):
        self.assertEqual(rescale_lines([], (960, 540), (1242, 375)), [])


if __name__ == '__main__':
    unittest.main()

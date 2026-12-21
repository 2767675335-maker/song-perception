"""Unit tests for AdaptiveLaneDetector day/night lighting router."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.lane_adaptive import AdaptiveLaneDetector, classify_lighting


class _StubDay:
    def detect(self, bgr_img):
        return {
            'lines': [{'points': [[100.0, 500.0], [120.0, 400.0]], 'score': 0.9, 'source': 'stub_day'}],
            'method': 'stub_mapillary',
            'working_size': [960, 540],
        }


def _stub_night(bgr_img):
    return [{'points': [[200.0, 500.0], [220.0, 350.0]], 'score': 1.0, 'source': 'stub_night'}]


def test_day_image_routes_to_mapillary():
    img = np.full((540, 960, 3), 120, dtype=np.uint8)
    img[:190, :, :] = 180
    info = classify_lighting(img)
    assert info['is_night'] is False and info['route'] == 'mapillary', info

    det = AdaptiveLaneDetector(day_detector=_StubDay(), night_detector=_stub_night)
    res = det.detect(img)
    assert res['backend'] == 'adaptive_lane' and res['route'] == 'mapillary'
    assert res['lines'][0]['source'] == 'stub_day'


def test_night_image_routes_to_clrernet():
    img = np.full((540, 960, 3), 25, dtype=np.uint8)
    info = classify_lighting(img)
    assert info['is_night'] is True and info['route'] == 'clrernet', info

    det = AdaptiveLaneDetector(day_detector=_StubDay(), night_detector=_stub_night)
    res = det.detect(img)
    assert res['backend'] == 'adaptive_lane' and res['route'] == 'clrernet'
    assert res['lines'][0]['source'] == 'stub_night'


def test_shaded_daytime_with_bright_sky_stays_day():
    img = np.full((540, 960, 3), 62, dtype=np.uint8)
    img[:190, :, :] = 120
    info = classify_lighting(img)
    assert info['is_night'] is False and info['route'] == 'mapillary', info


if __name__ == '__main__':
    test_day_image_routes_to_mapillary()
    test_night_image_routes_to_clrernet()
    test_shaded_daytime_with_bright_sky_stays_day()
    print('ALL 3 test_lane_adaptive tests PASSED')

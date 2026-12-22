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

    det = AdaptiveLaneDetector(day_detector=_StubDay(), night_detector=_stub_night, use_segformer_veto=False, use_b4_rescue=False)
    res = det.detect(img)
    assert res['backend'] == 'adaptive_lane' and res['route'] == 'mapillary'
    assert res['lines'][0]['source'] == 'stub_day'


def test_day_image_applies_segformer_instance_veto():
    import cv2

    class _StubDayTwo:
        def detect(self, bgr_img):
            return {
                'lines': [
                    {'points': [[200.0, 500.0], [260.0, 350.0]], 'score': 0.85, 'source': 'stub_day'},
                    {'points': [[720.0, 500.0], [740.0, 350.0]], 'score': 0.80, 'source': 'stub_day'},
                ],
                'method': 'stub_mapillary',
                'working_size': [960, 540],
            }

    class _StubVeto:
        def infer_prob(self, bgr_img, out_size=(960, 540)):
            p = np.zeros((out_size[1], out_size[0]), dtype=np.float32)
            cv2.line(p, (200, 500), (260, 350), 0.90, thickness=4)
            return p

    img = np.full((540, 960, 3), 120, dtype=np.uint8)
    img[:190, :, :] = 180
    det = AdaptiveLaneDetector(day_detector=_StubDayTwo(), night_detector=_stub_night, veto_detector=_StubVeto(), veto_thr=0.20, use_b4_rescue=False)
    res = det.detect(img)
    assert res['route'] == 'mapillary'
    assert len(res['lines']) == 1
    assert res['lines'][0]['points'][0][0] == 200.0
    assert 'SegFormer-B2 valley-split/veto' in res['method']

    night = np.full((540, 960, 3), 25, dtype=np.uint8)
    nres = det.detect(night)
    assert nres['route'] == 'clrernet'
    assert nres['lines'][0]['source'] == 'stub_night'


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


def test_day_image_applies_b4_b5_rescue_average_and_fallback():
    import cv2

    class _StubDayWithArgmax:
        def detect(self, bgr_img):
            return {
                'lines': [{'points': [[200.0, 500.0], [260.0, 350.0]], 'score': 0.85, 'source': 'stub_day'}],
                'argmax_map': np.full((540, 960), 13, dtype=np.int32),
                'method': 'stub_mapillary',
                'working_size': [960, 540],
            }

    class _StubB4:
        def infer_prob(self, bgr_img, out_size=(960, 540)):
            p = np.zeros((out_size[1], out_size[0]), dtype=np.float32)
            cv2.line(p, (660, 520), (620, 320), 0.95, thickness=6)
            cv2.line(p, (820, 520), (800, 320), 0.95, thickness=6)
            return p

    class _StubB5:
        def infer_prob(self, bgr_img, out_size=(960, 540)):
            p = np.zeros((out_size[1], out_size[0]), dtype=np.float32)
            cv2.line(p, (660, 520), (620, 320), 0.95, thickness=6)
            return p

    img = np.full((540, 960, 3), 120, dtype=np.uint8)
    img[:190, :, :] = 180

    det_avg = AdaptiveLaneDetector(
        day_detector=_StubDayWithArgmax(),
        night_detector=_stub_night,
        use_segformer_veto=False,
        use_b4_rescue=True,
        rescue_detector=_StubB4(),
        rescue_b5_detector=_StubB5(),
    )
    res_avg = det_avg.detect(img)
    assert res_avg['route'] == 'mapillary'
    assert 'SegFormer-B4+B5 rescue' in res_avg['method']
    assert len(res_avg['lines']) == 2, res_avg['lines']
    assert any(ln.get('source') == 'segformer_b4_rescue' for ln in res_avg['lines'])

    det_fb = AdaptiveLaneDetector(
        day_detector=_StubDayWithArgmax(),
        night_detector=_stub_night,
        use_segformer_veto=False,
        use_b4_rescue=True,
        rescue_detector=_StubB4(),
        segformer_b5_weights=Path('/nonexistent/segformer_b5.pth'),
    )
    res_fb = det_fb.detect(img)
    assert 'SegFormer-B4 rescue' in res_fb['method']
    assert 'B4+B5' not in res_fb['method']
    assert len(res_fb['lines']) == 3, res_fb['lines']


if __name__ == '__main__':
    test_day_image_routes_to_mapillary()
    test_day_image_applies_segformer_instance_veto()
    test_night_image_routes_to_clrernet()
    test_shaded_daytime_with_bright_sky_stays_day()
    test_day_image_applies_b4_b5_rescue_average_and_fallback()
    print('ALL 5 test_lane_adaptive tests PASSED')

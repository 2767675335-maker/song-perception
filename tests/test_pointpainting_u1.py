"""CPU unit tests for PointPainting uint8/float32 prep, U1/SECOND configs, and Val-only fusion."""
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PointPaintingUnitTests(unittest.TestCase):
    def test_dilate_and_paired_rider(self):
        prep = load_tool('prepare_pointpainting_labels')
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[2, 2] = 1
        dil = prep.dilate_mask_3x3(mask)
        self.assertEqual(int(dil.sum()), 9)
        self.assertEqual(int(prep.dilate_mask_3x3(np.zeros((0, 0), dtype=np.uint8)).size), 0)

        bike = [np.array([10.0, 20.0, 30.0, 40.0])]  # y_mid = 30.0
        rider = np.array([12.0, 10.0, 28.0, 35.0])    # overlaps > 0.15 & py2=35 >= 30
        floating = np.array([12.0, 10.0, 28.0, 28.0]) # py2=28 < 30
        far = np.array([100.0, 10.0, 120.0, 50.0])
        self.assertTrue(prep.is_paired_rider(rider, bike, require_below_mid=True))
        self.assertFalse(prep.is_paired_rider(floating, bike, require_below_mid=True))
        self.assertTrue(prep.is_paired_rider(floating, bike, require_below_mid=False))
        self.assertFalse(prep.is_paired_rider(far, bike, require_below_mid=True))

    def test_uint8_label_map_strict_car_and_priority(self):
        prep = load_tool('prepare_pointpainting_labels')
        h, w = 20, 20
        cls_ids = np.array([5, 7, 2, 0, 1])  # bus, truck, car, person, bicycle
        xyxy = np.array([
            [0, 0, 5, 5],     # bus (ignored in U1)
            [0, 5, 5, 10],    # truck (ignored in U1)
            [6, 6, 16, 16],   # car -> 1
            [8, 8, 11, 11],   # unpaired person (disjoint from bicycle box) -> 2
            [12, 12, 14, 14], # bicycle -> 3
        ], dtype=np.float32)
        masks = np.zeros((5, h, w), dtype=np.float32)
        masks[0, 0:4, 0:4] = 1.0
        masks[1, 5:9, 0:4] = 1.0
        masks[2, 6:16, 6:16] = 1.0
        masks[3, 8:11, 8:11] = 1.0
        masks[4, 12:14, 12:14] = 1.0
        lmap = prep.build_uint8_label_map(h, w, cls_ids, xyxy, masks)
        self.assertEqual(int(lmap[1, 1]), 0)
        self.assertEqual(int(lmap[6, 1]), 0)
        self.assertEqual(int(lmap[6, 6]), 1)
        self.assertEqual(int(lmap[7, 7]), 2)   # 1-px dilation of label 2 overrides 1
        self.assertEqual(int(lmap[12, 12]), 3)
        self.assertEqual(int(lmap[11, 11]), 3) # 1-px dilation of label 3 overrides dilated 2

    def test_float32_score_map_and_point_assignment(self):
        prep = load_tool('prepare_pointpainting_labels')
        smap = prep.build_float32_score_map(
            12, 12,
            cls_ids=np.array([7, 0, 1]),
            confs=np.array([0.8, 0.7, 0.6], dtype=np.float32),
            xyxy=np.array([[0, 0, 4, 4], [5, 2, 10, 10], [6, 6, 10, 10]], dtype=np.float32),
            masks=None,
        )
        self.assertAlmostEqual(float(smap[1, 1, 0]), 0.8, places=5)
        self.assertAlmostEqual(float(smap[7, 7, 1]), 0.7, places=5)
        self.assertAlmostEqual(float(smap[7, 7, 2]), 0.63, places=5)

        pts_raw = np.array([[10.0, 0.0, 0.0, 0.5], [80.0, 0.0, 0.0, 0.2]], dtype=np.float32)
        pts_img = np.array([[7.0, 7.0], [1.0, 1.0]], dtype=np.float32)
        pts_depth = np.array([10.0, 80.0], dtype=np.float32)
        f32 = prep.assign_points_float32(pts_raw, pts_img, pts_depth, smap)
        self.assertEqual(f32.shape, (1, 8))
        self.assertAlmostEqual(float(f32[0, 7]), 1.0 - 0.7, places=5)

        lmap = np.zeros((12, 12), dtype=np.uint8)
        lmap[7, 7] = 3
        u8 = prep.assign_points_uint8(pts_img, pts_depth, lmap)
        np.testing.assert_array_equal(u8, np.array([3, 0], dtype=np.uint8))

        matched = prep.match_gt_labels_nn(
            np.array([[0.05, 0.0, 0.0]], dtype=np.float32),
            np.array([10.0, 0.0, 0.0], dtype=np.float32),
            np.array([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float32),
            np.array([2, 1], dtype=np.uint8),
        )
        np.testing.assert_array_equal(matched, np.array([2], dtype=np.uint8))
        self.assertEqual(len(prep.match_gt_labels_nn(np.zeros((0, 3), dtype=np.float32), np.zeros(3), np.zeros((1, 3)), np.array([1], dtype=np.uint8))), 0)

    def test_u1_and_second_helpers_and_configs(self):
        u1 = load_tool('train_pointpainting_u1')
        sec = load_tool('train_pointpainting_second')

        pts4 = np.array([[1.0, 2.0, 3.0, 0.4], [4.0, 5.0, 6.0, 0.8]], dtype=np.float32)
        pts8 = u1.attach_onehot_from_u8(pts4, np.array([3, 0], dtype=np.uint8))
        self.assertEqual(pts8.shape, (2, 8))
        np.testing.assert_allclose(pts8[0, 4:], [0.0, 0.0, 1.0, 0.0])
        np.testing.assert_allclose(pts8[1, 4:], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(u1.attach_onehot_from_u8(np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.uint8)).shape, (0, 8))

        dropped = u1.apply_painting_dropout(pts8, drop_prob=1.0, rng=np.random.default_rng(0))
        np.testing.assert_allclose(dropped[:, 4:], np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]))

        f32_pts = np.array([[1.0, 2.0, 3.0, 0.5, 0.8, 0.0, 0.0, 0.2]], dtype=np.float32)
        jit = sec.apply_float32_painting_aug(f32_pts, drop_prob=0.0, jitter_prob=1.0, rng=np.random.default_rng(1))
        self.assertTrue((jit[:, 4:8] >= 0.0).all() and (jit[:, 4:8] <= 1.0).all())
        self.assertAlmostEqual(float(jit[0, 7]), 1.0 - float(jit[0, 4:7].max()), places=5)

        ds_u1, mod_u1 = u1.build_u1_configs(ROOT / 'configs/planb_pointpillar_012.yaml', Path('data/kitti_test'))
        self.assertEqual(ds_u1['DATA_PATH'], str(Path('data/kitti_test')))
        self.assertEqual(ds_u1['POINT_FEATURE_ENCODING']['used_feature_list'], u1.POINT_FEATURES_8)
        self.assertEqual(ds_u1['DATA_PROCESSOR'][-1]['VOXEL_SIZE'], [0.12, 0.12, 4.0])
        self.assertIn('Pedestrian:25', ds_u1['DATA_AUGMENTOR']['AUG_CONFIG_LIST'][0]['SAMPLE_GROUPS'])
        self.assertEqual(mod_u1['NAME'], 'PointPillar')

        ds_sec, mod_sec = sec.build_second_configs(ROOT / 'configs/second_pointpainting_float32.yaml', Path('data/painted_test'))
        self.assertEqual(ds_sec['DATA_PATH'], str(Path('data/painted_test')))
        self.assertEqual(ds_sec['POINT_FEATURE_ENCODING']['used_feature_list'], sec.POINT_FEATURES_8)
        self.assertEqual(mod_sec['NAME'], 'SECONDNet')

    def test_comparison_and_fusion_helpers(self):
        cmp_mod = load_tool('evaluate_pointpainting_comparison')
        fuse_mod = load_tool('evaluate_u1_val_fusion')

        u1_st = {'elapsed_hours': 18.85, 'latest': {'val': {'Car_3d_mod': 79.23, 'Car_bev_mod': 90.26, 'Ped_3d_mod': 49.56, 'Ped_bev_mod': 56.84, 'Cyc_3d_mod': 74.57, 'Cyc_bev_mod': 78.36, 'mAP_3d_mod': 67.79}}}
        u1_h = [{'peak_vram_mb': 1857.1, 'val': {'Ped_3d_mod': 51.86}}]
        sec_st = {'elapsed_hours': 11.43, 'latest': {'val': {'Car_3d_mod': 83.19, 'Car_bev_mod': 90.90, 'Ped_3d_mod': 47.72, 'Ped_bev_mod': 53.66, 'Cyc_3d_mod': 69.89, 'Cyc_bev_mod': 72.75, 'mAP_3d_mod': 66.94}}}
        sec_h = [{'peak_vram_mb': 2007.8, 'val': {'Ped_3d_mod': 49.02}}]
        lat = {'fp32': {'mean_ms': 71.71, 'p50_ms': 69.91}, 'amp_fp16': {'mean_ms': 52.68, 'p50_ms': 51.96}}
        payload = cmp_mod.build_comparison_payload(u1_st, u1_h, sec_st, sec_h, {'total_disk_mb': 859.12}, lat, lat)
        md = cmp_mod.render_comparison_markdown(payload, 859.12)
        self.assertIn('不能归结为三维主干差异', md)
        self.assertIn('67.79', md)

        th = fuse_mod.select_best_threshold_under_fp([(1.0, 825, 260), (1.2, 819, 234), (1.1, 818, 240)], max_fp=244)
        self.assertEqual(th, 1.2)
        self.assertEqual(fuse_mod.select_best_threshold_under_fp([(1.0, 800, 300)], max_fp=244, fallback=1.025), 1.025)

        s1 = {
            'planb_pure_val': {'Car_3d': 79.80, 'Car_bev': 90.45, 'Ped_3d': 46.69, 'Cyc_3d': 68.59, 'Cyc_bev': 70.14, 'mAP_3d': 65.02},
            'u1_pure_val': {'Car_3d': 79.21, 'Car_bev': 90.24, 'Ped_3d': 49.56, 'Cyc_3d': 74.57, 'Cyc_bev': 78.36, 'mAP_3d': 67.78},
            'planb_fused_car_cyc_val_w05_10': {'Car_3d': 81.65, 'Car_bev': 91.52, 'Cyc_3d': 77.32, 'Cyc_bev': 79.67},
            'u1_fused_car_cyc_val_w05_10': {'Car_3d': 81.07, 'Car_bev': 91.42, 'Cyc_3d': 80.81, 'Cyc_bev': 84.91},
            'u1_fused_car_cyc_val_tuned': {'Car_3d': 81.36, 'Car_bev': 91.53, 'Cyc_3d': 81.61, 'Cyc_bev': 85.66},
        }
        s2 = {'total_candidates': 6338, 'positive_regression_candidates': 1266, 'feature_dim': 176, 'planb_ref_total_candidates': 6847, 'planb_ref_positive_regression_candidates': 1240}
        grid = {'center_1.0_L1.0_W0.5': {'box_fit': 'center', 'blend': 1.0, 'L': 1.0, 'W': 0.5, 'val_th': 1.2, 'val': {'tp': 819, 'fp': 234, 'fn': 403, 'precision': 0.7778, 'recall': 0.6702, 'f1': 0.72, '3d_ap_r40_percent': 70.07}}}
        summ = fuse_mod.build_val_fusion_summary(s1, s2, {'camera_weight': 0.5, 'quality_weight': 0.7, 'depth_quality_shift': -0.6}, {}, {}, grid, 'center_1.0_L1.0_W0.5')
        fmd = fuse_mod.render_val_fusion_markdown(summ)
        self.assertIn('尚未经留出集验证', fmd)
        self.assertIn('77.32%', fmd)
        self.assertIn('77.68%', fmd)

    def test_cli_help_and_configs(self):
        scripts = [
            'prepare_pointpainting_labels.py',
            'train_pointpainting_u1.py',
            'train_pointpainting_second.py',
            'evaluate_pointpainting_comparison.py',
            'evaluate_u1_val_fusion.py',
        ]
        for s in scripts:
            proc = subprocess.run([sys.executable, str(ROOT / 'tools' / s), '--help'], capture_output=True, text=True, check=True)
            for forbidden in ('/' + 'mnt/', '/' + 'home/', 'One' + 'Drive', 'Song' + 'Transfer'):
                self.assertNotIn(forbidden, proc.stdout)
        for cfg_rel in (
            'configs/planb_pointpillar_012.yaml',
            'configs/u1_pointpainting_pp012.yaml',
            'configs/second_pointpainting_float32.yaml',
            'configs/u1_val_fusion_policy.yaml',
        ):
            data = yaml.safe_load((ROOT / cfg_rel).read_text(encoding='utf-8'))
            self.assertIsInstance(data, dict)


if __name__ == '__main__':
    unittest.main()

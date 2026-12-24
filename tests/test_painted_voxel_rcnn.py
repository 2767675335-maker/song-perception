"""CPU unit tests for Painted Voxel R-CNN config, trainer helpers, and Colab Pro notebook."""
import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PaintedVoxelRCNNUnitTests(unittest.TestCase):
    def test_config_structure(self):
        cfg_path = ROOT / 'configs/painted_voxel_rcnn_3class_u1.yaml'
        cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        self.assertEqual(cfg['CLASS_NAMES'], ['Car', 'Pedestrian', 'Cyclist'])
        self.assertEqual(cfg['MODEL']['NAME'], 'VoxelRCNN')
        self.assertEqual(cfg['MODEL']['ROI_HEAD']['NAME'], 'VoxelRCNNHead')
        self.assertTrue(cfg['MODEL']['ROI_HEAD']['CLASS_AGNOSTIC'])
        pool = cfg['MODEL']['ROI_HEAD']['ROI_GRID_POOL']
        self.assertEqual(pool['FEATURES_SOURCE'], ['x_conv2', 'x_conv3', 'x_conv4'])
        for src_name in pool['FEATURES_SOURCE']:
            layer_cfg = pool['POOL_LAYERS'][src_name]
            self.assertEqual(
                len(layer_cfg['MLPS']),
                len(layer_cfg['QUERY_RANGES']),
                f'{src_name} MLPS vs QUERY_RANGES mismatch',
            )
            for mlp in layer_cfg['MLPS']:
                self.assertEqual(len(mlp), 2, f'{src_name} NeighborVoxelSAModuleMSG expects [in_mid, out] 2-int spec before backbone channel prepend')

        feats = cfg['DATA_CONFIG']['POINT_FEATURE_ENCODING']['used_feature_list']
        self.assertEqual(feats, ['x', 'y', 'z', 'intensity', 'is_car', 'is_ped', 'is_cyc', 'is_bg'])
        self.assertFalse(cfg['OPTIMIZATION']['USE_AMP'])

    def test_pv_rcnn_config_structure(self):
        cfg_path = ROOT / 'configs/painted_pv_rcnn_3class_u1.yaml'
        cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        self.assertEqual(cfg['CLASS_NAMES'], ['Car', 'Pedestrian', 'Cyclist'])
        self.assertEqual(cfg['MODEL']['NAME'], 'PVRCNN')
        self.assertEqual(cfg['MODEL']['PFE']['NAME'], 'VoxelSetAbstraction')
        self.assertEqual(cfg['MODEL']['PFE']['NUM_KEYPOINTS'], 2048)
        self.assertEqual(cfg['MODEL']['ROI_HEAD']['NAME'], 'PVRCNNHead')
        self.assertTrue(cfg['MODEL']['ROI_HEAD']['CLASS_AGNOSTIC'])
        feats = cfg['DATA_CONFIG']['POINT_FEATURE_ENCODING']['used_feature_list']
        self.assertEqual(feats, ['x', 'y', 'z', 'intensity', 'is_car', 'is_ped', 'is_cyc', 'is_bg'])
        self.assertFalse(cfg['OPTIMIZATION']['USE_AMP'])
        mod = load_tool('train_painted_voxel_rcnn')
        ds_cfg, model_cfg, _ = mod.load_voxel_rcnn_configs(cfg_path, Path('data/kitti_colab'))
        self.assertEqual(model_cfg['NAME'], 'PVRCNN')
        self.assertEqual(ds_cfg['DATA_PATH'], str(Path('data/kitti_colab')))

    def test_parta2_free_config_structure(self):
        cfg_path = ROOT / 'configs/painted_parta2_free_3class_u1.yaml'
        cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        self.assertEqual(cfg['CLASS_NAMES'], ['Car', 'Pedestrian', 'Cyclist'])
        self.assertEqual(cfg['MODEL']['NAME'], 'PartA2Net')
        self.assertEqual(cfg['MODEL']['BACKBONE_3D']['NAME'], 'UNetV2')
        self.assertFalse(cfg['MODEL']['BACKBONE_3D']['RETURN_ENCODED_TENSOR'])
        self.assertNotIn('DENSE_HEAD', cfg['MODEL'])
        self.assertEqual(cfg['MODEL']['POINT_HEAD']['NAME'], 'PointIntraPartOffsetHead')
        self.assertEqual(cfg['MODEL']['POINT_HEAD']['TARGET_CONFIG']['BOX_CODER'], 'PointResidualCoder')
        self.assertEqual(cfg['MODEL']['POINT_HEAD']['LOSS_CONFIG']['LOSS_REG'], 'WeightedSmoothL1Loss')
        self.assertEqual(cfg['MODEL']['ROI_HEAD']['NAME'], 'PartA2FCHead')
        self.assertTrue(cfg['MODEL']['ROI_HEAD']['CLASS_AGNOSTIC'])
        self.assertEqual(cfg['MODEL']['ROI_HEAD']['ROI_AWARE_POOL']['POOL_SIZE'], 7)
        gt_aug = cfg['DATA_CONFIG']['DATA_AUGMENTOR']['AUG_CONFIG_LIST'][0]
        self.assertIn('Pedestrian:35', gt_aug['SAMPLE_GROUPS'])
        self.assertIn('Pedestrian:3', gt_aug['PREPARE']['filter_by_min_points'])
        feats = cfg['DATA_CONFIG']['POINT_FEATURE_ENCODING']['used_feature_list']
        self.assertEqual(feats, ['x', 'y', 'z', 'intensity', 'is_car', 'is_ped', 'is_cyc', 'is_bg'])
        self.assertFalse(cfg['OPTIMIZATION']['USE_AMP'])
        mod = load_tool('train_painted_voxel_rcnn')
        ds_cfg, model_cfg, _ = mod.load_voxel_rcnn_configs(cfg_path, Path('data/kitti_colab'))
        self.assertEqual(model_cfg['NAME'], 'PartA2Net')
        self.assertEqual(ds_cfg['DATA_PATH'], str(Path('data/kitti_colab')))

    def test_loader_and_mirror_helpers(self):
        mod = load_tool('train_painted_voxel_rcnn')
        ds_cfg, model_cfg, opt_cfg = mod.load_voxel_rcnn_configs(
            ROOT / 'configs/painted_voxel_rcnn_3class_u1.yaml', Path('data/kitti_colab')
        )
        self.assertEqual(ds_cfg['DATA_PATH'], str(Path('data/kitti_colab')))
        self.assertEqual(model_cfg['NAME'], 'VoxelRCNN')
        self.assertEqual(opt_cfg['NUM_EPOCHS'], 80)
        self.assertEqual(mod.parse_milestones('20, 40,60,80'), {20, 40, 60, 80})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / 'out'
            mirror_dir = tmp_path / 'mirror'
            (out_dir / 'ckpt').mkdir(parents=True)
            ckpt_file = out_dir / 'ckpt/latest.pth'
            ckpt_file.write_bytes(b'dummy-ckpt-bytes')
            hist_file = out_dir / 'metrics_history.json'
            hist_file.write_text('[{"epoch": 1}]\n', encoding='utf-8')

            dst = mod.sync_file_to_mirror(ckpt_file, out_dir, mirror_dir)
            self.assertTrue(dst is not None and dst.is_file())
            mod.sync_file_to_mirror(hist_file, out_dir, mirror_dir)

            ckpt_file.unlink()
            hist_file.unlink()
            restored = mod.restore_from_mirror_if_needed(out_dir, mirror_dir)
            self.assertEqual(restored, ckpt_file)
            self.assertEqual(ckpt_file.read_bytes(), b'dummy-ckpt-bytes')
            self.assertEqual(json.loads(hist_file.read_text(encoding='utf-8')), [{'epoch': 1}])

    def test_cli_help_and_notebook_valid(self):
        for script in ('train_painted_voxel_rcnn.py', 'rebuild_kitti_gt_database.py'):
            proc = subprocess.run(
                [sys.executable, str(ROOT / 'tools' / script), '--help'],
                capture_output=True,
                text=True,
                check=True,
            )
            for forbidden in ('/' + 'mnt/', '/' + 'home/', 'One' + 'Drive', 'Song' + 'Transfer'):
                self.assertNotIn(forbidden, proc.stdout)

        for nb_rel in (
            'colab/train_painted_voxel_rcnn_colab_pro.ipynb',
            'colab/train_painted_parta2_free_colab.ipynb',
        ):
            nb_path = ROOT / nb_rel
            nb = json.loads(nb_path.read_text(encoding='utf-8'))
            self.assertEqual(nb.get('nbformat'), 4)
            self.assertGreaterEqual(len(nb.get('cells', [])), 5)
            for cell in nb['cells']:
                src = ''.join(cell.get('source', []))
                self.assertTrue(src.strip())
                if cell.get('cell_type') == 'code':
                    if src.lstrip().startswith('%%bash'):
                        continue
                    py_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(('!', '%'))]
                    ast.parse('\n'.join(py_lines))

    def test_rotate_iou_cpu_without_numba_cuda(self):
        import numpy as np
        riou_path = ROOT / 'external/OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/rotate_iou.py'
        self.assertNotIn('from numba import cuda', riou_path.read_text(encoding='utf-8'))
        spec = importlib.util.spec_from_file_location('kitti_rotate_iou_cpu', riou_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        boxes = np.array([
            [0.0, 0.0, 2.0, 4.0, 0.0],
            [0.0, 0.0, 2.0, 4.0, np.pi / 4.0],
            [50.0, 50.0, 2.0, 4.0, 0.0],
        ], dtype=np.float32)
        iou = mod.rotate_iou_gpu_eval(boxes, boxes, criterion=-1)
        self.assertEqual(iou.shape, (3, 3))
        self.assertAlmostEqual(float(iou[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(iou[1, 1]), 1.0, places=5)
        self.assertAlmostEqual(float(iou[0, 2]), 0.0, places=5)
        self.assertGreater(float(iou[0, 1]), 0.4)
        self.assertLess(float(iou[0, 1]), 0.8)


if __name__ == '__main__':
    unittest.main()

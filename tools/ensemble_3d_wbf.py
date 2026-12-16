#!/usr/bin/env python3
"""Per-class 3D Weighted Boxes Fusion (WBF) ensemble for KITTI Val/Train proposals.

Combines multiple 3D detectors (e.g. Painted Voxel R-CNN + Flip TTA + U1 PointPillars)
in LiDAR coordinates using rotated BEV IoU clustering, hemisphere-aligned circular yaw
averaging, and full KITTI camera geometry recomputation.

Strictly Val-only (1,218 frames) + 880 train proposals; zero Holdout access.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / 'tools'
OPENPCDET_DIR = ROOT / 'external/OpenPCDet'
for _p in (ROOT, TOOLS_DIR, OPENPCDET_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CLASSES = ('Car', 'Pedestrian', 'Cyclist')
DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'
DEFAULT_VRCNN_DIR = ROOT / 'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/val_fusion_yolov8s_1024'
DEFAULT_U1_DIR = ROOT / 'outputs/three_class/upgrade_v2/u1_val_fusion_yolov8s_1024'
DEFAULT_PLANB_VAL = ROOT / 'outputs/three_class/planb_pillar012_3d/val_joint_0.01.pkl'
DEFAULT_VAL_CAM = ROOT / 'outputs/three_class/camera_corroboration_yolov8s_1024/val.json'
DEFAULT_TR_CAM = ROOT / 'outputs/three_class/planb_fusion_yolov8s_1024/train_camera.json'
DEFAULT_YOLO_W = ROOT / 'outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt'

DEFAULT_CLASS_IOU_THRESH = {
    'Car': 0.55,
    'Pedestrian': 0.30,
    'Cyclist': 0.40,
}
DEFAULT_2WAY_WEIGHTS = {
    'Car': [0.80, 0.20],
    'Pedestrian': [0.58, 0.42],
    'Cyclist': [0.65, 0.35],
}


def wrap_angle_pi(angle: float) -> float:
    """Wrap angle into (-pi, pi]."""
    wrapped = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped == -math.pi else wrapped


def align_and_average_yaw(yaws: np.ndarray, weights: np.ndarray, ref_yaw: float) -> float:
    """Compute weighted circular mean yaw aligned mod pi, snapped to ref_yaw's hemisphere."""
    total_w = float(np.sum(weights))
    if len(yaws) == 0 or total_w <= 0.0:
        return wrap_angle_pi(ref_yaw)
    diffs = (yaws - float(ref_yaw) + math.pi) % (2.0 * math.pi) - math.pi
    aligned = np.where(np.abs(diffs) > (0.5 * math.pi), yaws + math.pi, yaws)
    sin_sum = float(np.sum(weights * np.sin(aligned)))
    cos_sum = float(np.sum(weights * np.cos(aligned)))
    if sin_sum == 0.0 and cos_sum == 0.0:
        mean_yaw = float(ref_yaw)
    else:
        mean_yaw = math.atan2(sin_sum, cos_sum)
    if math.cos(mean_yaw - float(ref_yaw)) < 0.0:
        mean_yaw += math.pi
    return wrap_angle_pi(mean_yaw)


_ROTATE_IOU_FN = None
_WBF_CLUSTER_FN = None


def _load_rotate_iou_mod():
    """Load CPU rotate_iou module directly without triggering pcdet/__init__."""
    import importlib.util

    mod_path = OPENPCDET_DIR / 'pcdet/datasets/kitti/kitti_object_eval_python/rotate_iou.py'
    spec = importlib.util.spec_from_file_location('_song_kitti_rotate_iou', mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Unable to load rotate_iou from {mod_path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_rotate_iou_fn():
    return _load_rotate_iou_mod().rotate_iou_gpu_eval


def _get_wbf_cluster_fn():
    """Compile and cache the single-threaded Numba WBF clustering kernel."""
    global _WBF_CLUSTER_FN
    if _WBF_CLUSTER_FN is not None:
        return _WBF_CLUSTER_FN

    import numba

    riou_mod = _load_rotate_iou_mod()
    dev_rotate_iou = riou_mod.devRotateIoUEval

    @numba.njit(inline='always')
    def _wrap_pi(angle):
        w = (angle + math.pi) % (2.0 * math.pi) - math.pi
        return math.pi if w == -math.pi else w

    @numba.njit
    def _wbf_cluster_njit(cand_boxes, cand_ws, cand_sc, cand_midx, num_models, iou_thresh):
        n_cand = cand_boxes.shape[0]
        centers = np.empty((n_cand, 7), dtype=np.float64)
        radii = np.empty(n_cand, dtype=np.float64)
        sum_w = np.empty(n_cand, dtype=np.float64)
        sum_geom = np.empty((n_cand, 6), dtype=np.float64)
        sum_sin = np.empty(n_cand, dtype=np.float64)
        sum_cos = np.empty(n_cand, dtype=np.float64)
        ref_yaws = np.empty(n_cand, dtype=np.float64)
        model_best = np.full((n_cand, num_models), -1.0, dtype=np.float64)
        rb_cand = np.empty(5, dtype=np.float32)
        rb_cl = np.empty(5, dtype=np.float32)

        n_cl = 0
        for ci in range(n_cand):
            bx = cand_boxes[ci, 0]
            by = cand_boxes[ci, 1]
            bz = cand_boxes[ci, 2]
            bdx = cand_boxes[ci, 3]
            bdy = cand_boxes[ci, 4]
            bdz = cand_boxes[ci, 5]
            byaw = cand_boxes[ci, 6]
            ws = cand_ws[ci]
            sc = cand_sc[ci]
            m_idx = cand_midx[ci]
            br = 0.5 * math.hypot(bdx, bdy)

            rb_cand[0] = np.float32(bx)
            rb_cand[1] = np.float32(by)
            rb_cand[2] = np.float32(bdx)
            rb_cand[3] = np.float32(bdy)
            rb_cand[4] = np.float32(-byaw)

            matched_idx = -1
            best_iou = iou_thresh - 1e-9
            for j in range(n_cl):
                if abs(bz - centers[j, 2]) > 0.5 * (bdz + centers[j, 5]):
                    continue
                dx_c = bx - centers[j, 0]
                dy_c = by - centers[j, 1]
                r_sum = br + radii[j]
                if dx_c * dx_c + dy_c * dy_c > r_sum * r_sum + 1e-4:
                    continue
                rb_cl[0] = np.float32(centers[j, 0])
                rb_cl[1] = np.float32(centers[j, 1])
                rb_cl[2] = np.float32(centers[j, 3])
                rb_cl[3] = np.float32(centers[j, 4])
                rb_cl[4] = np.float32(-centers[j, 6])
                iou = float(dev_rotate_iou(rb_cand, rb_cl, -1))
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    matched_idx = j

            if matched_idx < 0:
                centers[n_cl, 0] = bx
                centers[n_cl, 1] = by
                centers[n_cl, 2] = bz
                centers[n_cl, 3] = bdx
                centers[n_cl, 4] = bdy
                centers[n_cl, 5] = bdz
                centers[n_cl, 6] = byaw
                radii[n_cl] = br
                sum_w[n_cl] = ws
                for k in range(6):
                    sum_geom[n_cl, k] = ws * cand_boxes[ci, k]
                sum_sin[n_cl] = ws * math.sin(byaw)
                sum_cos[n_cl] = ws * math.cos(byaw)
                ref_yaws[n_cl] = byaw
                model_best[n_cl, m_idx] = sc
                n_cl += 1
            else:
                if sc > model_best[matched_idx, m_idx]:
                    model_best[matched_idx, m_idx] = sc
                new_w = sum_w[matched_idx] + ws
                sum_w[matched_idx] = new_w
                if new_w > 0.0:
                    inv_w = 1.0 / new_w
                    for k in range(6):
                        sg = sum_geom[matched_idx, k] + ws * cand_boxes[ci, k]
                        sum_geom[matched_idx, k] = sg
                        centers[matched_idx, k] = sg * inv_w
                ryaw = ref_yaws[matched_idx]
                diff = (byaw - ryaw + math.pi) % (2.0 * math.pi) - math.pi
                aligned = byaw + math.pi if abs(diff) > 0.5 * math.pi else byaw
                ss = sum_sin[matched_idx] + ws * math.sin(aligned)
                scos = sum_cos[matched_idx] + ws * math.cos(aligned)
                sum_sin[matched_idx] = ss
                sum_cos[matched_idx] = scos
                if ss == 0.0 and scos == 0.0:
                    mean_yaw = ryaw
                else:
                    mean_yaw = math.atan2(ss, scos)
                if math.cos(mean_yaw - ryaw) < 0.0:
                    mean_yaw += math.pi
                centers[matched_idx, 6] = _wrap_pi(mean_yaw)
                radii[matched_idx] = 0.5 * math.hypot(centers[matched_idx, 3], centers[matched_idx, 4])

        return centers[:n_cl], model_best[:n_cl]

    _WBF_CLUSTER_FN = _wbf_cluster_njit
    return _WBF_CLUSTER_FN


def rotated_bev_iou_lidar(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Exact rotated BEV IoU for LiDAR boxes [x, y, z, dx, dy, dz, yaw] via CPU rotate_iou."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    global _ROTATE_IOU_FN
    if _ROTATE_IOU_FN is None:
        _ROTATE_IOU_FN = _load_rotate_iou_fn()

    rb_a = np.ascontiguousarray(boxes_a[:, [0, 1, 3, 4, 6]], dtype=np.float32).copy()
    rb_b = np.ascontiguousarray(boxes_b[:, [0, 1, 3, 4, 6]], dtype=np.float32).copy()
    # rotate_iou expects clockwise angles whereas OpenPCDet boxes_lidar uses CCW yaw.
    rb_a[:, 4] *= -1.0
    rb_b[:, 4] *= -1.0
    return _ROTATE_IOU_FN(rb_a, rb_b, -1)


def wbf_class_boxes(
    model_boxes: list[np.ndarray],
    model_scores: list[np.ndarray],
    model_weights: list[float],
    iou_thresh: float,
    skip_box_thr: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse 3D boxes for a single class across M models via 3D Weighted Boxes Fusion.

    Each cluster's score uses Solovyev WBF scaling:
        sum(w_m * max_score_m for m present in cluster) / sum(model_weights),
    capping each source model to at most its top box score inside a cluster.
    """
    num_models = len(model_boxes)
    if len(model_scores) != num_models or len(model_weights) != num_models:
        raise ValueError('Mismatched model list lengths in wbf_class_boxes')
    w_arr = np.asarray(model_weights, dtype=np.float64)
    w_sum = float(w_arr.sum())
    if w_sum <= 0.0:
        raise ValueError(f'Sum of model weights must be positive, got {w_sum}')

    candidates = []
    for m_idx, (boxes, scores) in enumerate(zip(model_boxes, model_scores)):
        w_m = float(w_arr[m_idx])
        if len(boxes) == 0 or w_m <= 0.0:
            continue
        for box, sc in zip(boxes, scores):
            sc_f = float(sc)
            if sc_f < skip_box_thr:
                continue
            candidates.append((w_m * sc_f, sc_f, m_idx, np.asarray(box, dtype=np.float64)))

    if not candidates:
        return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    candidates.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)

    n_cand = len(candidates)
    cand_boxes = np.asarray([c[3] for c in candidates], dtype=np.float64)
    cand_ws = np.asarray([c[0] for c in candidates], dtype=np.float64)
    cand_sc = np.asarray([c[1] for c in candidates], dtype=np.float64)
    cand_midx = np.asarray([c[2] for c in candidates], dtype=np.int64)

    centers, model_best = _get_wbf_cluster_fn()(
        cand_boxes, cand_ws, cand_sc, cand_midx, num_models, float(iou_thresh)
    )
    out_boxes = centers.astype(np.float32)
    valid_m = model_best >= 0.0
    out_scores = ((np.where(valid_m, model_best, 0.0) @ w_arr) / w_sum).astype(np.float32)
    order = np.argsort(-out_scores, kind='mergesort')
    return out_boxes[order], out_scores[order]


def empty_kitti_prediction(frame_id: str) -> dict:
    """Return an empty OpenPCDet KITTI prediction dictionary."""
    return {
        'name': np.zeros((0,), dtype='<U10'),
        'truncated': np.zeros((0,), dtype=np.float64),
        'occluded': np.zeros((0,), dtype=np.float64),
        'alpha': np.zeros((0,), dtype=np.float64),
        'bbox': np.zeros((0, 4), dtype=np.float64),
        'dimensions': np.zeros((0, 3), dtype=np.float64),
        'location': np.zeros((0, 3), dtype=np.float64),
        'rotation_y': np.zeros((0,), dtype=np.float64),
        'score': np.zeros((0,), dtype=np.float64),
        'boxes_lidar': np.zeros((0, 7), dtype=np.float32),
        'frame_id': frame_id,
    }


def wbf_3d_frame(
    frame_id: str,
    model_rows: list[dict],
    class_weights: dict[str, list[float]],
    class_iou_thresh: dict[str, float],
    calib,
    image_shape: np.ndarray | tuple[int, int],
    skip_box_thr: float = 0.0,
    max_boxes: int = 500,
    pedestrian_only: bool = False,
) -> dict:
    """Fuse one KITTI frame across multiple models and recompute 2D/camera geometry."""
    from pcdet.utils import box_utils

    names_list, boxes_list, scores_list = [], [], []
    active_classes = ('Pedestrian',) if pedestrian_only else CLASSES
    for cls_name in active_classes:
        m_boxes, m_scores = [], []
        for row in model_rows:
            if row['frame_id'] != frame_id:
                raise ValueError(f"Frame mismatch: expected {frame_id}, got {row['frame_id']}")
            mask = np.asarray(row['name']) == cls_name
            m_boxes.append(np.asarray(row['boxes_lidar'][mask], dtype=np.float32))
            m_scores.append(np.asarray(row['score'][mask], dtype=np.float32))
        fb, fs = wbf_class_boxes(
            m_boxes,
            m_scores,
            class_weights[cls_name],
            float(class_iou_thresh[cls_name]),
            skip_box_thr=skip_box_thr,
        )
        if len(fb):
            names_list.append(np.full((len(fb),), cls_name, dtype='<U10'))
            boxes_list.append(fb)
            scores_list.append(fs)

    if not boxes_list:
        return empty_kitti_prediction(frame_id)

    all_names = np.concatenate(names_list, axis=0)
    all_boxes = np.concatenate(boxes_list, axis=0).astype(np.float32)
    all_scores = np.concatenate(scores_list, axis=0).astype(np.float64)

    order = np.argsort(-all_scores, kind='mergesort')[:max_boxes]
    all_names = all_names[order]
    all_boxes = all_boxes[order]
    all_scores = all_scores[order]

    cam = box_utils.boxes3d_lidar_to_kitti_camera(all_boxes.copy(), calib)
    bbox = box_utils.boxes3d_kitti_camera_to_imageboxes(cam, calib, image_shape=image_shape)
    alpha = -np.arctan2(-all_boxes[:, 1], all_boxes[:, 0]) + cam[:, 6]
    n = len(all_boxes)

    return {
        'name': all_names,
        'truncated': np.zeros((n,), dtype=np.float64),
        'occluded': np.zeros((n,), dtype=np.float64),
        'alpha': alpha.astype(np.float64),
        'bbox': bbox.astype(np.float64),
        'dimensions': cam[:, 3:6].astype(np.float64),
        'location': cam[:, :3].astype(np.float64),
        'rotation_y': cam[:, 6].astype(np.float64),
        'score': all_scores,
        'boxes_lidar': all_boxes,
        'frame_id': frame_id,
    }


def fuse_split_predictions(
    model_row_lists: list[list[dict]],
    class_weights: dict[str, list[float]],
    class_iou_thresh: dict[str, float],
    data_root: Path = DEFAULT_DATA,
    infos_by_id: dict | None = None,
    pedestrian_only: bool = False,
) -> list[dict]:
    """Fuse a list of aligned prediction sequences across frames."""
    from pcdet.utils import calibration_kitti

    if not model_row_lists:
        raise ValueError('At least one model prediction list is required')
    n_frames = len(model_row_lists[0])
    if any(len(rows) != n_frames for rows in model_row_lists):
        raise ValueError('All model prediction lists must have identical frame counts')

    fused = []
    for idx in range(n_frames):
        per_model = [rows[idx] for rows in model_row_lists]
        fid = per_model[0]['frame_id']
        calib = calibration_kitti.Calibration(data_root / 'training/calib' / f'{fid}.txt')
        if infos_by_id is not None and fid in infos_by_id:
            image_shape = infos_by_id[fid]['image']['image_shape']
        else:
            image_shape = np.array([375, 1242], dtype=np.int32)
        fused.append(
            wbf_3d_frame(
                fid,
                per_model,
                class_weights,
                class_iou_thresh,
                calib,
                image_shape,
                pedestrian_only=pedestrian_only,
            )
        )
    return fused


def eval_kitti_val(infos: list[dict], rows: list[dict], cam: dict | None = None, weights: dict | None = None) -> dict:
    """Evaluate 3-class KITTI Moderate 3D/BEV AP_R40 on Val predictions."""
    from audit_perception_precision import camera_overlap
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval

    gt = [copy.deepcopy(inf['annos']) for inf in infos]
    det = rows
    if cam is not None and weights:
        det = []
        for r in rows:
            ev = camera_overlap(r['bbox'], r['name'], cam[r['frame_id']], score_weighted=True)
            sc = r['score'].astype(np.float64).copy()
            for i, cn in enumerate(r['name']):
                if cn in weights:
                    sc[i] += float(weights[cn]) * float(ev[i])
            r2 = dict(r)
            r2['score'] = sc
            det.append(r2)
    _, rd = kitti_eval.get_official_eval_result(gt, det, list(CLASSES))
    out = {
        k: round(float(rd.get(src, 0.0)), 4)
        for k, src in (
            ('Car_3d', 'Car_3d/moderate_R40'),
            ('Car_bev', 'Car_bev/moderate_R40'),
            ('Ped_3d', 'Pedestrian_3d/moderate_R40'),
            ('Ped_bev', 'Pedestrian_bev/moderate_R40'),
            ('Cyc_3d', 'Cyclist_3d/moderate_R40'),
            ('Cyc_bev', 'Cyclist_bev/moderate_R40'),
        )
    }
    out['mAP_3d'] = round((out['Car_3d'] + out['Ped_3d'] + out['Cyc_3d']) / 3.0, 4)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--model-dirs',
        nargs='+',
        type=Path,
        default=[DEFAULT_VRCNN_DIR, DEFAULT_U1_DIR],
        help='Ordered model output dirs containing val_joint_0.01.pkl, val_per_class_ped_0.20.pkl, train_proposals.pkl',
    )
    ap.add_argument(
        '--out-dir',
        type=Path,
        default=ROOT / 'outputs/three_class/upgrade_v2/ensemble_vrcnn_u1_yolov8s_1024',
    )
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--val-cam', type=Path, default=DEFAULT_VAL_CAM)
    ap.add_argument('--train-cam', type=Path, default=DEFAULT_TR_CAM)
    ap.add_argument('--yolo-weights', type=Path, default=DEFAULT_YOLO_W)
    ap.add_argument('--camera-imgsz', type=int, default=1024)
    ap.add_argument('--camera-ensemble', action='store_true')
    ap.add_argument('--planb-val', type=Path, default=DEFAULT_PLANB_VAL)
    ap.add_argument(
        '--weights-json',
        type=str,
        default=json.dumps(DEFAULT_2WAY_WEIGHTS),
        help='JSON mapping Car/Pedestrian/Cyclist -> list of per-model weights matching --model-dirs',
    )
    ap.add_argument(
        '--iou-json',
        type=str,
        default=json.dumps(DEFAULT_CLASS_IOU_THRESH),
        help='JSON mapping Car/Pedestrian/Cyclist -> rotated BEV IoU WBF clustering threshold',
    )
    ap.add_argument(
        '--wbf-config',
        type=Path,
        default=None,
        help='Optional JSON file with class_weights and class_iou_thresh (overrides --weights-json/--iou-json)',
    )
    ap.add_argument(
        '--stage',
        choices=('wbf-export', 's1-only', 'train-refiner', 'eval-val', 'all'),
        default='all',
    )
    return ap.parse_args(argv)


def _resolve_wbf_params(args: argparse.Namespace) -> tuple[dict[str, list[float]], dict[str, float]]:
    if args.wbf_config is not None:
        cfg_data = json.loads(args.wbf_config.read_text(encoding='utf-8'))
        return (
            cfg_data.get('class_weights', json.loads(args.weights_json)),
            cfg_data.get('class_iou_thresh', json.loads(args.iou_json)),
        )
    return json.loads(args.weights_json), json.loads(args.iou_json)


def evaluate_s1_car_cyc(
    args: argparse.Namespace,
    val_infos: list[dict],
    val_base: list[dict],
    class_weights: dict[str, list[float]] | None = None,
    class_iou: dict[str, float] | None = None,
) -> dict:
    """Evaluate Car/Cyclist camera corroboration on Val proposals and write s1_car_cyc.json."""
    planb_base = pickle.loads(args.planb_val.read_bytes())
    val_cam = json.loads(args.val_cam.read_text(encoding='utf-8'))['frames']
    best_w = {
        c: max(
            (eval_kitti_val(val_infos, val_base, val_cam, {c: w})[k], w)
            for w in (0.0, 0.25, 0.5, 0.75, 1.0)
        )[1]
        for c, k in (('Car', 'Car_3d'), ('Cyclist', 'Cyc_3d'))
    }
    res = {
        'scope': 'Val-ONLY (1218 frames). Holdout NOT accessed.',
        'ensemble_config': {
            'model_dirs': [str(d) for d in args.model_dirs],
            'class_weights': class_weights,
            'class_iou_thresh': class_iou,
        },
        'planb_pure_val': eval_kitti_val(val_infos, planb_base),
        'u1_pure_val': eval_kitti_val(val_infos, val_base),
        'planb_fused_car_cyc_val_w05_10': eval_kitti_val(
            val_infos, planb_base, val_cam, {'Car': 0.5, 'Cyclist': 1.0}
        ),
        'u1_fused_car_cyc_val_w05_10': eval_kitti_val(
            val_infos, val_base, val_cam, {'Car': 0.5, 'Cyclist': 1.0}
        ),
        'u1_fused_car_cyc_val_tuned_weights': best_w,
        'u1_fused_car_cyc_val_tuned': eval_kitti_val(val_infos, val_base, val_cam, best_w),
    }
    (args.out_dir / 's1_car_cyc.json').write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
    print('[WBF EXPORT S1 DONE]', json.dumps(res['u1_pure_val']), flush=True)
    return res


def run_wbf_export(args: argparse.Namespace):
    """Run WBF on Val (1,218) + Train (880) predictions and save s1_car_cyc.json."""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    class_weights, class_iou = _resolve_wbf_params(args)
    for cls_name in CLASSES:
        if len(class_weights[cls_name]) != len(args.model_dirs):
            raise ValueError(f'Weight length mismatch for {cls_name}: {class_weights[cls_name]} vs {len(args.model_dirs)}')

    val_infos = pickle.loads((args.data_root / 'kitti_infos_val.pkl').read_bytes())
    val_info_map = {inf['point_cloud']['lidar_idx']: inf for inf in val_infos}
    tr_infos = pickle.loads((args.data_root / 'kitti_infos_train.pkl').read_bytes())
    tr_info_map = {inf['point_cloud']['lidar_idx']: inf for inf in tr_infos}

    val_joint_lists = [pickle.loads((d / 'val_joint_0.01.pkl').read_bytes()) for d in args.model_dirs]
    val_alt_lists = [pickle.loads((d / 'val_per_class_ped_0.20.pkl').read_bytes()) for d in args.model_dirs]
    tr_lists = [pickle.loads((d / 'train_proposals.pkl').read_bytes()) for d in args.model_dirs]

    val_base = fuse_split_predictions(val_joint_lists, class_weights, class_iou, args.data_root, val_info_map)
    val_alt = fuse_split_predictions(val_alt_lists, class_weights, class_iou, args.data_root, val_info_map)
    tr_fused = fuse_split_predictions(
        tr_lists, class_weights, class_iou, args.data_root, tr_info_map, pedestrian_only=True
    )

    (args.out_dir / 'val_joint_0.01.pkl').write_bytes(pickle.dumps(val_base, protocol=pickle.HIGHEST_PROTOCOL))
    (args.out_dir / 'val_per_class_ped_0.20.pkl').write_bytes(pickle.dumps(val_alt, protocol=pickle.HIGHEST_PROTOCOL))
    (args.out_dir / 'train_proposals.pkl').write_bytes(pickle.dumps(tr_fused, protocol=pickle.HIGHEST_PROTOCOL))
    evaluate_s1_car_cyc(args, val_infos, val_base, class_weights, class_iou)


def main(argv: list[str] | None = None):
    from evaluate_u1_val_fusion import run_stage_eval_val, run_stage_train_refiner

    args = parse_args(argv)
    if args.stage in ('wbf-export', 'all'):
        run_wbf_export(args)
    elif args.stage == 's1-only':
        val_infos = pickle.loads((args.data_root / 'kitti_infos_val.pkl').read_bytes())
        val_base = pickle.loads((args.out_dir / 'val_joint_0.01.pkl').read_bytes())
        wbf_cfg = args.out_dir / 'wbf_config.json'
        if wbf_cfg.is_file() and args.wbf_config is None:
            args.wbf_config = wbf_cfg
        class_weights, class_iou = _resolve_wbf_params(args)
        evaluate_s1_car_cyc(args, val_infos, val_base, class_weights, class_iou)
    if args.stage in ('train-refiner', 'all'):
        run_stage_train_refiner(args)
    if args.stage in ('eval-val', 'all'):
        run_stage_eval_val(args)


if __name__ == '__main__':
    main()

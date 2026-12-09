#!/usr/bin/env python3
"""Two-step cross-modal fusion with Plan B (0.12 m scratch80 PointPillars):
  Stage 0: Collect fresh val/holdout NMS proposals & 880 train_proposals.pkl from Plan B (+ RTX 3050 latency).
  Step 1:  Plan B + old YOLOv8n@768 — retrain refiner & robust box-center fit from scratch (val-only selection, single holdout eval).
  Step 2:  Plan B + new YOLOv8s@1024 — retrain refiner & robust box-center fit from scratch (val-only selection, single holdout eval).
All outputs are isolated under outputs/three_class/planb_*; never touches baseline files."""
import hashlib
from itertools import product
import json
from pathlib import Path
import pickle
import sys
import time

import cv2
import numba
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path('/home/song/songui').resolve()
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'external/OpenPCDet'))

DATA = ROOT / 'data/processed/kitti_three_class_seed666'
CLASSES = ('Car', 'Pedestrian', 'Cyclist')
PED = 'Pedestrian'
PED_ID = CLASSES.index(PED)

B_CFG = ROOT / 'external/OpenPCDet/tools/cfgs/custom_models/song_pointpillar_pillar012_b.yaml'
B_CKPT = ROOT / 'external/OpenPCDet/output/custom_models/song_pointpillar_pillar012_b/scratch80_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth'

B_3D_DIR = ROOT / 'outputs/three_class/planb_pillar012_3d'
YOLO_N_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolov8n_3class_drive_seed666/weights/best.pt'
YOLO_S_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt'
CAM_N_SRC = ROOT / 'outputs/three_class/camera_corroboration'
CAM_S_SRC = ROOT / 'outputs/three_class/camera_corroboration_yolov8s_1024'

NMS_BASELINE = 'joint_0.01'
NMS_RULES = {NMS_BASELINE: None, **{f'per_class_ped_{v:.2f}': v for v in (.01, .05, .10, .20)}}
DEPTH_SHIFTS = tuple(round(v, 2) for v in np.arange(-.60, .61, .15))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def stage0_planb_3d_proposals():
    """Collect fresh val/holdout NMS proposals, 880 train_proposals.pkl, and RTX 3050 0.12 m GPU latency."""
    B_3D_DIR.mkdir(parents=True, exist_ok=True)
    done_marker = B_3D_DIR / 'stage0_manifest.json'
    if done_marker.is_file():
        print(f'[skip] Stage 0 already complete: {done_marker}', flush=True)
        return json.loads(done_marker.read_text())

    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import create_logger
    from evaluate_three_class_nms import select_boxes

    print('=== [Stage 0] Loading Plan B (0.12 m) PointPillars on CUDA ===', flush=True)
    logger = create_logger()
    datasets = {}
    cfg = None
    for split in ('val', 'holdout', 'train'):
        cfg = cfg_from_yaml_file(str(B_CFG), EasyDict())
        cfg.DATA_CONFIG.DATA_SPLIT.test = split
        cfg.DATA_CONFIG.INFO_PATH.test = [f'kitti_infos_{split}.pkl']
        datasets[split] = KittiDataset(dataset_cfg=cfg.DATA_CONFIG, class_names=list(CLASSES),
                                       root_path=DATA, training=False, logger=logger)

    model = build_network(model_cfg=cfg.MODEL, num_class=len(CLASSES), dataset=datasets['val'])
    model.load_params_from_file(filename=str(B_CKPT), logger=logger, to_cpu=False)
    model.cuda().eval()
    post_cfg = model.model_cfg.POST_PROCESSING

    def forward_cpu_preds(ds, idx):
        batch = ds.collate_batch([ds[idx]])
        load_data_to_gpu(batch)
        for cur_module in model.module_list:
            batch = cur_module(batch)
        boxes = batch['batch_box_preds'][0].detach().cpu().contiguous()
        scores, labels = batch['batch_cls_preds'][0].detach().cpu().sigmoid().max(dim=1)
        return batch, boxes, scores, labels

    manifest = {
        'checkpoint': str(B_CKPT.relative_to(ROOT)),
        'checkpoint_sha256': sha256(B_CKPT),
        'model_config': str(B_CFG.relative_to(ROOT)),
        'model_config_sha256': sha256(B_CFG),
        'splits': {},
    }

    with torch.inference_mode():
        # 1) val & holdout across all NMS rules in a single forward pass per split
        for split in ('val', 'holdout'):
            ds = datasets[split]
            need = [name for name in NMS_RULES if not (B_3D_DIR / f'{split}_{name}.pkl').is_file()]
            if need:
                print(f'=== [Stage 0] Plan B GPU inference on {split} ({len(ds)} frames) ===', flush=True)
                buckets = {name: [] for name in NMS_RULES}
                t0 = time.monotonic()
                for i in range(len(ds)):
                    batch, boxes, scores, labels = forward_cpu_preds(ds, i)
                    selected = select_boxes(boxes, scores, labels, post_cfg, NMS_RULES)
                    for name, keep in selected.items():
                        res = {'pred_boxes': boxes[keep], 'pred_scores': scores[keep], 'pred_labels': labels[keep] + 1}
                        buckets[name].append(ds.generate_prediction_dicts(batch, [res], list(CLASSES))[0])
                    if i == 0 or (i + 1) % 200 == 0 or (i + 1) == len(ds):
                        print(f'[stage0-{split}] {i + 1}/{len(ds)} ({time.monotonic() - t0:.1f}s)', flush=True)
                for name, rows in buckets.items():
                    out = B_3D_DIR / f'{split}_{name}.pkl'
                    with out.open('wb') as f:
                        pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
            manifest['splits'][split] = {
                name: sha256(B_3D_DIR / f'{split}_{name}.pkl') for name in NMS_RULES
            }

        # 2) Fresh train_proposals.pkl (exact same seed=666, 700 pos + 180 neg frames as collect_pedestrian_refinement.py)
        train_prop_path = B_3D_DIR / 'train_proposals.pkl'
        if not train_prop_path.is_file():
            ds = datasets['train']
            rng = np.random.default_rng(666)
            positive = np.array(['Pedestrian' in info['annos']['name'] for info in ds.kitti_infos])
            indices = []
            for mask, count in ((positive, 700), (~positive, 180)):
                sel = np.flatnonzero(mask)
                indices.extend(rng.choice(sel, min(count, len(sel)), replace=False))
            indices = rng.permutation(indices)
            print(f'=== [Stage 0] Plan B GPU train_proposals ({len(indices)} frames, seed=666) ===', flush=True)
            proposals = []
            t0 = time.monotonic()
            for num, idx in enumerate(indices, 1):
                batch, boxes, scores, labels = forward_cpu_preds(ds, int(idx))
                kept = select_boxes(boxes, scores, labels, post_cfg, {NMS_BASELINE: None, 'pedestrian': .20})['pedestrian']
                kept = kept[labels[kept] == PED_ID]
                row = ds.generate_prediction_dicts(batch, [{
                    'pred_boxes': boxes[kept], 'pred_scores': scores[kept], 'pred_labels': labels[kept] + 1,
                }], list(CLASSES))[0]
                proposals.append(row)
                if num in (1, len(indices)) or num % 200 == 0:
                    print(f'[stage0-train] {num}/{len(indices)} ({time.monotonic() - t0:.1f}s)', flush=True)
            with train_prop_path.open('wb') as f:
                pickle.dump(proposals, f, protocol=pickle.HIGHEST_PROTOCOL)
            write_json(B_3D_DIR / 'train_proposals.json', {
                'split': 'train', 'seed': 666,
                'frames': [r['frame_id'] for r in proposals],
                'total_pedestrian_proposals': int(sum(len(r['name']) for r in proposals)),
                'train_proposals_sha256': sha256(train_prop_path),
                'checkpoint_sha256': manifest['checkpoint_sha256'],
            })
        manifest['train_proposals_sha256'] = sha256(train_prop_path)

        # 3) Fair I/O-separated RTX 3050 GPU forward+NMS benchmark (10 warmup + 100 holdout frames)
        ds = datasets['holdout']
        sample_indices = [int(i) for i in np.linspace(0, len(ds) - 1, 110)]
        t_gpu = []
        for step, idx in enumerate(sample_indices):
            batch = ds.collate_batch([ds[idx]])
            torch.cuda.synchronize()
            s = time.perf_counter()
            load_data_to_gpu(batch)
            pred_dicts, _ = model.forward(batch)
            _ = ds.generate_prediction_dicts(batch, pred_dicts, list(CLASSES))
            torch.cuda.synchronize()
            dt = time.perf_counter() - s
            if step >= 10:
                t_gpu.append(dt * 1000.0)
        arr = np.asarray(t_gpu)
        manifest['rtx3050_gpu_forward_nms_ms'] = {
            'mean_ms': round(float(arr.mean()), 3),
            'p50_ms': round(float(np.percentile(arr, 50)), 3),
            'p95_ms': round(float(np.percentile(arr, 95)), 3),
            'fps_serial': round(1000.0 / float(arr.mean()), 2),
        }
        print('[stage0-bench] Plan B 0.12m GPU:', manifest['rtx3050_gpu_forward_nms_ms'], flush=True)

    del model, datasets
    torch.cuda.empty_cache()
    write_json(done_marker, manifest)
    return manifest


def ensure_train_camera(yolo_weights: Path, imgsz: int, train_proposals_path: Path, out_json: Path):
    if out_json.is_file():
        print(f'[skip] train_camera exists: {out_json}', flush=True)
        return
    rows = pickle.loads(train_proposals_path.read_bytes())
    model = YOLO(str(yolo_weights))
    assert model.names == dict(enumerate(CLASSES))
    w_hash = sha256(yolo_weights)
    print(f'=== Generating train_camera ({yolo_weights.parent.parent.name} @ {imgsz}, {len(rows)} frames) ===', flush=True)
    frames = {}
    for idx, r in enumerate(rows, 1):
        fid = r['frame_id']
        if not len(r['name']):
            frames[fid] = []
            continue
        src = DATA / 'training/image_2' / f'{fid}.png'
        boxes = model.predict(str(src), imgsz=imgsz, conf=0.10, iou=0.70, device=0, half=False, verbose=False)[0].boxes
        frames[fid] = [
            {'category': int(c), 'score': s, 'bbox': b}
            for c, s, b in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)
        ]
        if idx in (1, len(rows)) or idx % 200 == 0:
            print(f'[train-cam] {idx}/{len(rows)}', flush=True)
    payload = {'split': 'train', 'weights_sha256': w_hash, 'imgsz': imgsz, 'frames': frames}
    out_json.write_text(json.dumps(payload, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')
    del model
    torch.cuda.empty_cache()


def run_step(step_name: str, out_dir: Path, cam_src_dir: Path, yolo_weights: Path, imgsz: int):
    """Run full leak-free cross-modal fusion & refinement chain (val-only selection, single-shot holdout eval)."""
    print(f'\n================ {step_name} ================', flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_dir = out_dir / 'camera'
    cam_dir.mkdir(exist_ok=True)
    for sp in ('val', 'holdout'):
        dst = cam_dir / f'{sp}.json'
        if not dst.exists():
            dst.symlink_to((cam_src_dir / f'{sp}.json').resolve())

    train_proposals = B_3D_DIR / 'train_proposals.pkl'
    train_camera = out_dir / 'train_camera.json'
    ensure_train_camera(yolo_weights, imgsz, train_proposals, train_camera)

    val_base_pkl = B_3D_DIR / f'val_{NMS_BASELINE}.pkl'
    hold_base_pkl = B_3D_DIR / f'holdout_{NMS_BASELINE}.pkl'

    import audit_perception_precision as audit_mod
    import evaluate_camera_lidar_balance as bal_mod
    import evaluate_pedestrian_refinement as ref_mod
    import evaluate_pedestrian_robust_box_fit as box_mod
    import evaluate_pedestrian_surface_fit as surf_mod
    from evaluate_added_pedestrians import merge_frame
    from evaluate_three_class_holdout import load_split, resize_pedestrians
    from analyze_three_class_pedestrians import camera_boxes, training_dimensions

    torch.set_num_threads(4)
    cv2.setNumThreads(1)

    # Point module globals to Plan B 3D predictions & this step's camera cache
    audit_mod.PREDICTIONS = val_base_pkl
    bal_mod.CAMERA = cam_dir
    bal_mod.PREDICTIONS = val_base_pkl
    bal_mod.HOLDOUT = hold_base_pkl
    ref_mod.CAMERA = cam_dir
    ref_mod.PREDICTIONS = val_base_pkl
    ref_mod.HOLDOUT = hold_base_pkl
    ref_mod.WEIGHTS = yolo_weights
    ref_mod.SOURCE = B_3D_DIR

    # --- 1) audit_final.json (val-only policy selection, single holdout eval) ---
    audit_path = cam_dir / 'audit_final.json'
    if not audit_path.is_file():
        print(f'[{step_name}] 1/6 audit_perception_precision', flush=True)
        val_scores, _, _, val_hash = audit_mod.evaluate('val', val_base_pkl, cam_dir / 'val.json',
                                                        {c: audit_mod.grid() for c in CLASSES})
        policies = {}
        selected_tuples = {}
        for cat in CLASSES:
            pt = audit_mod.select(val_scores[cat], False)
            pc = audit_mod.select(val_scores[cat], True)
            selected_tuples[cat] = {'original': audit_mod.BASE, 'threshold_only': pt, 'camera_supported': pc}
            policies[cat] = {
                'threshold_only': {**audit_mod.structured(pt), 'val': val_scores[cat][pt]},
                'camera_supported': {**audit_mod.structured(pc), 'val': val_scores[cat][pc]},
            }
        hold_scores, _, _, hold_hash = audit_mod.evaluate('holdout', hold_base_pkl, cam_dir / 'holdout.json',
                                                          selected_tuples, joint=True)
        write_json(audit_path, {
            'val_predictions_sha256': val_hash, 'holdout_predictions_sha256': hold_hash,
            'policies': policies,
            'holdout': hold_scores,
        })

    # --- 2) balance_v2.json (val-only per-class selection, single holdout eval) ---
    bal_path = cam_dir / 'balance_v2.json'
    if not bal_path.is_file():
        print(f'[{step_name}] 2/6 evaluate_camera_lidar_balance', flush=True)
        old_argv = sys.argv
        try:
            sys.argv = ['evaluate_camera_lidar_balance.py', '--output', str(bal_path)]
            bal_mod.main()
        finally:
            sys.argv = old_argv
    policy = json.loads(bal_path.read_text())
    ped_pol = policy['policies'][PED]
    print(f'[{step_name}] balance_v2 holdout 3D AP:',
          {c: round(policy['holdout'][c]['balanced']['3d_ap_r40_percent'], 2) for c in CLASSES}, flush=True)

    # --- 3) nms_comparison.json (val-only sweep of 5 NMS rules, single holdout eval of winner) ---
    nms_path = out_dir / 'nms_comparison.json'
    if not nms_path.is_file():
        print(f'[{step_name}] 3/6 per-class NMS selection (val-only)', flush=True)
        def score_split(split, names):
            out = {}
            for name in names:
                pkl = B_3D_DIR / f'{split}_{name}.pkl'
                lengths = {c: {0., p['length_blend']} for c, p in policy['policies'].items()}
                data, evaluator, frames, h = bal_mod.prepare(split, pkl, lengths)
                cls_res = {}
                for c, p in policy['policies'].items():
                    raw = bal_mod.operating_point(data[c][0.], c, 0., .30, evaluator, rank=True)
                    assisted = bal_mod.operating_point(data[c][p['length_blend']], c, p['camera_weight'],
                                                       p['threshold'], evaluator, joint=policy['policies'])
                    cls_res[c] = {'raw_3d_ap_r40_percent': raw['3d_ap_r40_percent'],
                                  'raw_score_0.30': raw, 'combined_filter': assisted}
                out[name] = {'frames': frames, 'predictions_sha256': h, 'classes': cls_res}
            return out

        val_nms = score_split('val', list(NMS_RULES))
        winner = max((n for n in NMS_RULES if n != NMS_BASELINE),
                     key=lambda n: (val_nms[n]['classes'][PED]['combined_filter']['f1'],
                                    -val_nms[n]['classes'][PED]['combined_filter']['fp']))
        print(f'[{step_name}] val-selected NMS alternative: {winner}', flush=True)
        # Single holdout eval ONLY on {baseline, winner}
        hold_nms = score_split('holdout', [NMS_BASELINE, winner])
        write_json(nms_path, {
            'selection': 'Highest validation pedestrian combined-filter F1 among alternatives, then fewer FP.',
            'selected_alternative': winner,
            'validation': {'results': val_nms},
            'holdout': {'results': hold_nms},
        })
    nms_rep = json.loads(nms_path.read_text())
    winner = nms_rep['selected_alternative']

    # Helper to load split + dynamic baseline matching balance_v2
    evaluator = ref_mod.functions()
    evaluator['image_box_overlap'] = numba.njit(evaluator['image_box_overlap'])
    evaluator['compute_statistics_jit'] = numba.njit(evaluator['compute_statistics_jit'])

    def load_split_bundle(split):
        base_pkl = B_3D_DIR / f'{split}_{NMS_BASELINE}.pkl'
        alt_pkl = B_3D_DIR / f'{split}_{winner}.pkl'
        infos, base, ids, base_h = load_split(split, base_pkl)
        _, alt, _, alt_h = load_split(split, alt_pkl)
        cam_p = cam_dir / f'{split}.json'
        cam = json.loads(cam_p.read_text())['frames']
        assert list(cam) == ids
        union = [merge_frame(a, b) for a, b in zip(base, alt, strict=True)]
        hashes = {'baseline_sha256': base_h, 'alternative_sha256': alt_h, 'camera_sha256': sha256(cam_p)}
        return infos, base, alt, union, list(cam.values()), ids, hashes

    # Prepare training tensors fresh from Plan B train_proposals + this step's train_camera
    shim_cam = train_camera
    if imgsz != 768:
        pkt = json.loads(train_camera.read_text())
        shim_cam = out_dir / 'train_camera_shim.json'
        if not shim_cam.is_file():
            shim_cam.write_text(json.dumps({**pkt, 'imgsz': 768}, separators=(',', ':')) + '\n')
    train_data = ref_mod.prepare_training(train_proposals, shim_cam, score_adjusted_boxes=True)
    print(f'[{step_name}] Fresh training candidates={len(train_data[0])}, pos_reg={int(train_data[3].sum())}', flush=True)

    # Precompute val/holdout union descriptors once (reused across stages 4-6)
    val_infos, val_base, val_alt, val_union, val_cam, val_ids, val_hashes = load_split_bundle('val')
    hold_infos, hold_base, hold_alt, hold_union, hold_cam, hold_ids, hold_hashes = load_split_bundle('holdout')
    assert not set(val_ids).intersection(hold_ids)
    val_dims = training_dimensions(val_ids)
    hold_dims = training_dimensions(hold_ids)
    val_desc = ref_mod.dataset_features(val_union)
    hold_desc = ref_mod.dataset_features(hold_union)

    def make_ref_baseline(infos, base, cams, dims):
        out = []
        lb = ped_pol['length_blend']
        cw = ped_pol['camera_weight']
        for info, row, image in zip(infos, base, cams, strict=True):
            gt = camera_boxes(info['annos'])
            gt_data = np.column_stack((gt['bbox'], gt['alpha']))
            adj = row if not lb else resize_pedestrians(row, info, dims, (0., 0., lb))
            sc = row['score'] + cw * ref_mod.camera_overlap(row['bbox'], row['name'], image, score_weighted=True)
            out.append(ref_mod.make_match(adj, gt, gt_data, sc, evaluator))
        return out

    # --- 4) Retrain 170-d MLP refiner.pt from scratch (val-only ranking selection, single holdout eval) ---
    report_path = out_dir / 'report.json'
    weight_path = out_dir / 'refiner.pt'
    if not report_path.is_file():
        print(f'[{step_name}] 4/6 Retraining 170-d MLP refiner.pt (40 epochs, seed=666)', flush=True)
        model = ref_mod.fit(train_data, 40, 666, weight_path)
        _, val_frames = ref_mod.evaluated_frames(val_infos, val_base, val_union, val_cam, val_desc, model, val_dims, evaluator, (0.,))
        val_ref = make_ref_baseline(val_infos, val_base, val_cam, val_dims)
        val_base_m = ref_mod.summarize(val_ref, evaluator, ped_pol['threshold'])

        configs = tuple(product((0.,), (.5, 1., 1.5), (.35, .7, 1.05, 1.4), (0.,), (0., .10)))
        trials = {}
        for cfg_r in configs:
            _, *sr = cfg_r
            trials[cfg_r] = ref_mod.summarize([ref_mod.rerank(f, *sr) for f in val_frames[0.]], evaluator, ped_pol['threshold'])
        chosen = max(configs, key=lambda c: trials[c]['3d_ap_r40_percent'])
        v_ranked = [ref_mod.rerank(f, *chosen[1:]) for f in val_frames[0.]]
        threshold = ped_pol['threshold']
        feasible = []
        match_v, _ = zip(*v_ranked, strict=True)
        for val_th in np.arange(.35, 2.26, .025):
            cnt = np.sum([evaluator['compute_statistics_jit'](*e, val_th, True)[:3] for e in match_v], axis=0)
            s_m = ref_mod.summary(cnt)
            if s_m['fp'] <= val_base_m['fp']:
                feasible.append((s_m['tp'], -s_m['fp'], float(val_th)))
        if feasible:
            threshold = max(feasible)[-1]
        val_cand = ref_mod.summarize(v_ranked, evaluator, threshold)

        # Single-shot holdout evaluation
        _, hold_frames = ref_mod.evaluated_frames(hold_infos, hold_base, hold_union, hold_cam, hold_desc, model, hold_dims, evaluator, (0.,))
        hold_ref = make_ref_baseline(hold_infos, hold_base, hold_cam, hold_dims)
        hold_base_m = ref_mod.summarize(hold_ref, evaluator, ped_pol['threshold'])
        hold_cand = ref_mod.summarize([ref_mod.rerank(f, *chosen[1:]) for f in hold_frames[0.]], evaluator, threshold)

        names = ('geometry_strength', 'camera_weight', 'quality_weight', 'other_camera_weight', 'new_box_penalty')
        write_json(report_path, {
            'training_proposals_sha256': sha256(train_proposals),
            'training_camera_sha256': sha256(train_camera),
            'checkpoint_sha256': sha256(weight_path),
            'training_candidates': len(train_data[0]),
            'positive_regression_candidates': int(train_data[3].sum()),
            'epochs': 40, 'seed': 666,
            'selected_on_validation': {**dict(zip(names, chosen, strict=True)), 'score_threshold': float(threshold)},
            'validation': {'frames': len(val_ids), 'inputs': val_hashes, 'baseline': val_base_m, 'candidate': val_cand},
            'holdout': {'frames': len(hold_ids), 'inputs': hold_hashes, 'baseline': hold_base_m, 'candidate': hold_cand},
        })
    rep = json.loads(report_path.read_text())
    model = ref_mod.restore(weight_path)
    print(f'[{step_name}] refiner AP_R40: val={rep["validation"]["candidate"]["3d_ap_r40_percent"]:.2f}, '
          f'holdout={rep["holdout"]["candidate"]["3d_ap_r40_percent"]:.2f}', flush=True)

    # --- 5) depth_ranking.json (val-only shift selection, single holdout eval) ---
    depth_path = out_dir / 'depth_ranking.json'
    if not depth_path.is_file():
        print(f'[{step_name}] 5/6 depth_ranking (val-only shift sweep)', flush=True)
        sel = rep['selected_on_validation']
        cw, qw, nbp, th = sel['camera_weight'], sel['quality_weight'], sel['new_box_penalty'], sel['score_threshold']
        _, val_frames = ref_mod.evaluated_frames(val_infos, val_base, val_union, val_cam, val_desc, model, val_dims, evaluator, (0.,))
        v_res = {}
        for sh in DEPTH_SHIFTS:
            v_res[sh] = ref_mod.summarize([ref_mod.rerank(f, cw, qw, 0., nbp, sh) for f in val_frames[0.]], evaluator, th)
        best_sh = max(DEPTH_SHIFTS, key=lambda sh: (v_res[sh]['3d_ap_r40_percent'], v_res[sh]['f1']))
        _, hold_frames = ref_mod.evaluated_frames(hold_infos, hold_base, hold_union, hold_cam, hold_desc, model, hold_dims, evaluator, (0.,))
        h_base = ref_mod.summarize([ref_mod.rerank(f, cw, qw, 0., nbp, 0.) for f in hold_frames[0.]], evaluator, th)
        h_cand = ref_mod.summarize([ref_mod.rerank(f, cw, qw, 0., nbp, best_sh) for f in hold_frames[0.]], evaluator, th)
        write_json(depth_path, {
            'checkpoint_sha256': sha256(weight_path),
            'selected_on_validation': {**sel, 'depth_quality_shift': float(best_sh)},
            'validation': {'frames': len(val_ids), 'inputs': val_hashes, 'baseline': v_res[0.], 'candidate': v_res[best_sh]},
            'holdout': {'frames': len(hold_ids), 'inputs': hold_hashes, 'baseline': h_base, 'candidate': h_cand},
        })
    depth_rep = json.loads(depth_path.read_text())
    rank_rule = depth_rep['selected_on_validation']
    print(f'[{step_name}] depth_ranking (shift={rank_rule["depth_quality_shift"]}) AP_R40: '
          f'val={depth_rep["validation"]["candidate"]["3d_ap_r40_percent"]:.2f}, '
          f'holdout={depth_rep["holdout"]["candidate"]["3d_ap_r40_percent"]:.2f}', flush=True)

    # --- 6) Fresh IRLS robust_box_fit (center/size residual regression) ---
    box_path = out_dir / 'robust_box_fit.json'
    if not box_path.is_file():
        print(f'[{step_name}] 6a/6 Retraining robust box-center/size residual regression (IRLS)', flush=True)
        geometry, train_count = box_mod.fit(train_data)

        def eval_box_split(infos, base, union, cams, descs, dims, configs):
            _, frames = ref_mod.evaluated_frames(infos, base, union, cams, descs, model, dims, evaluator, (0.,))
            results = {c: [] for c in configs}
            for info, frame, feats, dets in zip(infos, frames[0.], descs, cams, strict=True):
                r0 = ref_mod.rerank(frame, rank_rule['camera_weight'], rank_rule['quality_weight'], 0.,
                                    rank_rule['new_box_penalty'], rank_rule['depth_quality_shift'])
                results[box_mod.BASE].append(r0)
                match, elig = r0
                _, _, _, _, raw, all_peds, _, adjusted = frame
                if not len(all_peds):
                    for c in configs[1:]:
                        results[c].append(r0)
                    continue
                active = match[2][all_peds, -1] >= 0.
                indices = all_peds[active]
                dw = ref_mod.with_camera_features(feats, raw, dets)
                gt = camera_boxes(info['annos'])
                for c in configs[1:]:
                    ch = ref_mod.correct_pedestrian_boxes(raw, indices, adjusted, dw[active], geometry, *c)
                    upd = ref_mod.projected_camera_row(adjusted, indices, ch, info)
                    uc = camera_boxes(upd)
                    ov = match[0].copy()
                    ov[indices] = ref_mod.overlaps({k: uc[k][indices] for k in ('name', 'boxes')}, gt)
                    dt = match[2].copy()
                    dt[indices, :5] = np.column_stack((upd['bbox'][indices], upd['alpha'][indices]))
                    fl = match[4].copy()
                    fl[indices] = (np.abs(upd['bbox'][indices, 3] - upd['bbox'][indices, 1]) < 25).astype(int)
                    results[c].append(((ov, match[1], dt, match[3], fl, *match[5:]), elig))
            return {c: ref_mod.summarize(items, evaluator, rank_rule['score_threshold']) for c, items in results.items()}

        v_box = eval_box_split(val_infos, val_base, val_union, val_cam, val_desc, val_dims, box_mod.RULES)
        # Allow keeping BASE ('none', 0.0) if no candidate beats it on validation!
        best_box = max(box_mod.RULES, key=lambda c: (v_box[c]['3d_ap_r40_percent'], v_box[c]['f1']))
        print(f'[{step_name}] val-selected robust_box_fit: {best_box}', flush=True)
        h_box = eval_box_split(hold_infos, hold_base, hold_union, hold_cam, hold_desc, hold_dims,
                               (box_mod.BASE,) if best_box == box_mod.BASE else (box_mod.BASE, best_box))
        mean, scale, coef = geometry
        write_json(box_path, {
            'schema': 'song_pedestrian_robust_box_fit_v1',
            'train_proposals_sha256': sha256(train_proposals),
            'train_camera_sha256': sha256(train_camera),
            'training_samples': train_count,
            'selected_rule': {'box_components': best_box[0], 'blend': best_box[1]},
            'regressor': {'mean': mean.tolist(), 'scale': scale.tolist(), 'coefficients': coef.tolist()},
            'validation': {'frames': len(val_ids), 'inputs': val_hashes, 'baseline': v_box[box_mod.BASE], 'candidate': v_box[best_box]},
            'holdout': {'frames': len(hold_ids), 'inputs': hold_hashes, 'baseline': h_box[box_mod.BASE], 'candidate': h_box[best_box]},
        })
    box_rep = json.loads(box_path.read_text())
    print(f'[{step_name}] robust_box_fit ({box_rep["selected_rule"]}) AP_R40: '
          f'val={box_rep["validation"]["candidate"]["3d_ap_r40_percent"]:.2f}, '
          f'holdout={box_rep["holdout"]["candidate"]["3d_ap_r40_percent"]:.2f}', flush=True)

    # --- 7) Foreground surface fit (val-only selection, single holdout eval) ---
    surf_path = out_dir / 'pedestrian_surface_fit.json'
    if not surf_path.is_file():
        print(f'[{step_name}] 6b/6 foreground surface center fit (val-only sweep)', flush=True)
        bf_rule = box_rep['selected_rule']
        box_fit = None if bf_rule['box_components'] == 'none' else ref_mod.restore_box_fit(box_rep)

        def eval_surf_split(infos, base, alt, cams, dims, policies):
            matches = {p: [] for p in policies}
            # Allow new_box_penalty == 0 check bypass if needed: handle general rule directly
            for info, orig, altr, cam in zip(infos, base, alt, cams, strict=True):
                fid = orig['frame_id']
                pts = np.fromfile(DATA / 'training/velodyne' / f'{fid}.bin', dtype=np.float32).reshape(-1, 4)
                # Replicate refined_pedestrian_frame supporting arbitrary new_box_penalty
                proposals = merge_frame(orig, altr)
                selected = np.flatnonzero(proposals['name'] == PED)
                if len(selected):
                    descs = ref_mod.point_features(pts, proposals['boxes_lidar'][selected], proposals['score'][selected])
                    _, quality = ref_mod.predict_frame(model, descs, proposals, cam)
                    ev = ref_mod.camera_overlap(proposals['bbox'][selected], proposals['name'][selected], cam, score_weighted=True)
                    wt = ref_mod.pedestrian_quality_weight(rank_rule['quality_weight'], rank_rule['depth_quality_shift'],
                                                           proposals['location'][selected, 2])
                    orig_n = len(orig['name'])
                    raw_scores = (proposals['score'][selected].astype(np.float64) + rank_rule['camera_weight'] * ev
                                  + wt * quality.astype(np.float64) - rank_rule['new_box_penalty'] * (selected >= orig_n))
                    scores = ref_mod.suppress_duplicate_scores(proposals, selected, raw_scores)
                    row = resize_pedestrians(proposals, info, dims, (0., 0., 1.))
                    if box_fit is not None:
                        act = scores >= 0.
                        if act.any():
                            dw = ref_mod.with_camera_features(descs, proposals, cam)
                            geometry_bf, fields_bf, blend_bf = box_fit
                            ch = ref_mod.correct_pedestrian_boxes(proposals, selected[act], row, dw[act],
                                                                  geometry_bf, fields_bf, blend_bf)
                            row = ref_mod.projected_camera_row(row, selected[act], ch, info)
                else:
                    row, scores = proposals, np.empty(0)
                gt = camera_boxes(info['annos'])
                gt_data = np.column_stack((gt['bbox'], gt['alpha']))
                det_sc = row['score'].astype(float)
                det_sc[selected] = scores
                ref_m, elig = ref_mod.make_match(row, gt, gt_data, det_sc, evaluator)
                matches[surf_mod.BASE].append((ref_m, elig))
                for pol in policies[1:]:
                    rev, ch_idx = surf_mod.apply_geometry(row, selected[scores >= 0.], pts, cam, info, pol)
                    m = ref_m
                    if len(ch_idx):
                        bx = camera_boxes(rev)
                        ov = ref_m[0].copy()
                        ov[ch_idx] = ref_mod.overlaps({k: bx[k][ch_idx] for k in ('name', 'boxes')}, gt)
                        dt = ref_m[2].copy()
                        dt[ch_idx, :5] = np.column_stack((rev['bbox'][ch_idx], rev['alpha'][ch_idx]))
                        fl = ref_m[4].copy()
                        fl[ch_idx] = (np.abs(dt[ch_idx, 3] - dt[ch_idx, 1]) < 25).astype(int)
                        m = (ov, ref_m[1], dt, ref_m[3], fl, *ref_m[5:])
                    matches[pol].append((m, elig))
            return {p: ref_mod.summarize(items, evaluator, rank_rule['score_threshold']) for p, items in matches.items()}

        v_surf = eval_surf_split(val_infos, val_base, val_alt, val_cam, val_dims, surf_mod.POLICIES)
        best_surf = max(surf_mod.POLICIES, key=lambda p: (v_surf[p]['3d_ap_r40_percent'], v_surf[p]['f1']))
        print(f'[{step_name}] val-selected surface_fit: {best_surf}', flush=True)
        h_surf = eval_surf_split(hold_infos, hold_base, hold_alt, hold_cam, hold_dims,
                                 (surf_mod.BASE,) if best_surf == surf_mod.BASE else (surf_mod.BASE, best_surf))
        write_json(surf_path, {
            'selected_rule': {'blend': best_surf[0], 'front_offset_m': best_surf[1], 'min_projection_iou': best_surf[2]},
            'validation': {'frames': len(val_ids), 'inputs': val_hashes, 'baseline': v_surf[surf_mod.BASE], 'candidate': v_surf[best_surf]},
            'holdout': {'frames': len(hold_ids), 'inputs': hold_hashes, 'baseline': h_surf[surf_mod.BASE], 'candidate': h_surf[best_surf]},
        })
    surf_rep = json.loads(surf_path.read_text())
    print(f'[{step_name}] FINAL surface_fit AP_R40: '
          f'val={surf_rep["validation"]["candidate"]["3d_ap_r40_percent"]:.2f}, '
          f'holdout={surf_rep["holdout"]["candidate"]["3d_ap_r40_percent"]:.2f} '
          f'(TP={surf_rep["holdout"]["candidate"]["tp"]}, FP={surf_rep["holdout"]["candidate"]["fp"]}, '
          f'FN={surf_rep["holdout"]["candidate"]["fn"]}, F1={surf_rep["holdout"]["candidate"]["f1"]:.4f})', flush=True)

    return {
        'step': step_name,
        'balance_v2_holdout_3d': {c: round(policy['holdout'][c]['balanced']['3d_ap_r40_percent'], 2) for c in CLASSES},
        'balance_v2_val_ped_f1': round(policy['validation_selection'][PED]['balanced']['f1'], 4),
        'nms_selected': winner,
        'refiner': {'val': round(rep['validation']['candidate']['3d_ap_r40_percent'], 2),
                    'holdout': round(rep['holdout']['candidate']['3d_ap_r40_percent'], 2)},
        'depth_ranking': {'shift': rank_rule['depth_quality_shift'],
                          'val': round(depth_rep['validation']['candidate']['3d_ap_r40_percent'], 2),
                          'holdout': round(depth_rep['holdout']['candidate']['3d_ap_r40_percent'], 2)},
        'robust_box_fit': {'rule': box_rep['selected_rule'],
                           'val': round(box_rep['validation']['candidate']['3d_ap_r40_percent'], 2),
                           'holdout': round(box_rep['holdout']['candidate']['3d_ap_r40_percent'], 2)},
        'surface_fit': {'rule': surf_rep['selected_rule'],
                        'val': round(surf_rep['validation']['candidate']['3d_ap_r40_percent'], 2),
                        'holdout': round(surf_rep['holdout']['candidate']['3d_ap_r40_percent'], 2),
                        'holdout_counts': {k: surf_rep['holdout']['candidate'][k] for k in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')}},
    }


def main():
    manifest = stage0_planb_3d_proposals()
    res_step1 = run_step(
        'Step1_PlanB_plus_YOLOv8n_768',
        ROOT / 'outputs/three_class/planb_fusion_yolov8n_768',
        CAM_N_SRC, YOLO_N_WEIGHTS, 768,
    )
    res_step2 = run_step(
        'Step2_PlanB_plus_YOLOv8s_1024',
        ROOT / 'outputs/three_class/planb_fusion_yolov8s_1024',
        CAM_S_SRC, YOLO_S_WEIGHTS, 1024,
    )
    summary = {
        'planb_rtx3050_gpu_forward_nms_ms': manifest['rtx3050_gpu_forward_nms_ms'],
        'step1_planb_yolov8n_768': res_step1,
        'step2_planb_yolov8s_1024': res_step2,
    }
    write_json(ROOT / 'outputs/three_class/planb_twostep_fusion_summary.json', summary)
    print('\n=== TWO-STEP PLAN B FUSION COMPLETE ===', flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

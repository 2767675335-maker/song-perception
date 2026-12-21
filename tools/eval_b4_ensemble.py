#!/usr/bin/env python3
"""Controlled full-precision Stage 8 benchmark: SegFormer-B4 + M2F Sem+Pan + SegFormer-B2."""
from __future__ import annotations

from collections import Counter
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from eval_instance_lane_fusion import build_overlap_mask, line_overlap_ratio
from eval_segformer_lanes import KITTI_IMG, SIZE, draw_lines, load_blind_set
from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import (
    CLASS_LANE_GENERAL,
    MapillaryEnsembleLaneDetector,
    decode_lane_segments,
)
from src.models.lane_segformer import (
    SegFormerLaneDetector,
    split_and_veto_lines_with_prob_map,
    veto_lines_with_prob_map,
)

B2_WEIGHTS = ROOT / 'outputs/road_training/segformer_b2_lanes_v1/segformer_b2_lanes_best.pth'
B2_CFG = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b2-config')
B4_WEIGHTS = ROOT / 'outputs/road_training/segformer_b4_lanes_v1/segformer_b4_lanes_best.pth'
B4_CFG = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b4-config')
OUT_DIR = ROOT / 'outputs/road_training/segformer_b4_lanes_v1'


def eval_preds(sets, neg_rows, codex_refs, pb: dict[str, list[dict]], pn: dict[str, list[dict]]) -> dict:
    agg = Counter()
    codex_tot = Counter()
    by_set = {}
    for sname, rows in sets:
        sc = Counter()
        for r in rows:
            fid = r['frame']
            segs = [it['points'] for it in pb[fid]]
            c = counts(rasterize(segs), r['ref'])
            sc.update(c)
            agg.update(c)
            if sname == 'ind12' and fid in codex_refs:
                codex_tot.update(counts(rasterize(segs), codex_refs[fid]))
        by_set[sname] = metrics(sc)
    neg_fp = sum(len(pn[r['frame']]) for r in neg_rows)
    return {'AGG_22FR': metrics(agg), 'ind12_codex': metrics(codex_tot), 'curb21_FP': neg_fp, 'by_set': by_set}


def print_res(tag: str, res: dict) -> None:
    am, cm, bs = res['AGG_22FR'], res['ind12_codex'], res['by_set']
    print(
        f"[{tag:42s}] AGG={am['f1']:.4f} (P={am['precision']:.3f} R={am['recall']:.3f} "
        f"{am['tp']}/{am['fp']}/{am['fn']}) | codex={cm['f1']:.4f} | curb21={res['curb21_FP']:2d} "
        f"| ind={bs['ind12']['f1']:.3f} six={bs['six6']['f1']:.3f} res={bs['res4']['f1']:.3f}",
        flush=True,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sets = [
        load_blind_set(
            'ind12',
            ROOT / 'outputs/road_training/lane_independent_kitti/blind/manifest.json',
            ROOT / 'outputs/road_training/lane_independent_kitti/annotations_assistant_audit_v2.json',
            KITTI_IMG,
        ),
        load_blind_set(
            'six6',
            ROOT / 'data/processed/lane_day_kitti_six_drives_1211/manifest.json',
            ROOT / 'data/processed/lane_day_kitti_six_drives_1211/annotations.json',
            KITTI_IMG,
        ),
        load_blind_set(
            'res4',
            ROOT / 'data/processed/lane_day_kitti_reserve_1211/manifest.json',
            ROOT / 'data/processed/lane_day_kitti_reserve_1211/annotations.json',
            KITTI_IMG,
        ),
    ]
    blind_rows = [r for _, rows in sets for r in rows]
    _, neg_rows = load_blind_set(
        'curb21',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/manifest.json',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/annotations.json',
        KITTI_IMG,
    )
    codex_ann = json.loads((ROOT / 'outputs/road_training/lane_independent_kitti/annotations_codex.json').read_text(encoding='utf-8'))['frames']
    codex_refs = {
        fid: rasterize([ln['points'] if isinstance(ln, dict) else ln for ln in entry.get('lines', []) if (ln.get('points') if isinstance(ln, dict) else ln)])
        for fid, entry in codex_ann.items()
    }

    # Sequential full-precision caching (tiny VRAM on 4 GB RTX 3050)
    b2_det = SegFormerLaneDetector(weights_path=B2_WEIGHTS, config_dir=B2_CFG)
    b2_b = {r['frame']: b2_det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
    b2_n = {r['frame']: b2_det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
    del b2_det; gc.collect(); torch.cuda.empty_cache()

    b4_det = SegFormerLaneDetector(weights_path=B4_WEIGHTS, config_dir=B4_CFG)
    t0 = time.perf_counter()
    b4_b = {r['frame']: b4_det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
    b4_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(blind_rows))
    b4_n = {r['frame']: b4_det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
    print(f'[B4] cached 22 blind + {len(neg_rows)} neg ({b4_ms:.1f} ms/fr)', flush=True)
    del b4_det; gc.collect(); torch.cuda.empty_cache()

    ens = MapillaryEnsembleLaneDetector()
    m2f_v3_b, m2f_v4_b, am_b, m2f_v3_n, m2f_v4_n, am_n = {}, {}, {}, {}, {}, {}
    v3_kw = dict(semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65, return_meta=True)
    v4_kw = dict(**v3_kw, paint_trim_contrast=8.0, paint_trim_max_gap=16)
    for r in blind_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_b[fid] = am
        m2f_v3_b[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
        m2f_v4_b[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v4_kw)
    for r in neg_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_n[fid] = am
        m2f_v3_n[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
        m2f_v4_n[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v4_kw)
    del ens; gc.collect(); torch.cuda.empty_cache()

    avg_b = {fid: 0.5 * (b2_b[fid] + b4_b[fid]) for fid in b2_b}
    avg_n = {fid: 0.5 * (b2_n[fid] + b4_n[fid]) for fid in b2_n}
    max_b = {fid: np.maximum(b2_b[fid], b4_b[fid]) for fid in b2_b}
    max_n = {fid: np.maximum(b2_n[fid], b4_n[fid]) for fid in b2_n}

    report = {'schema': 'song_b4_ensemble_eval_v1', 'b4_ms_per_fr': round(b4_ms, 1), 'variants': {}}
    best_key, best_tag, best_pb, base_pb = (-1.0, -1.0, 0), None, None, None

    def register(tag: str, pb: dict, pn: dict):
        nonlocal best_key, best_tag, best_pb, base_pb
        res = eval_preds(sets, neg_rows, codex_refs, pb, pn)
        report['variants'][tag] = res
        print_res(tag, res)
        if tag == 'base_m2f_v3+B2_valley(025,16,020)':
            base_pb = pb
            am = res['AGG_22FR']
            assert abs(am['f1'] - 0.7012987012987013) < 1e-4 and am['tp'] == 27 and am['fp'] == 7 and am['fn'] == 16, res
            report['baseline_repro_ok'] = True
        k = (res['AGG_22FR']['f1'], res['ind12_codex']['f1'], -res['curb21_FP'])
        if k > best_key:
            best_key, best_tag, best_pb = k, tag, pb

    # 1. Baseline 0.7013 exact reproduction
    register(
        'base_m2f_v3+B2_valley(025,16,020)',
        {fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], b2_b[fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_b},
        {fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], b2_n[fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_n},
    )

    # 2. B4 standalone (raw & M2F semantic guard)
    for thr in (0.35, 0.45, 0.55, 0.65):
        register(
            f'B4_raw|t{thr:.2f}',
            {r['frame']: decode_lane_segments(b4_b[r['frame']] >= thr, b4_b[r['frame']], image_bgr=r['image'], return_meta=True) for r in blind_rows},
            {r['frame']: decode_lane_segments(b4_n[r['frame']] >= thr, b4_n[r['frame']], image_bgr=r['image'], return_meta=True) for r in neg_rows},
        )
        register(
            f'B4+M2F_guard|t{thr:.2f}',
            {r['frame']: decode_lane_segments(b4_b[r['frame']] >= thr, b4_b[r['frame']], am_b[r['frame']], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True) for r in blind_rows},
            {r['frame']: decode_lane_segments(b4_n[r['frame']] >= thr, b4_n[r['frame']], am_n[r['frame']], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True) for r in neg_rows},
        )

    # 3. M2F v3 + B4 / (B2+B4 avg) / max(B2,B4) valley-split & veto
    for pname, pm_b, pm_n in (('B4', b4_b, b4_n), ('B2+B4_avg', avg_b, avg_n), ('B2+B4_max', max_b, max_n)):
        for st in (0.20, 0.25, 0.35):
            for vt in (0.15, 0.20, 0.25):
                register(
                    f'v3+{pname}_valley(s{st:.2f},t{vt:.2f})',
                    {fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], pm_b[fid], split_thr=st, max_gap=16, veto_thr=vt) for fid in m2f_v3_b},
                    {fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], pm_n[fid], split_thr=st, max_gap=16, veto_thr=vt) for fid in m2f_v3_n},
                )

    # 4. M2F v4 + B4 / (B2+B4 avg) veto
    for pname, pm_b, pm_n in (('B4', b4_b, b4_n), ('B2+B4_avg', avg_b, avg_n), ('B2+B4_max', max_b, max_n)):
        for vt in (0.15, 0.20, 0.25):
            register(
                f'v4+{pname}_veto(t{vt:.2f})',
                {fid: veto_lines_with_prob_map(m2f_v4_b[fid], pm_b[fid], veto_thr=vt) for fid in m2f_v4_b},
                {fid: veto_lines_with_prob_map(m2f_v4_n[fid], pm_n[fid], veto_thr=vt) for fid in m2f_v4_n},
            )

    # 5. M2F v3 + B2+B4_avg valley-split/veto + high-conf non-overlapping B4+M2F_guard rescue
    b4_cand_b = {r['frame']: decode_lane_segments(b4_b[r['frame']] >= 0.55, b4_b[r['frame']], am_b[r['frame']], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True) for r in blind_rows}
    b4_cand_n = {r['frame']: decode_lane_segments(b4_n[r['frame']] >= 0.55, b4_n[r['frame']], am_n[r['frame']], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True) for r in neg_rows}
    for base_name, pm_b, pm_n in (('B2', b2_b, b2_n), ('B2+B4_avg', avg_b, avg_n)):
        vb = {fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], pm_b[fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_b}
        vn = {fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], pm_n[fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_n}
        for rthr in (0.75, 0.80, 0.85):
            pb_r, pn_r = {}, {}
            for fid, items in vb.items():
                ov = build_overlap_mask(items, tol_px=10.0)
                added = [it for it in b4_cand_b[fid] if it['score'] >= rthr and line_overlap_ratio(it['points'], ov) < 0.30]
                pb_r[fid] = list(items) + added
            for fid, items in vn.items():
                ov = build_overlap_mask(items, tol_px=10.0)
                added = [it for it in b4_cand_n[fid] if it['score'] >= rthr and line_overlap_ratio(it['points'], ov) < 0.30]
                pn_r[fid] = list(items) + added
            register(f'rescue|{base_name}+B4_s{rthr:.2f}', pb_r, pn_r)

    report['best_variant'] = best_tag
    out_json = OUT_DIR / 'b4_ensemble_eval.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'BEST B4 ENSEMBLE: {best_tag} | AGG={best_key[0]:.4f} codex={best_key[1]:.4f} curb21={-best_key[2]} -> {out_json}', flush=True)

    vis_rows = []
    for r in blind_rows:
        if not r['gt']:
            continue
        fid = r['frame']
        vis_rows.append(np.hstack([
            draw_lines(r['image'], r['gt'], (255, 0, 255), f'{fid} GT'),
            draw_lines(r['image'], [it['points'] for it in base_pb[fid]], (80, 225, 245), 'Current (0.7013)'),
            draw_lines(r['image'], [it['points'] for it in best_pb[fid]], (0, 255, 0), best_tag),
        ]))
    if vis_rows:
        vis_p = OUT_DIR / 'visual_compare_b4_ensemble.jpg'
        cv2.imwrite(str(vis_p), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f'Saved visual comparison: {vis_p}', flush=True)


if __name__ == '__main__':
    main()

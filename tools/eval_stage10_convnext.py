#!/usr/bin/env python3
"""Controlled Stage 10 benchmark: UPerNet-ConvNeXt-Base single model & CNN+Transformer fusion."""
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from eval_segformer_lanes import KITTI_IMG, SIZE, draw_lines, load_blind_set
from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import (
    CLASS_LANE_GENERAL,
    MapillaryEnsembleLaneDetector,
    decode_lane_segments,
)
from src.models.lane_segformer import (
    IMG_H,
    IMG_W,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SegFormerLaneDetector,
    merge_non_overlapping_rescue_lines,
    split_and_veto_lines_with_prob_map,
    veto_lines_with_prob_map,
)

B2_W = ROOT / 'outputs/road_training/segformer_b2_lanes_v1/segformer_b2_lanes_best.pth'
B2_C = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b2-config')
B4_W = ROOT / 'outputs/road_training/segformer_b4_lanes_v1/segformer_b4_lanes_best.pth'
B4_C = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b4-config')
B5_W = ROOT / 'outputs/road_training/segformer_b5_lanes_v1/segformer_b5_lanes_best.pth'
B5_C = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b5-config')
CNX_W = ROOT / 'outputs/road_training/upernet_convnext_lanes_v1/upernet_convnext_base_lanes_best.pth'
CNX_C = ROOT / 'outputs/road_training/upernet_convnext_lanes_v1'
OUT_DIR = ROOT / 'outputs/road_training/upernet_convnext_lanes_v1'


class UperNetConvNeXtLaneDetector:
    """Offline UPerNet-ConvNeXt-Base binary lane detector (512x960 FP16)."""

    def __init__(self, weights_path: Path, config_dir: Path, device: str | None = None, use_fp16: bool = True):
        from transformers import UperNetConfig, UperNetForSemanticSegmentation

        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.use_fp16 = bool(use_fp16)

        cfg = UperNetConfig.from_pretrained(str(config_dir), local_files_only=True)
        cfg.num_labels = 1
        cfg.id2label = {0: 'lane'}
        cfg.label2id = {'lane': 0}
        cfg.use_auxiliary_head = False

        self.model = UperNetForSemanticSegmentation(cfg)
        ckpt = torch.load(str(weights_path), map_location='cpu', weights_only=False)
        sd = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def preprocess(self, bgr_img: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(bgr_img, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()

    def infer_prob(self, bgr_img: np.ndarray, out_size: tuple[int, int] = SIZE) -> np.ndarray:
        out_w, out_h = int(out_size[0]), int(out_size[1])
        x = self.preprocess(bgr_img).to(device=self.device, non_blocking=False)
        amp_enabled = self.use_fp16 and self.device.type == 'cuda'
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=amp_enabled):
                logits = self.model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=(out_h, out_w), mode='bilinear', align_corners=False)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)
        return prob


def eval_preds(sets, neg_rows, codex_refs, pb: dict, pn: dict) -> dict:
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
        f"[{tag:44s}] AGG={am['f1']:.4f} (P={am['precision']:.3f} R={am['recall']:.3f} "
        f"{am['tp']}/{am['fp']}/{am['fn']}) | codex={cm['f1']:.4f} | curb21={res['curb21_FP']:2d} "
        f"| ind={bs['ind12']['f1']:.3f} six={bs['six6']['f1']:.3f} res={bs['res4']['f1']:.3f}",
        flush=True,
    )


def cache_detector(det, blind_rows, neg_rows, label: str):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    # Warmup 2 frames for stable FP16 timing
    for r in blind_rows[:2]:
        _ = det.infer_prob(r['image'], out_size=SIZE)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pb = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(blind_rows))
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    peak_resv = torch.cuda.max_memory_reserved() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    pn = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
    print(
        f"[{label:8s}] cached 22 blind + {len(neg_rows)} neg | "
        f"{ms:.1f} ms/fr ({1000.0/max(ms,1e-6):.2f} FPS) | "
        f"VRAM peak alloc={peak_alloc:.1f} MB resv={peak_resv:.1f} MB",
        flush=True,
    )
    return pb, pn, {
        'ms_per_fr': round(ms, 2),
        'fps': round(1000.0 / max(ms, 1e-6), 2),
        'peak_alloc_mb': round(peak_alloc, 1),
        'peak_reserved_mb': round(peak_resv, 1),
    }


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
    codex_ann = json.loads(
        (ROOT / 'outputs/road_training/lane_independent_kitti/annotations_codex.json').read_text(encoding='utf-8')
    )['frames']
    codex_refs = {
        fid: rasterize([
            ln['points'] if isinstance(ln, dict) else ln
            for ln in entry.get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ])
        for fid, entry in codex_ann.items()
    }

    perf = {}
    det = SegFormerLaneDetector(weights_path=B2_W, config_dir=B2_C)
    b2_b, b2_n, perf['segformer_b2'] = cache_detector(det, blind_rows, neg_rows, 'B2')
    del det; gc.collect(); torch.cuda.empty_cache()

    det = SegFormerLaneDetector(weights_path=B4_W, config_dir=B4_C)
    b4_b, b4_n, perf['segformer_b4'] = cache_detector(det, blind_rows, neg_rows, 'B4')
    del det; gc.collect(); torch.cuda.empty_cache()

    det = SegFormerLaneDetector(weights_path=B5_W, config_dir=B5_C)
    b5_b, b5_n, perf['segformer_b5'] = cache_detector(det, blind_rows, neg_rows, 'B5')
    del det; gc.collect(); torch.cuda.empty_cache()

    det = UperNetConvNeXtLaneDetector(weights_path=CNX_W, config_dir=CNX_C)
    cnx_b, cnx_n, perf['upernet_convnext_base'] = cache_detector(det, blind_rows, neg_rows, 'CNX-B')
    del det; gc.collect(); torch.cuda.empty_cache()

    ens = MapillaryEnsembleLaneDetector()
    m2f_v3_b, am_b, m2f_v3_n, am_n = {}, {}, {}, {}
    v3_kw = dict(semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65, return_meta=True)
    for r in blind_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_b[fid] = am
        m2f_v3_b[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
    for r in neg_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_n[fid] = am
        m2f_v3_n[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
    del ens; gc.collect(); torch.cuda.empty_cache()

    def decode_guard(pm_b, pm_n, mask_thr: float):
        cb = {
            r['frame']: decode_lane_segments(
                pm_b[r['frame']] >= mask_thr, pm_b[r['frame']], am_b[r['frame']], r['image'],
                semantic_guard=True, max_side_edge_thr=0.15, return_meta=True,
            )
            for r in blind_rows
        }
        cn = {
            r['frame']: decode_lane_segments(
                pm_n[r['frame']] >= mask_thr, pm_n[r['frame']], am_n[r['frame']], r['image'],
                semantic_guard=True, max_side_edge_thr=0.15, return_meta=True,
            )
            for r in neg_rows
        }
        return cb, cn

    def apply_rescue(vb, vn, cb, cn, min_score: float):
        pb = {
            fid: merge_non_overlapping_rescue_lines(
                vb[fid], cb[fid], min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE
            )
            for fid in vb
        }
        pn = {
            fid: merge_non_overlapping_rescue_lines(
                vn[fid], cn[fid], min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE
            )
            for fid in vn
        }
        return pb, pn

    avg45_b = {fid: 0.5 * (b4_b[fid] + b5_b[fid]) for fid in b4_b}
    avg45_n = {fid: 0.5 * (b4_n[fid] + b5_n[fid]) for fid in b4_n}
    avg3_b = {fid: (b4_b[fid] + b5_b[fid] + cnx_b[fid]) / 3.0 for fid in b4_b}
    avg3_n = {fid: (b4_n[fid] + b5_n[fid] + cnx_n[fid]) / 3.0 for fid in b4_n}
    half_b = {fid: 0.5 * avg45_b[fid] + 0.5 * cnx_b[fid] for fid in b4_b}
    half_n = {fid: 0.5 * avg45_n[fid] + 0.5 * cnx_n[fid] for fid in b4_n}

    base_b = {
        fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], b2_b[fid], split_thr=0.25, max_gap=16, veto_thr=0.20)
        for fid in m2f_v3_b
    }
    base_n = {
        fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], b2_n[fid], split_thr=0.25, max_gap=16, veto_thr=0.20)
        for fid in m2f_v3_n
    }

    avg45_c55_b, avg45_c55_n = decode_guard(avg45_b, avg45_n, 0.55)
    cnx_c55_b, cnx_c55_n = decode_guard(cnx_b, cnx_n, 0.55)
    avg3_c55_b, avg3_c55_n = decode_guard(avg3_b, avg3_n, 0.55)
    half_c55_b, half_c55_n = decode_guard(half_b, half_n, 0.55)

    report = {
        'schema': 'song_stage10_convnext_eval_v1',
        'perf_rtx3050_fp16': perf,
        'stage9_repro_ok': False,
        'variants': {},
    }
    best_key, best_tag, best_pb, ref_pb = (-1.0, -1.0, 0), None, None, None

    def register(tag: str, pb: dict, pn: dict):
        nonlocal best_key, best_tag, best_pb, ref_pb
        res = eval_preds(sets, neg_rows, codex_refs, pb, pn)
        report['variants'][tag] = res
        print_res(tag, res)
        if tag == 'stage9_champ|rescue_B2+avg45_s0.85':
            ref_pb = pb
            am, cm = res['AGG_22FR'], res['ind12_codex']
            ok = (
                abs(am['f1'] - 0.7500) < 1e-4
                and am['tp'] == 30 and am['fp'] == 7 and am['fn'] == 13
                and abs(cm['f1'] - 0.7500) < 1e-4
                and res['curb21_FP'] == 12
            )
            report['stage9_repro_ok'] = ok
            print(f"  -> Stage 9 reproduction check: {'OK' if ok else 'DIFF'}", flush=True)
        k = (res['AGG_22FR']['f1'], res['ind12_codex']['f1'], -res['curb21_FP'])
        if k > best_key:
            best_key, best_tag, best_pb = k, tag, pb

    # 0. Exact Stage 9 Champion (0.7500 / 0.7500 / curb21=12)
    s9_b, s9_n = apply_rescue(base_b, base_n, avg45_c55_b, avg45_c55_n, 0.85)
    register('stage9_champ|rescue_B2+avg45_s0.85', s9_b, s9_n)

    # 1. Single-model reference: B4 & B5 at t=0.55 (+M2F_guard)
    register('B4+M2F_guard|t0.55', *decode_guard(b4_b, b4_n, 0.55))
    register('B5+M2F_guard|t0.55', *decode_guard(b5_b, b5_n, 0.55))

    # 2. UPerNet-ConvNeXt-Base standalone (raw & +M2F_guard)
    for thr in (0.45, 0.55, 0.65, 0.70):
        register(
            f'CNX_raw|t{thr:.2f}',
            {r['frame']: decode_lane_segments(cnx_b[r['frame']] >= thr, cnx_b[r['frame']], image_bgr=r['image'], return_meta=True) for r in blind_rows},
            {r['frame']: decode_lane_segments(cnx_n[r['frame']] >= thr, cnx_n[r['frame']], image_bgr=r['image'], return_meta=True) for r in neg_rows},
        )
        register(f'CNX+M2F_guard|t{thr:.2f}', *decode_guard(cnx_b, cnx_n, thr))

    # 3. Clean CNN + Transformer fusion (equal / simple interpretable weights only)
    for name, cb, cn in (
        ('CNX', cnx_c55_b, cnx_c55_n),
        ('avg3(B4,B5,CNX)', avg3_c55_b, avg3_c55_n),
        ('half(avg45,CNX)', half_c55_b, half_c55_n),
    ):
        for rs in (0.80, 0.85, 0.90):
            register(f'rescue|B2+{name}_s{rs:.2f}', *apply_rescue(base_b, base_n, cb, cn, rs))

    # 4. Standalone CNN + Transformer ensemble (+M2F_guard)
    for name, mb, mn in (('avg3', avg3_b, avg3_n), ('half', half_b, half_n)):
        for thr in (0.55, 0.65, 0.70):
            register(f'standalone|{name}+M2Fg_t{thr:.2f}', *decode_guard(mb, mn, thr))

    # 5. Cascade: Stage 9 + ConvNeXt rescue
    for rs in (0.80, 0.85, 0.90):
        register(f'cascade6|S9+CNX_s{rs:.2f}', *apply_rescue(s9_b, s9_n, cnx_c55_b, cnx_c55_n, rs))

    # 6. ConvNeXt as valley-split/veto backbone
    vb_cnx = {
        fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], cnx_b[fid], split_thr=0.25, max_gap=16, veto_thr=0.20)
        for fid in m2f_v3_b
    }
    vn_cnx = {
        fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], cnx_n[fid], split_thr=0.25, max_gap=16, veto_thr=0.20)
        for fid in m2f_v3_n
    }
    register('v3+CNX_valley(s0.25)', vb_cnx, vn_cnx)
    register('v3+CNX_valley(s0.25)+avg45_s0.85', *apply_rescue(vb_cnx, vn_cnx, avg45_c55_b, avg45_c55_n, 0.85))
    register('v3+CNX_valley(s0.25)+avg3_s0.85', *apply_rescue(vb_cnx, vn_cnx, avg3_c55_b, avg3_c55_n, 0.85))

    # 7. Gentle ConvNeXt veto on Stage 9 base
    for vt in (0.15, 0.20):
        register(
            f'S9+CNX_veto(t{vt:.2f})',
            {fid: veto_lines_with_prob_map(s9_b[fid], cnx_b[fid], veto_thr=vt) for fid in s9_b},
            {fid: veto_lines_with_prob_map(s9_n[fid], cnx_n[fid], veto_thr=vt) for fid in s9_n},
        )

    report['best_variant'] = best_tag
    report['best_summary'] = {
        'AGG_22FR': round(best_key[0], 4),
        'ind12_codex': round(best_key[1], 4),
        'curb21_FP': -best_key[2],
    }
    out_json = OUT_DIR / 'stage10_convnext_eval.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(
        f'BEST STAGE 10: {best_tag} | AGG={best_key[0]:.4f} codex={best_key[1]:.4f} curb21={-best_key[2]} -> {out_json}',
        flush=True,
    )

    vis_rows = []
    for r in blind_rows:
        if not r['gt']:
            continue
        fid = r['frame']
        vis_rows.append(np.hstack([
            draw_lines(r['image'], r['gt'], (255, 0, 255), f'{fid} GT'),
            draw_lines(r['image'], [it['points'] for it in ref_pb[fid]], (80, 225, 245), 'Stage9 (0.7500)'),
            draw_lines(r['image'], [it['points'] for it in best_pb[fid]], (0, 255, 0), best_tag),
        ]))
    if vis_rows:
        vis_p = OUT_DIR / 'visual_compare_stage10.jpg'
        cv2.imwrite(str(vis_p), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f'Saved visual comparison: {vis_p}', flush=True)


if __name__ == '__main__':
    main()

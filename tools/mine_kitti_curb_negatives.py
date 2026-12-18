#!/usr/bin/env python3
"""Mine unmarked-curb false-positive candidates strictly from KITTI train.txt."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.lane_clrernet import ClrernetLaneDetector
from src.models.lane_geometry import draw_lane_geometry


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_excluded_drives_and_frames() -> tuple[set[str], set[str]]:
    """Collect all KITTI drives and frame IDs already used in lane manifests or val/holdout."""
    splits_dir = ROOT / 'data/processed/kitti_three_class_seed666/ImageSets'
    excluded_frames = set((splits_dir / 'val.txt').read_text().split()) | set(
        (splits_dir / 'holdout.txt').read_text().split()
    )
    excluded_drives: set[str] = set()
    manifest_paths = list((ROOT / 'data/processed').glob('lane_*/manifest.json'))
    indep = ROOT / 'outputs/road_training/lane_independent_kitti/blind/manifest.json'
    if indep.is_file():
        manifest_paths.append(indep)
    for mp in manifest_paths:
        data = json.loads(mp.read_text(encoding='utf-8'))
        for row in data.get('frames', []):
            for key in ('clip', 'drive'):
                val = row.get(key)
                if val:
                    excluded_drives.add(str(val))
            for key in ('source_file', 'frame', 'object_id'):
                val = row.get(key)
                if val:
                    excluded_frames.add(str(val).replace('.png', ''))
    return excluded_drives, excluded_frames


def sample_train_candidates(sample_limit: int) -> list[dict]:
    """Evenly sample KITTI train.txt frames across drives unused in lane blind sets."""
    train_ids = set((ROOT / 'data/processed/kitti_three_class_seed666/ImageSets/train.txt').read_text().split())
    excluded_drives, excluded_frames = load_excluded_drives_and_frames()
    by_drive: dict[str, list[dict]] = defaultdict(list)
    with (ROOT / 'outputs/sequence_audit/current_split/frame_mapping.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            oid = row['object_id']
            drive = row['drive']
            if oid not in train_ids or oid in excluded_frames or drive in excluded_drives:
                continue
            by_drive[drive].append({'frame': oid, 'drive': drive, 'raw_frame': int(row['raw_frame'])})

    for drive in by_drive:
        by_drive[drive].sort(key=lambda r: r['raw_frame'])

    selected: list[dict] = []
    drives = sorted(by_drive)
    for round_idx in range(4):
        for drive in drives:
            items = by_drive[drive]
            if not items:
                continue
            step = max(1, len(items) // 4)
            pos = min(len(items) - 1, round_idx * step)
            cand = items[pos]
            if cand not in selected:
                selected.append(cand)
            if len(selected) >= sample_limit:
                return selected
    return selected


def edge_score(lines: list[dict], width: int) -> float:
    """Rank frames with >=2 lines concentrated near left/right road edges highest."""
    if not lines:
        return 0.0
    xs = [float(pt[0]) / max(1.0, float(width)) for line in lines for pt in line['points']]
    edge_dist = float(np.mean([abs(x - 0.5) for x in xs])) if xs else 0.0
    return (2.0 if len(lines) >= 2 else 0.5) + edge_dist + 0.1 * len(lines)


def build_html(entries: list[dict], manifest_sha256: str) -> str:
    payload = json.dumps({'manifest_sha256': manifest_sha256, 'entries': entries}, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>KITTI Train Curb Negative Review ({len(entries)} candidates)</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 20px; background: #111; color: #eee; }}
  .bar {{ position: sticky; top: 0; background: #1b1b1b; padding: 12px 16px; border-bottom: 1px solid #333; display: flex; gap: 12px; align-items: center; z-index: 10; }}
  button {{ padding: 8px 14px; border-radius: 6px; border: none; cursor: pointer; font-weight: 600; }}
  .primary {{ background: #2dd4bf; color: #0b1314; }}
  .secondary {{ background: #334155; color: #eee; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 14px; margin-top: 16px; }}
  .card {{ background: #1b1b1b; border: 2px solid #2e2e2e; border-radius: 8px; padding: 10px; }}
  .card.checked {{ border-color: #2dd4bf; }}
  .card img {{ width: 100%; border-radius: 4px; display: block; }}
  .meta {{ display: flex; justify-content: space-between; align-items: center; margin-top: 8px; font-size: 13px; }}
</style>
</head>
<body>
<div class="bar">
  <strong>KITTI Train 无标线路牙负样本快筛（共 {len(entries)} 张，严格来自 train.txt）</strong>
  <span id="count">已勾选：0</span>
  <button class="secondary" onclick="selectAll(true)">全选</button>
  <button class="secondary" onclick="selectAll(false)">全不选</button>
  <button class="primary" onclick="exportJson()">导出 annotations.json</button>
</div>
<p style="color:#aaa;font-size:13px;">勾选<strong>确认无车道线涂装、误把路牙/路面边缘检成线</strong>的图片，点“导出 annotations.json”即可直接用于解冻微调负样本。</p>
<div class="grid" id="grid"></div>
<script>
const DATA = {payload};
const grid = document.getElementById('grid');
function updateCount() {{
  const n = document.querySelectorAll('input[type=checkbox]:checked').length;
  document.getElementById('count').textContent = '已勾选：' + n;
}}
function selectAll(flag) {{
  document.querySelectorAll('input[type=checkbox]').forEach(cb => {{
    cb.checked = flag;
    cb.closest('.card').classList.toggle('checked', flag);
  }});
  updateCount();
}}
DATA.entries.forEach((e, idx) => {{
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = `
    <img src="${{e.image}}" loading="lazy">
    <div class="meta">
      <label><input type="checkbox" data-frame="${{e.frame}}"> #${{idx + 1}} <b>${{e.frame}}</b> (${{e.drive}}) · 检出 ${{e.detected_lines}} 条</label>
    </div>`;
  const cb = card.querySelector('input');
  cb.addEventListener('change', () => {{ card.classList.toggle('checked', cb.checked); updateCount(); }});
  grid.appendChild(card);
}});
function exportJson() {{
  const frames = {{}};
  document.querySelectorAll('input[type=checkbox]:checked').forEach(cb => {{
    frames[cb.dataset.frame] = {{ reviewed: true, lines: [] }};
  }});
  const out = {{ manifest_sha256: DATA.manifest_sha256, scope: 'unmarked_curb_negatives_train_only', frames }};
  const blob = new Blob([JSON.stringify(out, null, 2) + '\\n'], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'annotations.json';
  a.click();
}}
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sample-limit', type=int, default=120)
    ap.add_argument('--top-k', type=int, default=60)
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/road_training/kitti_curb_negative_candidates')
    args = ap.parse_args()

    out_dir = args.output.resolve()
    if out_dir.exists():
        raise FileExistsError(out_dir)

    candidates = sample_train_candidates(args.sample_limit)
    detector = ClrernetLaneDetector()
    img_root = ROOT / 'data/processed/kitti_three_class_seed666/training/image_2'

    scored = []
    for idx, item in enumerate(candidates, 1):
        src = img_root / f"{item['frame']}.png"
        image = cv2.imread(str(src))
        if image is None:
            continue
        res = detector.detect(image)
        if not res['lines']:
            continue
        scored.append((edge_score(res['lines'], image.shape[1]), item, image, res))
        if idx % 20 == 0 or idx == len(candidates):
            print(f'[mine] scanned {idx}/{len(candidates)}, fired={len(scored)}', flush=True)

    scored.sort(key=lambda x: x[0], reverse=True)
    kept = scored[: args.top_k]

    (out_dir / 'images').mkdir(parents=True)
    manifest_entries = []
    for sc, item, image, res in kept:
        fid = item['frame']
        rel_img = f'images/{fid}.jpg'
        vis = draw_lane_geometry(image, res)
        cv2.imwrite(str(out_dir / rel_img), vis)
        manifest_entries.append({
            'frame': fid,
            'drive': item['drive'],
            'raw_frame': item['raw_frame'],
            'image': rel_img,
            'image_sha256': _sha256(out_dir / rel_img),
            'source_file': f'{fid}.png',
            'detected_lines': len(res['lines']),
            'curb_rank_score': round(sc, 4),
        })

    manifest_path = out_dir / 'manifest.json'
    manifest_path.write_text(
        json.dumps({'scope': 'KITTI train.txt only, blind drives excluded', 'frames': manifest_entries}, indent=2) + '\n',
        encoding='utf-8',
    )
    m_sha = _sha256(manifest_path)
    (out_dir / 'index.html').write_text(build_html(manifest_entries, m_sha), encoding='utf-8')
    print(f'[mine done] scanned={len(candidates)} fired={len(scored)} saved={len(manifest_entries)} -> {out_dir}')


if __name__ == '__main__':
    main()

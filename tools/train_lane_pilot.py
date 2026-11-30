#!/usr/bin/env python3
"""Train the lane head on local sparse masks and evaluate a separate clip."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from check_lane_clip import REPORTS, REVIEWED_MARKINGS, ROOT
from evaluate_lane_error_examples import REFERENCES
from src.models.road_pilot_net import RoadPilotNet

PILOT = ROOT / 'data/processed/company_lane_pilot_v7'
HOLDOUT = ROOT / 'data/processed/lane_crossclip_development'
INPUT_SIZE = (320, 180)
THRESHOLD = .5

# Reviewed stretches of arrows, curbs and guardrail on the training images.
TRAIN_BACKGROUND = {
    'frame_000428': [[(496, 390), (512, 435)], [(95, 444), (170, 400)]],
    'frame_000000': [[(150, 354), (201, 331)], [(743, 320), (784, 326)]],
    'frame_002549': [[(325, 404), (352, 375)], [(134, 399), (207, 366)], [(640, 376), (665, 353)]],
    'frame_002569': [[(745, 368), (795, 388)]],
    'frame_002689': [[(454, 389), (446, 446)], [(85, 462), (192, 393)]],
    '2026-08-26-16-44-44_frame_001595': [[(182, 379), (285, 325)], [(490, 357), (510, 371)]],
    '2026-08-26-16-28-35_frame_002310': [[(171, 362), (216, 346)]],
}

# Fixed visual background references for the external clip. All remaining
# regions are ignored. Frame 002400 has only a background reference.
EVAL_BACKGROUND = {
    'frame_000400': [[(420, 412), (519, 386)], [(692, 340), (761, 365)], [(702, 322), (740, 325)]],
    'frame_000900': [[(405, 431), (506, 451)], [(443, 375), (500, 379)], [(696, 371), (737, 374)]],
    'frame_001400': [[(463, 382), (561, 407)], [(82, 439), (163, 422)], [(694, 405), (771, 423)]],
    'frame_001900': [[(656, 384), (748, 447)], [(234, 440), (305, 411)], [(526, 430), (573, 450)]],
    'frame_002400': [[(435, 435), (544, 431)]],
    'frame_002800': [[(431, 437), (531, 447)], [(464, 359), (484, 360)]],
}


def read_image(path, hashes):
    payload = read_input(path, hashes)
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (540, 960):
        raise ValueError(f'Expected a 960 by 540 image: {path}')
    return image


def model_input(image):
    resized = cv2.resize(image, INPUT_SIZE, interpolation=cv2.INTER_AREA)
    return torch.from_numpy(resized[:, :, ::-1].transpose(2, 0, 1).copy()).float() / 255


def trace(mask, marks, value, width):
    for points in marks:
        cv2.polylines(mask, [np.asarray(points, np.int32)], False, value, width)


def read_input(path, hashes):
    path = path.resolve()
    if ROOT not in path.parents:
        raise ValueError(f'Input escapes Song: {path}')
    payload = path.read_bytes()
    hashes[str(path.relative_to(ROOT))] = hashlib.sha256(payload).hexdigest()
    return payload


def load_samples():
    hashes = {}
    frames = json.loads(read_input(PILOT / 'manifest.json', hashes))['frames']
    train = []
    for row in frames:
        frame = row['folder']
        folder = PILOT / frame
        image = read_image(folder / 'image.jpg', hashes)
        label = folder / 'lane_geometry.png'
        payload = read_input(label, hashes)
        mask = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.shape != image.shape[:2] or not np.isin(mask, (0, 1, 255)).all():
            raise ValueError(f'Invalid lane mask: {label}')
        cleaned = mask.copy()
        payload = read_input(folder / 'ignore.png', hashes)
        ignore = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
        if ignore is None or ignore.shape != mask.shape or np.any(mask[ignore > 0] != 255):
            raise ValueError(f'Invalid ignore mask: {frame}')
        background = np.zeros_like(mask)
        trace(background, TRAIN_BACKGROUND.get(frame, []), 1, 7)
        corrected = frame == 'frame_002549'
        if corrected:
            # This reviewed arrow stroke was incorrectly marked as lane in the old mask.
            trace(background, [[(324, 414), (364, 382), (413, 345)], [(61, 450), (165, 393), (269, 337)]], 1, 11)
        available = (cleaned != 1) | (background.astype(bool) & corrected)
        cleaned[(background > 0) & available & (ignore == 0)] = 0
        if corrected:
            trace(cleaned, [points for kind, _, points in REFERENCES[frame][1] if kind == 'lane'], 1, 5)
            cleaned[ignore > 0] = 255
        train.append((frame, model_input(image), mask, cleaned))

    train_hashes = set(hashes.values())
    holdout_manifest = json.loads(read_input(HOLDOUT / 'manifest.json', hashes))
    holdout = []
    for row in holdout_manifest['frames']:
        frame = row['frame']
        path = HOLDOUT / row['view_image']
        image = read_image(path, hashes)
        image_hash = hashes[str(path.resolve().relative_to(ROOT))]
        if image_hash in train_hashes or image_hash != row['view_image_sha256']:
            raise ValueError(f'Unexpected evaluation image: {frame}')
        mask = np.full(image.shape[:2], 255, np.uint8)
        trace(mask, EVAL_BACKGROUND[frame], 0, 5)
        trace(mask, REVIEWED_MARKINGS[frame], 1, 5)
        holdout.append((frame, image, mask))
    return train, holdout, hashes


def render_report(records):
    runs = records['runs']
    metric_rows = ''.join(
        f'<tr><th scope="row">{label}</th><td>{runs["control"][key]:.1%}</td><td>{runs["revised"][key]:.1%}</td></tr>'
        for key, label in (('f1', 'F1'), ('positive_recall', '已标车道线召回率'),
                           ('background_false_positive_rate', '已标背景误报率'))
    )
    cards = []
    for row in runs['revised']['frames']:
        frame = html.escape(row['frame'], quote=True)
        panels = ''.join(
            f'<figure><figcaption>{label}</figcaption><img loading="lazy" '
            f'src="{frame}_{run}.jpg" alt="{label}的车道线概率热图"></figure>'
            for run, label in (('reference', '已复核像素'), ('control', '原标注训练'), ('revised', '修订标注与增强'))
        )
        cards.append(f'<section><h2>{frame}</h2><div class="panels">{panels}</div></section>')
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>车道线训练对照</title>
<style>
body{{font:17px/1.65 system-ui;max-width:1360px;margin:24px auto;padding:0 20px;color:#17233b}}
table{{border-collapse:collapse}} th,td{{padding:8px 16px;border-bottom:1px solid #dce4ed;text-align:left}}
section{{border-top:1px solid #dce4ed;margin-top:20px}}
.panels{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
figure{{margin:0}} img{{display:block;width:100%;height:auto}}
@media(max-width:760px){{.panels{{grid-template-columns:1fr}}}}
</style><h1>车道线训练对照</h1>
<p>同一网络、随机种子和训练轮数。每组用 {len(records['training_frames'])} 张 Song 图像训练 {records['epochs_per_run']} 轮，
在另一片段的 6 张图上以 0.5 概率阈值评估。修订组加入了路沿、护栏和箭头笔画等负标注，以及翻转和亮度增强。</p>
<table><thead><tr><th>稀疏标注像素</th><th>原标注训练</th><th>修订标注与增强</th></tr></thead><tbody>{metric_rows}</tbody></table>
<p>参考图中绿色为车道线，粉色为背景。预测热图中暖色表示较高的车道线概率。指标仅覆盖已复核像素。</p>
{''.join(cards)}
<p><a href="report.json">逐帧统计与输入记录</a> · <a href="../lane_detection_current/index.html">返回车道线结果</a></p></html>
'''


def fit(train, improved, epochs):
    torch.manual_seed(666)
    model = RoadPilotNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    images = torch.stack([item[1] for item in train])
    labels = torch.tensor(np.stack([
        cv2.resize(item[3 if improved else 2], INPUT_SIZE, interpolation=cv2.INTER_NEAREST)
        for item in train
    ]))
    model.train()
    history = []
    for epoch in range(epochs):
        epoch_losses = []
        for idx in torch.randperm(len(images)).split(5):
            batch, target = images[idx], labels[idx]
            if improved:
                if epoch % 2:
                    batch, target = batch.flip(-1), target.flip(-1)
                exposure = torch.empty((len(batch), 1, 1, 1)).uniform_(.85, 1.15)
                batch = (batch * exposure).clamp(0, 1)
            scores = model(batch)[:, 0]
            losses = [F.binary_cross_entropy_with_logits(scores[target == label],
                      torch.full_like(scores[target == label], label))
                      for label in (0, 1) if (target == label).any()]
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        history.append(sum(epoch_losses) / len(epoch_losses))
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f'{"revised labels" if improved else "control"} {epoch+1}/{epochs}: {history[-1]:.4f}', flush=True)
    return model.eval(), history


@torch.inference_mode()
def evaluate(model, holdout):
    counts = []
    overlays = []
    for frame, image, mask in holdout:
        probs = model(model_input(image)[None])[0, 0].sigmoid().numpy()
        native = cv2.resize(probs, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        positive = native >= THRESHOLD
        counts.append({'frame': frame, 'tp': int(np.count_nonzero(positive & (mask == 1))),
                       'fn': int(np.count_nonzero(~positive & (mask == 1))),
                       'fp': int(np.count_nonzero(positive & (mask == 0))),
                       'tn': int(np.count_nonzero(~positive & (mask == 0)))})
        overlays.append(cv2.addWeighted(image, .72,
                        cv2.applyColorMap((native * 255).astype(np.uint8), cv2.COLORMAP_TURBO), .28, 0))
    totals = {key: sum(item[key] for item in counts) for key in ('tp', 'fn', 'fp', 'tn')}
    tp, fn, fp, tn = (totals[key] for key in ('tp', 'fn', 'fp', 'tn'))
    return {'totals': totals, 'f1': 2*tp / max(1, 2*tp+fn+fp),
            'positive_recall': tp / (tp+fn), 'background_false_positive_rate': fp / (fp+tn),
            'frames': counts}, overlays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists() or args.epochs < 1:
        parser.error('Use a new road_training output directory and a positive epoch count')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(2)
    train, holdout, hashes = load_samples()
    runs = {}
    output.mkdir()
    for frame, image, mask in holdout:
        overlay = image.copy()
        overlay[mask == 1] = (80, 240, 85)
        overlay[mask == 0] = (200, 70, 235)
        if not cv2.imwrite(str(output / f'{frame}_reference.jpg'), overlay):
            raise OSError(f'Unable to write reference for {frame}')
    for name, improved in [('control', False), ('revised', True)]:
        model, loss = fit(train, improved, args.epochs)
        runs[name], overlays = evaluate(model, holdout)
        runs[name]['training_loss'] = loss
        checkpoint = output / f'{name}.pt'
        torch.save({'schema': 'song_lane_pilot_checkpoint_v1', 'state_dict': model.state_dict(),
                    'input_size': INPUT_SIZE, 'positive_threshold': THRESHOLD, 'epochs': args.epochs}, checkpoint)
        runs[name]['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        for (frame, _, _), overlay in zip(holdout, overlays):
            if not cv2.imwrite(str(output / f'{frame}_{name}.jpg'), overlay):
                raise OSError(f'Unable to write preview for {frame}')
    for path, digest in hashes.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Input changed while training: {path}')
    records = {'schema': 'song_lane_pilot_experiment_v1', 'device': 'cpu', 'epochs_per_run': args.epochs,
               'seed': 666, 'threshold': THRESHOLD, 'training_frames': [item[0] for item in train],
               'evaluation_clip': '2026-08-26-16-13-35', 'input_hashes': hashes,
               'trainer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'model_sha256': hashlib.sha256((ROOT / 'src/models/road_pilot_net.py').read_bytes()).hexdigest(),
               'evaluation_lane_traces': REVIEWED_MARKINGS, 'evaluation_background_traces': EVAL_BACKGROUND,
               'training_added_background_traces': TRAIN_BACKGROUND,
               'scope': 'Sparse reviewed pixels on a separate clip. Site independence is unverified.',
               'runs': runs}
    (output / 'report.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    (output / 'index.html').write_text(render_report(records))
    print(json.dumps({name: {key: row[key] for key in ('f1', 'positive_recall', 'background_false_positive_rate')}
                      for name, row in runs.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()

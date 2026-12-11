"""Learn visible markings as center peaks with regressed endpoints and curvature."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_lane_ground_motion import lightness, raw_lines, trim
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from evaluate_lane_holdout import MIN_LENGTH, OUTPUT as KITTI, ROOT, SIZE, counts, digest, dump, metrics, rasterize
from evaluate_lane_holdout import read_manifest
from evaluate_lane_release import REPORTS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, load_model
from train_visible_lane_segments import SEED, TOP, read_group, read_road_group, save_atomic
from ultralytics import YOLO


IMAGE_SIZE = (640, 256)
GRID = (IMAGE_SIZE[0]//4, IMAGE_SIZE[1]//4)
SCALE = np.float32([SIZE[0]/GRID[0], (SIZE[1]-TOP)/GRID[1]])
REG_SCALE = 64.
CHANNELS = 64 + 128 + 256
THRESHOLDS = (.1, .2, .35, .5, .65, .8)
OFFSETS = (0., .5, 1.)


class SegmentHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.BatchNorm2d(CHANNELS), nn.Conv2d(CHANNELS, 40, 1), nn.ReLU(),
                                      nn.Conv2d(40, 40, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(40, 40, 3, dilation=2, padding=2), nn.ReLU())
        self.center = nn.Conv2d(40, 1, 1)
        self.controls = nn.Conv2d(40, 6, 1)
        nn.init.constant_(self.center.bias, -2.2)

    def forward(self, data):
        encoded = self.features(data)
        return self.center(encoded)[:, 0], self.controls(encoded)


@torch.inference_mode()
def extract(backbone, image):
    crop = cv2.resize(image[TOP:], IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(crop).permute(2, 0, 1)[None].float().div_(255)
    fine, middle, coarse = backbone(tensor)[:3]
    return torch.cat((fine, F.interpolate(middle, size=fine.shape[-2:], mode='bilinear', align_corners=False),
                      F.interpolate(coarse, size=fine.shape[-2:], mode='bilinear', align_corners=False)), 1)[0].numpy()


def sample_controls(line):
    points = np.asarray(line, np.float32)
    cursor = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    controls = np.column_stack([np.interp(np.asarray(OFFSETS)*cursor[-1], cursor, axis) for axis in points.T])
    if tuple(controls[0, ::-1]) > tuple(controls[-1, ::-1]):
        controls = controls[::-1]
    return controls.astype(np.float32)


def targets(lines):
    heat = np.zeros(GRID[::-1], np.float32)
    regression = np.zeros((6, *GRID[::-1]), np.float32)
    for lane in lines:
        vertices = sample_controls(lane)
        center = (vertices[1] - (0, TOP)) / SCALE
        col, row = np.rint(center).astype(int)
        if not 0 <= col < GRID[0] or not 0 <= row < GRID[1]:
            continue
        for yy in range(max(0, row-2), min(GRID[1], row+3)):
            for xx in range(max(0, col-2), min(GRID[0], col+3)):
                strength = 1. if (yy, xx) == (row, col) else .80 * np.exp(-.5 * ((xx-col)**2 + (yy-row)**2))
                if strength > heat[yy, xx]:
                    heat[yy, xx] = strength
                    origin = np.array([xx, yy], np.float32)*SCALE + (0, TOP)
                    regression[:, yy, xx] = ((vertices-origin)/REG_SCALE).ravel()
    return heat, regression


def cache(backbone, rows, path):
    data, heat, coordinates = [], [], []
    features = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16,
                                        shape=(2*len(rows), CHANNELS, *GRID[::-1]))
    for index, row in enumerate(rows):
        image = row['pixels']
        gain = .8 if index % 2 else 1.16
        pixels = np.clip(image.astype(np.float32)*gain, 0, 255).astype(np.uint8)
        flipped = [[[SIZE[0]-1-x, y] for x, y in line] for line in row['lines']]
        for view, im, lines in ((0, image, row['lines']), (1, cv2.flip(pixels, 1), flipped)):
            features[2*index+view] = extract(backbone, im)
            center, endpoints = targets(lines)
            heat.append(center)
            coordinates.append(endpoints)
            data.append(row.get('supervision') != 'positive_only')
        if (index+1) % 20 == 0:
            print(f'Encoded {index+1}/{len(rows)} frames', flush=True)
    features.flush()
    return features, torch.from_numpy(np.stack(heat)), torch.from_numpy(np.stack(coordinates)), torch.tensor(data)


def train_epoch(head, optimizer, features, heats, coordinates, complete):
    head.train()
    collected = []
    for index in torch.randperm(len(features)).split(6):
        sample = torch.from_numpy(features[index.tolist()]).float()
        logit, vector = head(sample)
        heat = heats[index]
        probability = logit.sigmoid()
        center = heat == 1.
        observed_negative = ~center & complete[index, None, None]
        positive_loss = F.softplus(-logit[center]) * (1.-probability[center]).square()
        weights = torch.where(complete[index], 1., .25)[:, None, None].expand_as(heat)
        missed = (positive_loss * weights[center]).sum() / weights[center].sum().clamp_min(1.)
        false = (F.softplus(logit[observed_negative]) * probability[observed_negative].square()
                 * (1.-heat[observed_negative]).pow(4.)).sum() / center.sum().clamp_min(1.)
        support = heat >= .25
        estimate = vector.permute(0, 2, 3, 1)[support]
        expected = coordinates[index].permute(0, 2, 3, 1)[support]
        distances = F.smooth_l1_loss(estimate, expected, reduction='none', beta=.18).mean(axis=1)
        regression_weights = weights[support] * heat[support]
        error = (distances * regression_weights).sum() / regression_weights.sum().clamp_min(1.)
        loss = missed + false + 2.5*error
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        collected.append(loss.item())
    return sum(collected)/len(collected)


@torch.inference_mode()
def proposals(head, features):
    head.eval()
    output = []
    for array in features:
        logits, regression = head(torch.from_numpy(array).float()[None])
        heat = logits.sigmoid()[0].numpy()
        maxima = cv2.dilate(heat, np.ones((3, 3), np.uint8))
        peaks = np.argwhere((heat == maxima) & (heat >= THRESHOLDS[0]))
        candidates = []
        for row, col in sorted(peaks, key=lambda point: heat[tuple(point)], reverse=True)[:50]:
            origin = np.array([col, row])*SCALE + (0, TOP)
            control = regression[0, :, row, col].numpy().reshape(3, 2)*REG_SCALE + origin
            control = np.clip(control, 0, np.asarray(SIZE)-1)
            if np.linalg.norm(np.diff(control, axis=0), axis=1).sum() >= MIN_LENGTH:
                candidates.append({'points': control.tolist(), 'confidence': float(heat[row,col])})
        output.append(candidates)
    return output


def score(rows, predictions, threshold):
    grouped, frames = defaultdict(Counter), {}
    for row, lines in zip(rows, predictions, strict=True):
        keep = [candidate['points'] for candidate in lines if candidate['confidence'] >= threshold]
        measured = counts(rasterize(keep), row['reference'])
        grouped[row['lighting']].update(measured)
        frames[row['frame']] = {'lighting': row['lighting'], 'counts': measured, 'predictions': keep}
    return {'metrics': {name: metrics(values) for name, values in grouped.items()}, 'frames': frames}


def cutoff(measured):
    scores = [value['f1'] or 0 for value in measured.values()]
    return min(scores), sum(scores), -sum(v['fp'] for v in measured.values())


def train_model(backbone, train, validation, epochs, output, label):
    torch.manual_seed(SEED)
    head = SegmentHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    validation_features = [extract(backbone, row['pixels']) for row in validation]
    trials, losses, best, selected = [], [], None, None
    with TemporaryDirectory(dir=output, prefix='feature-cache-') as location:
        features, heat, coordinates, complete = cache(backbone, train, Path(location)/'features.npy')
        for epoch in range(1, max(epochs)+1):
            losses.append(train_epoch(head, optimizer, features, heat, coordinates, complete))
            print(f'{label} epoch {epoch}/{max(epochs)} loss={losses[-1]:.4f}', flush=True)
            if epoch not in epochs:
                continue
            decoded = proposals(head, validation_features)
            for threshold in THRESHOLDS:
                trial = {'epoch': epoch, 'threshold': threshold, 'validation': score(validation, decoded, threshold)['metrics']}
                quality = cutoff(trial['validation'])
                trials.append(trial)
                if best is None or quality > best:
                    selected, best = trial, quality
                    save_atomic(output/f'{label}.pt', {'weights': head.state_dict(), **trial})
                    (output/f'{label}_selection.json').write_text(dump(selected))
        del features
    return {'selected': selected, 'trials': trials, 'losses': losses, 'samples': len(train),
            'weights_sha256': digest(output/f'{label}.pt')}


def evaluate(row_group, backbone, head, model, segmenter, classes, selection):
    encoded = [extract(backbone, row['pixels']) for row in row_group]
    result = score(row_group, proposals(head, encoded), selection['threshold'])
    baseline = []
    for row in row_group:
        image = row['pixels']
        mask, _ = mask_vehicles(segmenter, image, classes)
        baseline.append([{**line, 'confidence': 1.} for line in trim(raw_lines(model, image), lightness(image),
                                                                    mask, 8, .75, 4)])
    return {'segment_head': result, 'fixed_clrernet': score(row_group, baseline, .5)}


def load_sets(train_paths, test_paths, weak_path):
    entries, fingerprint = read_manifest()
    train = read_group(KITTI/'blind', entries, KITTI/'annotations_assistant_audit_v2.json', fingerprint)
    day, night = (read_road_group(REPORTS/f'lane_release_{name}_roads') for name in ('day','night'))
    night_first = min(row['clip'] for row in night)
    train.extend(row for row in night if row['clip'] == night_first)
    train.extend(row for path in train_paths for row in read_road_group(path))
    validation = [{**row, 'lighting': 'day'} for row in day]
    validation.extend({**row, 'lighting': 'night'} for row in night if row['clip'] != night_first)
    weak = read_road_group(weak_path) if weak_path else []
    if any(row.get('supervision') != 'positive_only' for row in weak):
        raise ValueError('Weak supervision must mark unannotated areas as unknown')
    tests = {path.name: read_road_group(path) for path in test_paths}
    pool = train + weak
    for field in ('source_sha256','image_sha256'):
        seen = {row[field] for row in pool}
        if len(seen) != len(pool) or seen & {row[field] for row in validation}:
            raise ValueError(f'Training or validation repeats {field}')
        seen |= {row[field] for row in validation}
        if any(seen & {row[field] for row in rows} for rows in tests.values()):
            raise ValueError(f'Test images overlap {field}')
    clips = {row.get('clip',row.get('drive')) for row in pool}
    validation_clips = {row['clip'] for row in validation} - {'KITTI Object testing'}
    if clips & validation_clips or any((clips|validation_clips) & {row['clip'] for row in values} for values in tests.values()):
        raise ValueError('Clip leakage across train, validation or test')
    return train, weak, validation, tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, nargs='+', type=Path)
    parser.add_argument('--test', required=True, nargs='+', type=Path)
    parser.add_argument('--weak', type=Path)
    parser.add_argument('--epochs', type=int, nargs='+', default=(10, 18))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    inputs = [*args.train,*args.test] + ([args.weak] if args.weak else [])
    if output.parent != REPORTS or output.exists() or any(not path.resolve().is_relative_to(ROOT) for path in inputs):
        parser.error('Use Song data and a new output under road_training')
    if min(args.epochs) < 1:
        parser.error('Epochs must be positive')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    train, weak, validation, tests = load_sets(args.train, args.test, args.weak)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    output.mkdir()
    name = 'manual_and_weak' if weak else 'manual'
    result = train_model(model.backbone, train+weak, validation, args.epochs, output, name)
    head = SegmentHead()
    saved = torch.load(output/f'{name}.pt', map_location='cpu', weights_only=True)
    head.load_state_dict(saved['weights'])
    checks = {dataset: evaluate(rows, model.backbone, head, model, segmenter, classes, saved)
              for dataset, rows in tests.items()}
    report = {'mode': name, 'manual_frames': len(train), 'weak_frames': len(weak), 'seed': SEED,
              'training': result, 'tests': checks, 'weights_sha256': digest(WEIGHTS),
              'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS),
              'input_digests': {str(path.resolve().relative_to(ROOT)): {kind: digest(path/f'{kind}.json')
                                                                       for kind in ('manifest','annotations')}
                                for path in inputs}}
    (output/'report.json').write_text(dump(report))
    print(dump({name: {method: value['metrics'] for method, value in data.items()} for name, data in checks.items()}))


if __name__ == '__main__':
    main()

"""Train a visible-paint head on frozen CULane features and score line segments."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_lane_holdout import (MIN_LENGTH, OUTPUT as KITTI, ROOT, SIZE, counts, digest, dump, metrics,
                                   rasterize, read_manifest)
from evaluate_lane_release import REPORTS
from run_clrernet_cpu import WEIGHTS, load_model


INPUT_SIZE = (640, 256)
TOP = 150
CHANNELS = 32 + 64 + 128
EPOCHS = (12, 24, 40)
THRESHOLDS = (.30, .40, .50, .60, .70)
SEED = 666


def read_group(folder, entries, labels, fingerprint):
    ground_truth = json.loads(labels.read_bytes())
    if (ground_truth['manifest_sha256'] != fingerprint
            or set(ground_truth['frames']) != {entry['frame'] for entry in entries}):
        raise ValueError(f'Manifest and labels differ: {labels}')
    group = []
    for entry in entries:
        frame = entry['frame']
        image_path = folder / entry['image']
        truth = ground_truth['frames'][frame]
        if truth['reviewed'] is not True or digest(image_path) != entry['image_sha256']:
            raise ValueError(f'Unreviewed or changed frame: {frame}')
        image = cv2.imread(str(image_path))
        if image is None or image.shape[1::-1] != SIZE:
            raise ValueError(f'Unexpected image dimensions: {image_path}')
        lines = truth['lines']
        reference = rasterize(lines)
        if len(reference) != len(lines):
            raise ValueError(f'Too-short reference line: {frame}')
        group.append({**entry, 'pixels': image, 'lines': lines, 'reference': reference})
    return group


def read_road_group(folder):
    manifest = folder / 'manifest.json'
    return read_group(folder, json.loads(manifest.read_bytes())['frames'], folder / 'annotations.json',
                      digest(manifest))


@torch.no_grad()
def extract(backbone, image):
    crop = cv2.resize(image[TOP:], INPUT_SIZE, interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(crop).permute(2, 0, 1)[None].float().div_(255)
    fine, middle, coarse = backbone(tensor)[:3]
    return torch.cat((fine, F.interpolate(middle, size=fine.shape[-2:], mode='bilinear', align_corners=False),
                      F.interpolate(coarse, size=fine.shape[-2:], mode='bilinear', align_corners=False)), 1)[0]


def target_mask(lines, size):
    canvas = np.zeros(SIZE[::-1], np.uint8)
    paths = [np.rint(line).astype(np.int32) for line in lines]
    for thickness, value in ((17, 255), (6, 1)):
        if paths:
            cv2.polylines(canvas, paths, False, value, thickness)
    return torch.from_numpy(cv2.resize(canvas[TOP:], size, interpolation=cv2.INTER_NEAREST))


def fit_epoch(head, optimizer, features, targets):
    head.train()
    losses = []
    for index in torch.randperm(len(features)).split(4):
        batch = torch.from_numpy(features[index.tolist()]).float()
        logits = head(batch)[:, 0]
        target = targets[index]
        positive, negative = logits[target == 1], logits[target == 0]
        background = F.softplus(negative)
        terms = [(.5 * background.mean() + .5 * background.topk(
            max(1, background.numel() // 10), sorted=False).values.mean())]
        if positive.numel():
            terms.append(F.softplus(-positive).mean())
        loss = torch.stack(terms).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)


def decode(probability, threshold):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (probability >= threshold).astype(np.uint8), connectivity=8)
    height, width = probability.shape
    scale = np.asarray([SIZE[0] / width, (SIZE[1] - TOP) / height])
    predictions = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 7 or max(w, h) < 5:
            continue
        local_y, local_x = np.nonzero(labels[y:y+h, x:x+w] == index)
        xy = np.column_stack((local_x+x, local_y+y)) * scale
        projected = (xy - xy.mean(axis=0))
        _, spread, projections = np.linalg.svd(projected, full_matrices=False)
        if spread[0] < 1.7 * max(spread[1], 1.):
            continue
        along = projected @ projections[0]
        bins = np.floor((along - along.min()) / 5).astype(int)
        points = [xy[bins == cell].mean(axis=0) for cell in np.unique(bins)]
        if len(points) < 2:
            continue
        coordinates = np.asarray(points) + (0, TOP)
        if np.linalg.norm(np.diff(coordinates, axis=0), axis=1).sum() >= MIN_LENGTH:
            predictions.append(coordinates.tolist())
    return predictions


@torch.inference_mode()
def probabilities(head, features):
    head.eval()
    return [head(tensor[None])[0, 0].sigmoid().numpy() for tensor in features]


def score(group, probabilities_by_frame, threshold):
    totals, frames = Counter(), {}
    for row, probability in zip(group, probabilities_by_frame, strict=True):
        prediction = decode(probability, threshold)
        values = counts(rasterize(prediction), row['reference'])
        totals.update(values)
        frames[row['frame']] = {'prediction': prediction, **values}
    return {'metrics': metrics(totals), 'frames': frames}


def head_model():
    return nn.Sequential(nn.BatchNorm2d(CHANNELS), nn.Conv2d(CHANNELS, 24, 1), nn.ReLU(),
                         nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 1))


def road_style(image, generator):
    height, width = image.shape[:2]
    x = np.linspace(0., 1., width, dtype=np.float32)[None, :]
    y = np.linspace(0., 1., height, dtype=np.float32)[:, None]
    pixels = image.astype(np.float32) / 255.
    pixels = np.power(pixels, generator.uniform(.90, 1.65)) * generator.uniform(.50, .92)
    pixels *= generator.uniform(.88, 1.10, size=3).astype(np.float32)
    luminance = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)[..., None]
    desaturation = generator.uniform(.10, .45)
    pixels = (1 - desaturation) * pixels + desaturation * luminance
    for _ in range(2):
        center = generator.uniform(.20, .80)
        sigma = .025 + .065 * y
        reflected = np.exp(-.5 * ((x - center) / sigma)**2)
        reflected *= np.clip((y - .45) / .20, 0, 1) * np.exp(-1.8 * np.maximum(y - .60, 0))
        color = np.asarray((.65, .83, 1.) if generator.random() < .6 else (1., .88, .74), np.float32)
        pixels += reflected[..., None] * color * generator.uniform(.05, .17)
    pixels = cv2.GaussianBlur(pixels, (0, 0), generator.uniform(.35, .90))
    return (np.clip(pixels, 0, 1) * 255).astype(np.uint8)


def cache_training_set(backbone, train, filename, augmentation):
    grid = (INPUT_SIZE[1] // 2, INPUT_SIZE[0] // 2)
    views = 2 if augmentation == 'original' else 3
    cache_type = np.float32 if augmentation == 'original' else np.float16
    features = np.lib.format.open_memmap(filename, mode='w+', dtype=cache_type,
                                        shape=(views * len(train), CHANNELS, *grid))
    masks = []
    generator = np.random.default_rng(SEED)
    for index, row in enumerate(train):
        image = row['pixels']
        offset = views * index
        features[offset] = extract(backbone, image).numpy()
        target = target_mask(row['lines'], grid[::-1])
        gain = 0.76 if index % 2 else 1.22
        flipped = cv2.flip(np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8), 1)
        features[offset + 1] = extract(backbone, flipped).numpy()
        masks.extend((target, target.flip(-1)))
        if views == 3:
            if augmentation == 'road_style':
                changed = road_style(image, generator)
            else:
                gain = generator.uniform(.65, 1.30)
                changed = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            features[offset + 2] = extract(backbone, changed).numpy()
            masks.append(target)
        if (index + 1) % 10 == 0:
            print(f'cached {index + 1}/{len(train)} originals', flush=True)
    features.flush()
    return features, torch.stack(masks)


def train_head(backbone, train, validation, output, augmentation, epochs):
    validation_features = {name: [extract(backbone, row['pixels']) for row in rows]
                           for name, rows in validation.items()}
    head = head_model()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    trials, loss_trace, best, selected = [], [], None, None
    output.mkdir()
    with TemporaryDirectory(dir=REPORTS, prefix='lane_training_cache_') as cache:
        features, targets = cache_training_set(backbone, train, Path(cache)/'road_features.npy', augmentation)
        for epoch in range(1, max(epochs)+1):
            loss_trace.append(fit_epoch(head, optimizer, features, targets))
            if epoch % 4 == 0:
                print(f'epoch {epoch}/{max(epochs)} loss={loss_trace[-1]:.4f}', flush=True)
            if epoch not in epochs:
                continue
            chances = {name: probabilities(head, tensors) for name, tensors in validation_features.items()}
            for threshold in THRESHOLDS:
                checks = {name: score(rows, chances[name], threshold) for name, rows in validation.items()}
                values = {name: result['metrics'] for name, result in checks.items()}
                results = [value['f1'] or 0. for value in values.values()]
                target = (min(results), sum(results), -sum(value['fp'] for value in values.values()))
                trial = {'epoch': epoch, 'threshold': threshold, 'metrics': values}
                trials.append(trial)
                if best is None or target > best:
                    best, selected = target, {**trial, 'groups': checks}
                    torch.save({'state_dict': head.state_dict(), 'epoch': epoch, 'threshold': threshold,
                                'backbone_sha256': digest(WEIGHTS)}, output/'head.pt')
        del features
    return selected, trials, loss_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--additional-train', type=Path, nargs='*', default=[],
                        help='Reviewed Song sets to include in training. They are ineligible for blind evaluation.')
    parser.add_argument('--augmentation', choices=('original', 'exposure_control', 'road_style'), default='original')
    parser.add_argument('--epochs', type=int, nargs='+', default=EPOCHS, help='Epochs eligible for validation selection')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new directory directly below outputs/road_training')
    if min(args.epochs) < 1:
        parser.error('Epochs must be positive')
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    backbone = model.backbone.eval()
    backbone.model.out_indices = (1, 2, 3, 4, 5)
    entries, fingerprint = read_manifest()
    train = read_group(KITTI/'blind', entries, KITTI/'annotations_assistant_audit_v2.json', fingerprint)
    day = read_road_group(REPORTS/'lane_release_day_roads')
    night = read_road_group(REPORTS/'lane_release_night_roads')
    night_clips = sorted({row['clip'] for row in night})
    train.extend(row for row in night if row['clip'] == night_clips[0])
    additional = [folder.resolve() for folder in args.additional_train]
    for folder in additional:
        if not folder.is_relative_to(ROOT):
            raise ValueError(f'Extra training data must be in Song: {folder}')
        train.extend(read_road_group(folder))
    validation = {'day': day, 'night': [row for row in night if row['clip'] in night_clips[1:]]}
    fingerprints = {row['source_sha256'] for row in train}
    if len(fingerprints) != len(train):
        raise ValueError('Training contains duplicate images')
    train_clips = {row.get('clip', row.get('drive')) for row in train} - {'KITTI Object testing'}
    if (fingerprints & {row['source_sha256'] for rows in validation.values() for row in rows}
            or train_clips & {row['clip'] for rows in validation.values() for row in rows}):
        raise ValueError('Training and validation share an image or a known clip')
    print(f'Training on {len(train)} full line annotations, augmentation={args.augmentation}.', flush=True)
    selected, trials, loss_trace = train_head(backbone, train, validation, output, args.augmentation, args.epochs)
    report = {'scope': 'Existing reviewed road frames used for parameter selection. Night clips share a collection. '
                       'Any additional training set listed here requires a separate holdout.',
              'augmentation': args.augmentation, 'epochs_tested': sorted(set(args.epochs)), 'seed': SEED,
              'additional_training_sets': {str(folder.relative_to(ROOT)): {
                  'manifest_sha256': digest(folder/'manifest.json'),
                  'annotations_sha256': digest(folder/'annotations.json')} for folder in additional},
              'training_frames': [row['frame'] for row in train],
              'training_clips': sorted(train_clips),
              'training_source_sha256': sorted(fingerprints),
              'validation_frames': {name: [row['frame'] for row in rows] for name, rows in validation.items()},
              'validation_source_sha256': {name: [row['source_sha256'] for row in rows] for name, rows in validation.items()},
              'loss_trace': loss_trace, 'trials': trials, 'selected': selected,
              'head_sha256': digest(output/'head.pt'), 'backbone_sha256': digest(WEIGHTS)}
    (output/'report.json').write_text(dump(report))
    print(dump({'epoch': selected['epoch'], 'threshold': selected['threshold'], **selected['metrics']}), end='')


if __name__ == '__main__':
    main()

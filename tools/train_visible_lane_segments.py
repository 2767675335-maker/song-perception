"""Train a visible-paint head on frozen CULane features and score line segments."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path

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
APPEARANCE_CHANNELS = 8
PYRAMID_CHANNELS = 64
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


def evenly_sample_clips(rows, limit):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['clip']].append(row)
    return [rows_for_clip[index] for rows_for_clip in grouped.values()
            for index in np.linspace(0, len(rows_for_clip)-1, min(limit, len(rows_for_clip)), dtype=int)]


@torch.no_grad()
def extract(backbone, image, local_appearance=False, neck=None):
    crop = cv2.resize(image[TOP:], INPUT_SIZE, interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(crop).permute(2, 0, 1)[None].float().div_(255)
    stages = backbone(tensor)
    fine, middle, coarse = stages[:3]
    grid = fine.shape[-2:]
    maps = [fine, F.interpolate(middle, size=grid, mode='bilinear', align_corners=False),
            F.interpolate(coarse, size=grid, mode='bilinear', align_corners=False)]
    if neck is not None:
        pyramid = neck(tuple(stages[-3:]))[0]
        maps.append(F.interpolate(pyramid, size=grid, mode='bilinear', align_corners=False))
    features = torch.cat(maps, dim=1)[0]
    return add_local_appearance(features, image) if local_appearance else features


def add_local_appearance(features, image):
    """Preserve native-resolution two-sided paint contrast alongside scene features."""
    lab = cv2.cvtColor(image[TOP:], cv2.COLOR_BGR2LAB).astype(np.float32) / 255.
    luminance, chroma_a, chroma_b = cv2.split(lab)
    mean = cv2.GaussianBlur(luminance, (0, 0), 4.)
    local_square = cv2.GaussianBlur(np.square(luminance), (0, 0), 4.)
    deviation = np.sqrt(np.maximum(0., local_square - np.square(mean)))
    height, width = luminance.shape
    border = 10
    padded = np.pad(luminance, border, mode='edge')
    channels = [luminance, chroma_a, chroma_b, luminance-mean, deviation]
    for distance in (2, 5, 10):
        response = np.zeros_like(luminance)
        diagonal = round(distance/np.sqrt(2.))
        for x, y in ((distance, 0), (0, distance), (diagonal, diagonal), (-diagonal, diagonal)):
            left = padded[border-y:border-y+height, border-x:border-x+width]
            right = padded[border+y:border+y+height, border+x:border+x+width]
            response = np.maximum(response, luminance-np.maximum(left, right))
        channels.append(response)
    grid = tuple(features.shape[-2:][::-1])
    appearance = [cv2.resize(channel, grid, interpolation=cv2.INTER_AREA) for channel in channels]
    return torch.cat((features, torch.from_numpy(np.stack(appearance))), dim=0)


def target_mask(lines, size, center_width=6):
    canvas = np.zeros(SIZE[::-1], np.uint8)
    paths = [np.rint(line).astype(np.int32) for line in lines]
    for thickness, value in ((17, 255), (center_width, 1)):
        if paths:
            cv2.polylines(canvas, paths, False, value, thickness)
    return torch.from_numpy(cv2.resize(canvas[TOP:], size, interpolation=cv2.INTER_NEAREST))


def fit_epoch(head, optimizer, features, targets, segment_weights=None):
    head.train()
    losses = []
    for index in torch.randperm(len(features)).split(4):
        batch = torch.from_numpy(features[index.tolist()]).float()
        logits = head(batch)[:, 0]
        target = targets[index]
        positive = logits[target == 1]
        weak = logits[target == 2]
        negative = logits[target == 0]
        background = F.softplus(negative)
        terms = []
        if background.numel():
            terms.append(.5 * background.mean() + .5 * background.topk(
                max(1, background.numel() // 10), sorted=False).values.mean())
        if positive.numel() or weak.numel():
            positive_loss = F.softplus(-positive)
            if segment_weights is not None:
                weights = segment_weights[index][target == 1]
                positive_loss = positive_loss * weights
            normalizer = max(1., positive.numel() + .35 * weak.numel())
            strength = 1. if positive.numel() else .35
            terms.append(strength * (positive_loss.sum() + .35 * F.softplus(-weak).sum()) / normalizer)
        if not terms:
            continue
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


def feature_channels(local_appearance, pyramid):
    return CHANNELS + APPEARANCE_CHANNELS * local_appearance + PYRAMID_CHANNELS * pyramid


def head_model(local_appearance=False, pyramid=False):
    channels = feature_channels(local_appearance, pyramid)
    return nn.Sequential(nn.BatchNorm2d(channels), nn.Conv2d(channels, 24, 1), nn.ReLU(),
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


def road_shadows(image, generator):
    height, width = image.shape[:2]
    x = np.linspace(0., 1., width, dtype=np.float32)[None, :]
    y = np.linspace(0., 1., height, dtype=np.float32)[:, None]
    shadow = np.ones((height, width), dtype=np.float32)
    for _ in range(3):
        center = generator.uniform(0., 1.)
        slope = generator.uniform(-1.4, 1.4)
        distance = np.abs(x - center - slope * (y - .65))
        boundary = generator.uniform(.02, .18) - distance
        inside = np.clip(boundary / generator.uniform(.004, .025) + .5, 0., 1.)
        shadow *= 1. - inside * generator.uniform(.20, .58)
    return np.clip(image * shadow[..., None], 0, 255).astype(np.uint8)


def training_targets(train, grid, views, center_width=6):
    masks = []
    for row in train:
        target = target_mask(row['lines'], grid[::-1], center_width)
        if row.get('supervision') == 'positive_only':
            target = torch.where(target == 1, 2, 255).to(torch.uint8)
        if views == 1:
            masks.append(target)
            continue
        masks.extend((target, target.flip(-1)))
        if views == 3:
            masks.append(target)
    return torch.stack(masks)


def short_segment_weights(train, size, views, center_width=6):
    result = []
    for row in train:
        weights = torch.ones(size[::-1], dtype=torch.float32)
        positive = torch.zeros_like(weights, dtype=torch.bool)
        if row.get('supervision') != 'positive_only':
            for line in row['lines']:
                length = np.linalg.norm(np.diff(np.asarray(line), axis=0), axis=1).sum()
                weight = float(np.clip(55./length, .50, 3.))
                mask = target_mask([line], size, center_width) == 1
                weights[mask & ~positive] = weight
                duplicate = mask & positive
                weights[duplicate] = torch.maximum(weights[duplicate], torch.tensor(weight))
                positive |= mask
        if positive.any():
            weights[positive] /= weights[positive].mean()
        result.append(weights)
        if views >= 2:
            result.append(weights.flip(-1))
        if views == 3:
            result.append(weights)
    return torch.stack(result)


def cache_training_set(backbone, train, filename, augmentation, local_appearance, neck):
    grid = (INPUT_SIZE[1] // 2, INPUT_SIZE[0] // 2)
    views = 1 if augmentation == 'compact' else 2 if augmentation == 'original' else 3
    cache_type = np.float32 if augmentation == 'original' else np.float16
    channels = feature_channels(local_appearance, neck is not None)
    features = np.lib.format.open_memmap(filename, mode='w+', dtype=cache_type,
                                        shape=(views * len(train), channels, *grid))
    generator = np.random.default_rng(SEED)
    for index, row in enumerate(train):
        image = row['pixels']
        offset = views * index
        features[offset] = extract(backbone, image, local_appearance, neck).numpy()
        if (index + 1) % 10 == 0:
            print(f'cached {index + 1}/{len(train)} originals', flush=True)
        if views == 1:
            continue
        gain = 0.76 if index % 2 else 1.22
        flipped = cv2.flip(np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8), 1)
        features[offset + 1] = extract(backbone, flipped, local_appearance, neck).numpy()
        if views == 3:
            if augmentation == 'road_style':
                changed = road_style(image, generator)
            elif augmentation == 'road_shadows':
                changed = road_shadows(image, generator)
            else:
                gain = generator.uniform(.65, 1.30)
                changed = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            features[offset + 2] = extract(backbone, changed, local_appearance, neck).numpy()
    features.flush()
    return features


def save_atomic(path, payload):
    temporary = path.with_suffix('.partial')
    torch.save(payload, temporary)
    temporary.replace(path)


def resume_or_cache(backbone, train, output, spec, neck=None):
    local_appearance = spec.get('local_appearance', False)
    cache = output/'features.npy'
    record = output/'training_spec.json'
    if record.exists() and json.loads(record.read_bytes()) != spec:
        raise ValueError('Training inputs differ from the saved run')
    if cache.exists() and not record.exists():
        raise ValueError('Existing feature cache has no training provenance')
    if not record.exists():
        with record.open('x') as stream:
            stream.write(dump(spec))
    if not cache.exists():
        staging = output/'features.partial.npy'
        features = cache_training_set(backbone, train, staging, spec['augmentation'], local_appearance, neck)
        del features
        staging.replace(cache)
    features = np.load(cache, mmap_mode='r')
    expected_views = 1 if spec['augmentation'] == 'compact' else 2 if spec['augmentation'] == 'original' else 3
    grid = (INPUT_SIZE[1] // 2, INPUT_SIZE[0] // 2)
    channels = feature_channels(local_appearance, neck is not None)
    if features.shape != (expected_views * len(train), channels, *grid):
        raise ValueError('Cached feature dimensions differ from the run')
    return features, training_targets(train, grid, expected_views, spec.get('center_width', 6))


def train_head(backbone, train, validation, output, spec, epoch_budget, neck):
    local_appearance = spec.get('local_appearance', False)
    validation_features = {name: [extract(backbone, row['pixels'], local_appearance, neck) for row in rows]
                           for name, rows in validation.items()}
    head = head_model(local_appearance, neck is not None)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    epochs = spec['epochs']
    trials, loss_trace, best, selected, first_epoch = [], [], None, None, 1
    features, targets = resume_or_cache(backbone, train, output, spec, neck)
    segment_weights = (short_segment_weights(train, tuple(targets.shape[-2:][::-1]), len(targets)//len(train),
                                             spec.get('center_width', 6))
                       if spec.get('short_segment_balance', False) else None)
    checkpoint = output/'resume.pt'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        head.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        first_epoch = state['epoch'] + 1
        trials, loss_trace, best, selected = state['trials'], state['loss_trace'], state['best'], state['selected']
    stop = min(max(epochs), first_epoch + epoch_budget - 1) if epoch_budget else max(epochs)
    for epoch in range(first_epoch, stop+1):
        loss_trace.append(fit_epoch(head, optimizer, features, targets, segment_weights))
        if epoch % 4 == 0:
            print(f'epoch {epoch}/{max(epochs)} loss={loss_trace[-1]:.4f}', flush=True)
        if epoch in epochs:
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
                    save_atomic(output/'head.pt', {'state_dict': head.state_dict(), 'epoch': epoch,
                                                   'local_appearance': local_appearance,
                                                   'pyramid': neck is not None,
                                                   'threshold': threshold, 'backbone_sha256': spec['backbone_sha256']})
        save_atomic(checkpoint, {'epoch': epoch, 'model': head.state_dict(), 'optimizer': optimizer.state_dict(),
                                 'rng': torch.get_rng_state(), 'trials': trials, 'loss_trace': loss_trace,
                                 'best': best, 'selected': selected})
    if stop < max(epochs):
        print(f'Saved epoch {stop}/{max(epochs)} in {checkpoint}', flush=True)
        return None, trials, loss_trace
    return selected, trials, loss_trace


def run_with_checkpoint(backbone, train, validation, output, spec, epoch_budget, report, neck=None):
    with (output/'.training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output/'report.json').exists():
            raise FileExistsError('Training has already finished')
        selected, trials, loss_trace = train_head(backbone, train, validation, output, spec, epoch_budget, neck)
        if selected is None:
            return
        report.update({'loss_trace': loss_trace, 'trials': trials, 'selected': selected,
                       'head_sha256': digest(output/'head.pt'), 'backbone_sha256': spec['backbone_sha256']})
        staging = output/'report.partial.json'
        staging.write_text(dump(report))
        staging.replace(output/'report.json')
        (output/'features.npy').unlink()
        (output/'resume.pt').unlink()
        print(dump({'epoch': selected['epoch'], 'threshold': selected['threshold'], **selected['metrics']}), end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--additional-train', type=Path, nargs='*', default=[],
                        help='Reviewed Song sets to include in training. They are ineligible for blind evaluation.')
    parser.add_argument('--additional-weak', type=Path, nargs='*', default=[],
                        help='Positive-only training sets with unlabeled background ignored')
    parser.add_argument('--weak-per-clip', type=int, default=0,
                        help='Maximum evenly spaced weak frames per clip, or zero to use every frame')
    parser.add_argument('--augmentation',
                        choices=('original', 'exposure_control', 'road_style', 'road_shadows', 'compact'),
                        default='original')
    parser.add_argument('--epochs', type=int, nargs='+', default=EPOCHS, help='Epochs eligible for validation selection')
    parser.add_argument('--resume', action='store_true', help='Continue an incomplete run from its saved state')
    parser.add_argument('--local-appearance', action='store_true', help='Include native-resolution paint features')
    parser.add_argument('--pyramid', action='store_true', help='Include trained CLRerNet feature pyramid context')
    parser.add_argument('--short-segment-balance', action='store_true',
                        help='Increase training weight for pixels belonging to short marked segments')
    parser.add_argument('--center-width', type=int, choices=range(2, 17), default=6, metavar='2..16',
                        help='Positive centerline stroke width in pixels at 960 by 540')
    parser.add_argument('--epoch-budget', type=int, default=0, help='Stop after this many additional epochs')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or (output.exists() and not args.resume) or (output/'report.json').exists():
        parser.error('Use a new directory directly below outputs/road_training')
    if min(args.epochs) < 1 or args.epoch_budget < 0 or args.weak_per_clip < 0:
        parser.error('Epochs must be positive. Epoch-budget and weak-per-clip must be nonnegative.')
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
    weak = [folder.resolve() for folder in args.additional_weak]
    for folder in [*additional, *weak]:
        if not folder.is_relative_to(ROOT):
            raise ValueError(f'Extra training data must be in Song: {folder}')
        rows = read_road_group(folder)
        if any((row.get('supervision') == 'positive_only') != (folder in weak) for row in rows):
            raise ValueError(f'Supervision does not match the declared dataset type: {folder}')
        train.extend(evenly_sample_clips(rows, args.weak_per_clip) if folder in weak and args.weak_per_clip else rows)
    validation = {'day': day, 'night': [row for row in night if row['clip'] in night_clips[1:]]}
    fingerprints = {row['source_sha256'] for row in train}
    if len(fingerprints) != len(train):
        raise ValueError('Training contains duplicate images')
    train_clips = {row.get('clip', row.get('drive')) for row in train} - {'KITTI Object testing'}
    if (fingerprints & {row['source_sha256'] for rows in validation.values() for row in rows}
            or train_clips & {row['clip'] for rows in validation.values() for row in rows}):
        raise ValueError('Training and validation share an image or a known clip')
    weak_count = sum(row.get('supervision') == 'positive_only' for row in train)
    print(f'Training on {len(train)-weak_count} complete and {weak_count} positive-only frames, '
          f'augmentation={args.augmentation}.', flush=True)
    output.mkdir(exist_ok=True)
    spec = {'augmentation': args.augmentation, 'epochs': sorted(set(args.epochs)), 'seed': SEED,
            'backbone_sha256': digest(WEIGHTS),
            'training_images': [row['image_sha256'] for row in train],
            'training_labels': [row['lines'] for row in train],
            'validation_images': {name: [row['image_sha256'] for row in group] for name, group in validation.items()},
            'validation_labels': {name: [row['lines'] for row in group] for name, group in validation.items()}}
    if weak:
        spec['positive_only_sha256'] = [row['source_sha256'] for row in train if row.get('supervision') == 'positive_only']
    report = {'scope': 'Existing reviewed road frames used for parameter selection. Night clips share a collection. '
                       'Any additional training set listed here requires a separate holdout.',
              'augmentation': args.augmentation, 'epochs_tested': sorted(set(args.epochs)), 'seed': SEED,
              'additional_training_sets': {str(folder.relative_to(ROOT)): {
                  'manifest_sha256': digest(folder/'manifest.json'),
                  'annotations_sha256': digest(folder/'annotations.json')} for folder in additional},
              'additional_weak_sets': {str(folder.relative_to(ROOT)): {
                  'manifest_sha256': digest(folder/'manifest.json'),
                  'annotations_sha256': digest(folder/'annotations.json')} for folder in weak},
              'manual_training_count': len(train) - weak_count,
              'weak_training_count': weak_count,
              'training_frames': [row['frame'] for row in train],
              'training_clips': sorted(train_clips),
              'training_source_sha256': sorted(fingerprints),
              'validation_frames': {name: [row['frame'] for row in rows] for name, rows in validation.items()},
              'validation_clips': sorted({row['clip'] for rows in validation.values() for row in rows}
                                         - {'KITTI Object testing'}),
              'validation_source_sha256': {name: [row['source_sha256'] for row in rows] for name, rows in validation.items()}}
    if args.local_appearance:
        spec['local_appearance'] = True
        report['local_appearance'] = True
    if args.short_segment_balance:
        spec['short_segment_balance'] = True
        report['short_segment_balance'] = True
    if args.pyramid:
        spec['pyramid'] = True
        report['pyramid'] = True
    if args.center_width != 6:
        spec['center_width'] = args.center_width
        report['center_width'] = args.center_width
    run_with_checkpoint(backbone, train, validation, output, spec, args.epoch_budget, report,
                        model.neck if args.pyramid else None)


if __name__ == '__main__':
    main()

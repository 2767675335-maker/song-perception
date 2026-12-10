"""Fine-tune the Song lane segmentation model on reviewed background pixels."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from evaluate_lane_holdout import OUTPUT as KITTI, counts, digest, metrics, rasterize, read_manifest
from evaluate_lane_semantic_confidence import CHECKPOINT, REPORTS, evaluate_lines, load_groups
from review_lane_bev_overlay import draw, panel
from review_lane_night_hood import SAMPLE
from src.models.lane_geometry import detect_lane_geometry
from src.models.lane_row_anchors import RowAnchorConfig, row_anchor_candidates
from src.models.road_pilot_net import RoadPilotNet
from train_lane_pilot import INPUT_SIZE, PILOT, ROOT, evaluate, load_samples, model_input


SEED = 666
EPOCHS = 20
LR = 0.0005
DECODER = RowAnchorConfig(probability=.50)


def fit(saved, samples, emphasis):
    torch.manual_seed(SEED)
    model = RoadPilotNet()
    model.load_state_dict(saved['state_dict'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    images = torch.stack([item[1] for item in samples])
    labels = torch.from_numpy(np.stack([
        cv2.resize(item[3], INPUT_SIZE, interpolation=cv2.INTER_NEAREST) for item in samples]))
    history = []
    for epoch in range(EPOCHS):
        steps = []
        for indices in torch.randperm(len(images)).split(5):
            batch, target = images[indices], labels[indices]
            if epoch % 2:
                batch, target = batch.flip(-1), target.flip(-1)
            exposure = torch.empty((len(batch), 1, 1, 1)).uniform_(.85, 1.15)
            logits = model((batch * exposure).clamp(0, 1))[:, 0]
            terms = []
            for label in (0, 1):
                values = logits[target == label]
                if values.numel() == 0:
                    continue
                losses = F.binary_cross_entropy_with_logits(
                    values, torch.full_like(values, label), reduction='none')
                loss = losses.mean()
                if label == 0 and emphasis:
                    hard = losses.topk(max(1, losses.numel() // 4), sorted=False).values.mean()
                    loss = torch.lerp(loss, hard, emphasis)
                terms.append(loss)
            loss = torch.stack(terms).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps.append(loss.item())
        history.append(float(np.mean(steps)))
        if (epoch + 1) % 5 == 0:
            print(f'background emphasis {emphasis:.1f} | epoch {epoch + 1}/{EPOCHS} | loss {history[-1]:.4f}',
                  flush=True)
    return model.eval(), history


@torch.inference_mode()
def decode(models, image):
    encoded = model_input(image)[None]
    geometry = detect_lane_geometry(image)
    lines = {'geometry': geometry['lines']}
    for name, model in models.items():
        probability = model(encoded)[0, 0].sigmoid().numpy()
        probability = cv2.resize(probability, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        lines[name] = row_anchor_candidates(image, probability, geometry['camera_roi'], DECODER)
    return lines


def score_kitti(models):
    entries, manifest = read_manifest()
    annotations_path = KITTI / 'annotations_assistant_audit_v2.json'
    predictions_path = KITTI / 'predictions.json'
    annotations = json.loads(annotations_path.read_bytes())
    predictions = json.loads(predictions_path.read_bytes())
    if any(item['manifest_sha256'] != manifest for item in (annotations, predictions)):
        raise ValueError('KITTI manifests differ')
    rows, totals = {}, {}
    for entry in entries:
        frame = entry['frame']
        label = annotations['frames'][frame]
        if label['reviewed'] is not True:
            raise ValueError(f'Unreviewed annotation: {frame}')
        frame_path = KITTI / 'blind' / entry['image']
        image = cv2.imread(str(frame_path))
        cached = predictions['frames'][frame]
        prefix = len(cached['geometry'])
        if cached['fusion'][:prefix] != cached['geometry']:
            raise ValueError(f'Invalid prefix: {frame}')
        variants = decode(models, image)
        variants['clrernet_paint_vehicle'] = [
            {'points': line} for line in cached['fusion'][prefix:]]
        reference = rasterize(label['lines'])
        rows[frame] = {}
        for name, lines in variants.items():
            scores = counts(rasterize(line['points'] for line in lines), reference)
            rows[frame][name] = scores
            totals.setdefault(name, Counter()).update(scores)
    return {'metrics': {name: metrics(values) for name, values in totals.items()},
            'frames': rows, 'manifest_sha256': manifest,
            'annotations_sha256': digest(annotations_path), 'predictions_sha256': digest(predictions_path)}


def score_day(models, groups):
    results, cards = {}, []
    for group, samples in groups.items():
        rows, totals = {}, {}
        for frame, image, paint, negative, fingerprint in samples:
            variants = decode(models, image)
            rows[frame] = {'sha256': fingerprint, 'metrics': {}}
            for name, lines in variants.items():
                scores = evaluate_lines(lines, paint, negative)
                rows[frame]['metrics'][name] = scores
                totals.setdefault(name, Counter()).update(scores)
            cards.append(np.hstack([
                panel(draw(image, [{'points': line} for line in paint], (215, 140, 235)),
                      f'{frame} | Known markings'),
                panel(draw(image, variants['frozen'], (60, 245, 245)), 'Frozen segmentation'),
                panel(draw(image, variants['control'], (60, 245, 245)), 'Fine-tuned control'),
                panel(draw(image, variants['hard_negative'], (60, 245, 245)), 'Hard-negative fine-tuning'),
            ]))
        results[group] = {'totals': totals, 'frames': rows}
    return results, np.vstack(cards)


def save_night(models, output):
    manifest = SAMPLE / 'manifest.json'
    cards = []
    for entry in json.loads(manifest.read_bytes())['files']:
        path = SAMPLE / entry['local']
        if path.suffix != '.jpeg':
            continue
        if digest(path) != entry['sha256']:
            raise ValueError(f'Night image fingerprint changed: {path}')
        image = cv2.resize(cv2.imread(str(path)), (960, 540), interpolation=cv2.INTER_AREA)
        variants = decode(models, image)
        cards.append(np.hstack([
            panel(image, f'{path.stem} | Original'),
            panel(draw(image, variants['frozen'], (60, 245, 245)), 'Frozen segmentation'),
            panel(draw(image, variants['control'], (60, 245, 245)), 'Fine-tuned control'),
            panel(draw(image, variants['hard_negative'], (60, 245, 245)), 'Hard-negative fine-tuning'),
        ]))
    if not cv2.imwrite(str(output / 'night.jpg'), np.vstack(cards)):
        raise OSError('Could not write night comparison')
    return digest(manifest)


def run(output):
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if saved['schema'] != 'song_lane_pilot_checkpoint_v1' or tuple(saved['input_size']) != INPUT_SIZE:
        raise ValueError('Invalid starting checkpoint')
    frozen = RoadPilotNet().eval()
    frozen.load_state_dict(saved['state_dict'], strict=True)
    samples, sparse_check, hashes = load_samples()
    train_hashes = {fingerprint for path, fingerprint in hashes.items()
                    if (ROOT / path).is_relative_to(PILOT) and Path(path).name == 'image.jpg'}
    groups = load_groups()
    if any(row[-1] in train_hashes for group in groups.values() for row in group):
        raise ValueError('Duplicated training and daytime evaluation image')
    models, losses = {'frozen': frozen}, {}
    for name, emphasis in (('control', 0.), ('hard_negative', .5)):
        model, losses[name] = fit(saved, samples, emphasis)
        models[name] = model
        torch.save({**saved, 'state_dict': model.state_dict(), 'epochs': EPOCHS,
                    'background_emphasis': emphasis, 'parent_sha256': digest(CHECKPOINT)}, output / f'{name}.pt')
    print('Training complete. Scoring the same frames for all three checkpoints.', flush=True)
    sparse_pixels = {}
    for name, model in models.items():
        result, _ = evaluate(model, sparse_check)
        result['precision'] = metrics(result['totals'])['precision']
        sparse_pixels[name] = result
    day, image = score_day(models, groups)
    if not cv2.imwrite(str(output / 'day.jpg'), image):
        raise OSError('Could not write daytime comparison')
    night_hash = save_night(models, output)
    kitti = score_kitti(models)
    report = {'scope': 'Exploratory. KITTI labels were previously reviewed. Daytime references are sparse, '
                       'and the night comparison is visual only.',
              'device': 'cpu', 'seed': SEED, 'epochs': EPOCHS, 'learning_rate': LR,
              'hard_background_fraction': .25, 'hard_background_weight': .5,
              'decoder': asdict(DECODER), 'sparse_probability_threshold': .5,
              'training_frames': [row[0] for row in samples], 'inputs_sha256': hashes,
              'parent_sha256': digest(CHECKPOINT), 'script_sha256': digest(Path(__file__)),
              'checkpoint_sha256': {name: digest(output / f'{name}.pt') for name in losses},
              'training_losses': losses, 'sparse_day_pixels': sparse_pixels,
              'day_line_coverage': day, 'night_manifest_sha256': night_hash, 'kitti': kitti}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'sparse_day_pixels': {name: row['totals'] for name, row in sparse_pixels.items()},
                      'day_lines': {name: row['totals'] for name, row in day.items()},
                      'kitti': kitti['metrics']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    output = parser.parse_args().output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new output directory under outputs/road_training')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(2)
    with TemporaryDirectory(dir=REPORTS) as staging:
        results = Path(staging) / output.name
        results.mkdir()
        run(results)
        if output.exists():
            raise FileExistsError(output)
        results.rename(output)


if __name__ == '__main__':
    main()

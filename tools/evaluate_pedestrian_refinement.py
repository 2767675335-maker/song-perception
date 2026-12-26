#!/usr/bin/env python3
"""Train and evaluate a PointPillars pedestrian box refiner on disjoint KITTI splits."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import pickle

import cv2
import numba
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analyze_three_class_pedestrians import PREDICTIONS, ap_r40, camera_boxes, training_dimensions
from analyze_vehicle_results import functions, overlaps
from audit_perception_precision import camera_overlap, image_box_ious, summary
from build_perception_demo import WEIGHTS
from evaluate_added_pedestrians import SOURCE, merge_frame
from evaluate_camera_lidar_balance import CAMERA, HOLDOUT
from evaluate_three_class_holdout import load_split, resize_pedestrians
from run_three_class_holdout import CLASSES, DATA, ROOT
from visualize_predictions import module


PED = 'Pedestrian'
PED_ID = CLASSES.index(PED)
SIZE_BIAS = np.array([.84, .61, 1.78])
OUT = ROOT/'outputs/three_class'
POINT_FEATURE_COUNT = 170
LENGTH_ONLY_PRIOR = (0., 0., 1.)
SCHEME_B_SIZE_PRIOR = (0., .5, 1.)  # Height, width, length.
BOX_FIT_COMPONENTS = {'center': slice(0, 3), 'size': slice(3, 6), 'both': slice(0, 6)}
BOX_FIT_FEATURE_START = 128


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coordinate_system(box):
    cosine, sine = np.cos(box[6]), np.sin(box[6])
    return np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])


def point_features(points, boxes, scores):
    """Describe each proposal in its local coordinate system at two scales."""
    if len(boxes) == 0:
        return np.empty((0, POINT_FEATURE_COUNT), dtype=np.float32)
    from scipy.spatial import cKDTree

    spatial = cKDTree(points[:, :3])
    radii = np.clip(np.linalg.norm(boxes[:, 3:6]/2, axis=1)+.95, 1.7, 2.9)
    crops = spatial.query_ball_point(boxes[:, :3], radii)
    rows = []
    for ids, box, score in zip(crops, boxes, scores, strict=True):
        local = (points[ids, :3]-box[:3]) @ coordinate_system(box)
        intensity = points[ids, 3]
        # The wider local crop recovers points just outside an undersized proposal.
        limits = np.maximum(box[3:6]/2+.38, [.64, .64, 1.1])
        nearby = (abs(local) <= limits).all(axis=1)
        grid = np.stack([
            np.histogram2d(local[nearby, axis], local[nearby, 2], bins=(8, 8),
                           range=((-limits[axis], limits[axis]), (-limits[2], limits[2])))[0].ravel()
            for axis in (0, 1)
        ])
        samples = []
        for selected in (nearby, (abs(local) <= box[3:6]/2+.09).all(axis=1)):
            data = local[selected]
            quantiles = np.quantile(data, [.05, .20, .5, .80, .95], axis=0).ravel() if len(data) else np.zeros(15)
            reflectance = intensity[selected].mean() if len(data) else 0.
            samples.extend([np.log1p(len(data)), reflectance, *quantiles])
        rows.append(np.r_[np.log1p(grid.ravel()), samples, np.log(box[3:6]/SIZE_BIAS),
                         np.linalg.norm(box[:2])/40, np.arctan2(box[1], box[0]),
                         np.cos(box[6]), np.sin(box[6]), score])
    return np.asarray(rows, dtype=np.float32)


def encode_repair(box, target):
    return np.r_[(target[:3]-box[:3]) @ coordinate_system(box),
                 np.log(target[3:6]/box[3:6])]


def decode_repairs(boxes, deltas, strength):
    changed = boxes.copy()
    for box, updated, delta in zip(boxes, changed, deltas, strict=True):
        updated[:3] += strength*(delta[:3].clip(-.45, .45) @ coordinate_system(box).T)
        updated[3:6] *= np.exp(strength*delta[3:6].clip(-.5, .5))
    return changed


def projected_camera_row(row, indices, boxes, info):
    """Recompute all coordinate representations for changed pedestrian rows."""
    from pcdet.utils import box_utils

    result = {**row}
    calib = module.Calibration(str(DATA/'training/calib'/f"{row['frame_id']}.txt"))
    camera = box_utils.boxes3d_lidar_to_kitti_camera(boxes.copy(), calib)
    for name, values in (
        ('boxes_lidar', boxes), ('location', camera[:, :3]), ('dimensions', camera[:, 3:6]),
        ('rotation_y', camera[:, 6]),
        ('bbox', box_utils.boxes3d_kitti_camera_to_imageboxes(camera, calib, info['image']['image_shape'])),
        ('alpha', -np.arctan2(-boxes[:, 1], boxes[:, 0])+camera[:, 6]),
    ):
        result[name] = row[name].copy()
        result[name][indices] = values
    return result


def dataset_features(entries):
    data = []
    for count, row in enumerate(entries, 1):
        mask = row['name'] == PED
        boxes = row['boxes_lidar'][mask]
        if len(boxes):
            point_file = DATA/'training/velodyne'/f"{row['frame_id']}.bin"
            points = np.fromfile(point_file, dtype=np.float32).reshape(-1, 4)
            data.append(point_features(points, boxes, row['score'][mask]))
        else:
            data.append(None)
        if count % 300 == 0 or count == len(entries):
            print(f'[features] {count}/{len(entries)}', flush=True)
    return data


def with_camera_features(descriptors, row, detections):
    if len(descriptors) == 0:
        return descriptors
    projected = row['bbox'][row['name'] == PED]
    camera = [item for item in detections if item['category'] == PED_ID]
    evidence = np.zeros((len(projected), 6), dtype=np.float32)
    if camera:
        xyxy = np.asarray([item['bbox'] for item in camera])
        scores = np.asarray([item['score'] for item in camera])
        ious = image_box_ious(projected, xyxy)
        chosen = (ious*scores).argmax(axis=1)
        best = ious[np.arange(len(projected)), chosen]
        size = np.maximum(projected[:, 2:]-projected[:, :2], 1.)
        target = xyxy[chosen]
        delta = ((target[:, :2]+target[:, 2:])-(projected[:, :2]+projected[:, 2:]))/(2*size)
        scale = np.log(np.maximum(target[:, 2:]-target[:, :2], 1.)/size)
        evidence = np.where(best[:, None] > 0, np.c_[best, scores[chosen], delta, scale], 0.)
    return np.column_stack((descriptors, evidence)).astype(np.float32)


def prepare_training(cache_path, camera_path=None, score_adjusted_boxes=False, *,
                     camera_weights=WEIGHTS, camera_imgsz=768, size_prior_hwl=LENGTH_ONLY_PRIOR):
    entries = pickle.loads(cache_path.read_bytes())
    ids = (DATA/'ImageSets/train.txt').read_text().split()
    infos = pickle.loads((DATA/'kitti_infos_train.pkl').read_bytes())
    info_by_id = {info['point_cloud']['lidar_idx']: info for info in infos}
    ids_from_cache = [entry['frame_id'] for entry in entries]
    if len(set(ids_from_cache)) != len(entries) or set(ids) != info_by_id.keys() or not set(ids_from_cache) <= set(ids):
        raise ValueError('Refinement must use distinct training frames')
    descriptors = dataset_features(entries)
    camera = None
    if camera_path:
        packet = json.loads(camera_path.read_text())
        camera = packet['frames']
        if list(camera) != ids_from_cache or (
            camera_weights is not None
            and (packet['imgsz'] != camera_imgsz or packet['weights_sha256'] != sha256(camera_weights))
        ):
            raise ValueError('Training camera predictions must match the collected proposals')
    designs, offsets, qualities, positives = [], [], [], []
    dimensions = training_dimensions([]) if score_adjusted_boxes else None
    for row, features in zip(entries, descriptors, strict=True):
        if features is None:
            continue
        if camera is not None:
            features = with_camera_features(features, row, camera[row['frame_id']])
        info = info_by_id[row['frame_id']]
        labels = info['annos']
        gt = camera_boxes(labels)
        dt = camera_boxes(row)
        selected = (gt['name'] == PED)
        matrix = overlaps(dt, gt)[:, selected]
        best = matrix.max(axis=1, initial=0.)
        quality_iou = best
        if score_adjusted_boxes:
            adjusted = resize_pedestrians(row, info, dimensions, size_prior_hwl)
            quality_iou = overlaps(camera_boxes(adjusted), gt)[:, selected].max(axis=1, initial=0.)
        allowed = best >= .13
        targets = np.zeros((len(dt['name']), 6), dtype=np.float32)
        if allowed.any():
            if not np.array_equal(labels['index'][selected], np.flatnonzero(selected)):
                raise ValueError('Unexpected KITTI LiDAR box indexing')
            gt_lidar = labels['gt_boxes_lidar'][labels['index'][selected]]
            truth = gt_lidar[matrix[allowed].argmax(axis=1)]
            targets[allowed] = [encode_repair(box, target) for box, target in
                                zip(row['boxes_lidar'][allowed], truth, strict=True)]
        nonped = np.isin(gt['name'], (PED, 'Person_sitting'))
        other_overlap = overlaps(dt, {key: gt[key][nonped] for key in ('name', 'boxes')})
        ignored = (np.abs(row['bbox'][:, 3]-row['bbox'][:, 1]) < 25) & ~allowed
        sitting = gt['name'][nonped] == 'Person_sitting'
        ignored |= (other_overlap[:, sitting].max(axis=1, initial=0.) > .25) & ~allowed
        designs.append(features[~ignored])
        offsets.append(targets[~ignored])
        qualities.append(quality_iou[~ignored])
        positives.append(allowed[~ignored])
    return tuple(torch.from_numpy(np.concatenate(parts)) for parts in (designs, offsets, qualities, positives))


class ProposalRefiner(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(channels, 128), nn.LayerNorm(128), nn.SiLU(),
                                     nn.Dropout(.12), nn.Linear(128, 64), nn.SiLU(),
                                     nn.Linear(64, 7))
        self.register_buffer('mean', torch.zeros(channels))
        self.register_buffer('scale', torch.ones(channels))

    def forward(self, features):
        return self.network(((features-self.mean)/self.scale).clamp(-8, 8))


def fit(tensors, epochs, seed, model_path, *, camera_dropout=0.):
    torch.manual_seed(seed)
    features, offsets, iou, positives = tensors
    if not 0. <= camera_dropout < 1.:
        raise ValueError('Camera dropout must be in [0, 1)')
    if camera_dropout and features.shape[1] != POINT_FEATURE_COUNT + 6:
        raise ValueError('Camera dropout requires the six appended camera features')
    camera_rng = torch.Generator().manual_seed(seed)
    model = ProposalRefiner(features.shape[1])
    model.mean.copy_(features.mean(0))
    model.scale.copy_(features.std(0).clamp_min(.05))
    quality = ((iou.float()-.25)/.50).clamp(0, 1)
    # Equal aggregate weight for high- and low-quality proposals.
    weight = torch.where(iou >= .5, .5/(iou >= .5).float().mean(), .5/(iou < .5).float().mean())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
    scale = torch.tensor([.18, .18, .15, .27, .27, .15])
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(features)).split(192):
            batch = features[ids]
            if camera_dropout:
                missing_camera = torch.rand(len(ids), generator=camera_rng) < camera_dropout
                batch[missing_camera, POINT_FEATURE_COUNT:] = 0.
            result = model(batch)
            chosen = positives[ids]
            box_loss = (F.smooth_l1_loss(result[chosen, :6], offsets[ids][chosen]/scale, beta=.7)
                        if chosen.any() else result[:, :6].sum()*0.)
            quality_loss = (weight[ids]*F.binary_cross_entropy_with_logits(
                result[:, 6], quality[ids], reduction='none')).mean()
            optimizer.zero_grad(set_to_none=True)
            (box_loss+quality_loss).backward()
            optimizer.step()
        if (epoch+1) % 10 == 0 or epoch+1 == epochs:
            print(f'[refiner] seed {seed} epoch {epoch+1}/{epochs}', flush=True)
    state = {'schema': 'song_pedestrian_refiner_v1', 'weights': model.state_dict(),
             'channels': features.shape[1], 'residual_scale': scale, 'seed': seed, 'epochs': epochs,
             'camera_dropout': camera_dropout}
    torch.save(state, model_path)
    return restore(model_path)


def restore(path):
    state = torch.load(path, weights_only=True, map_location='cpu')
    if state['schema'] != 'song_pedestrian_refiner_v1':
        raise ValueError('Unsupported refiner checkpoint')
    model = ProposalRefiner(state['channels'])
    model.load_state_dict(state['weights'], strict=True)
    return model.eval(), state['residual_scale']


@torch.inference_mode()
def predict(model, features):
    network, scale = model
    outputs = network(torch.as_tensor(features))
    return (outputs[:, :6]*scale).numpy(), outputs[:, 6].sigmoid().numpy()


def predict_frame(model, features, row, camera):
    if model[0].mean.numel() != POINT_FEATURE_COUNT:
        features = with_camera_features(features, row, camera)
    return predict(model, features)


def evaluated_frames(infos, source, union, camera, descriptors, model, dims, evaluator, strengths, *,
                     size_prior_hwl=LENGTH_ONLY_PRIOR):
    output = {strength: [] for strength in strengths}
    baseline = []
    for info, row, all_rows, image, features in zip(infos, source, union, camera, descriptors, strict=True):
        gt = camera_boxes(info['annos'])
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        base = resize_pedestrians(row, info, dims, size_prior_hwl)
        base_scores = row['score']+camera_overlap(row['bbox'], row['name'], image, score_weighted=True)
        combined = resize_pedestrians(all_rows, info, dims, size_prior_hwl)
        camera_support = camera_overlap(all_rows['bbox'], all_rows['name'], image, score_weighted=True)
        selected = np.flatnonzero(all_rows['name'] == PED)
        rivals = [item for item in image if item['category'] != PED_ID and item['score'] >= .25]
        rival_support = np.zeros(len(all_rows['name']))
        if rivals and len(selected):
            rival_support[selected] = (image_box_ious(all_rows['bbox'][selected], np.asarray(
                [item['bbox'] for item in rivals]))*np.asarray([item['score'] for item in rivals])).max(axis=1)
        learned = np.zeros(len(all_rows['name']))
        deltas = None
        if len(selected):
            deltas, learned[selected] = predict_frame(model, features, all_rows, image)
        baseline.append(make_match(base, gt, gt_data, base_scores, evaluator))
        for strength in strengths:
            corrected = combined
            if strength and len(selected):
                repaired = decode_repairs(all_rows['boxes_lidar'][selected], deltas, 1.)
                boxes = combined['boxes_lidar'][selected].copy()
                boxes[:, :6] += strength*(repaired[:, :6]-boxes[:, :6])
                corrected = projected_camera_row(combined, selected, boxes, info)
            output[strength].append((make_match(corrected, gt, gt_data, all_rows['score'], evaluator),
                                     camera_support, learned, rival_support, all_rows, selected, len(row['name']),
                                     corrected))
    return baseline, output


def make_match(row, gt, gt_data, scores, evaluator):
    candidate = camera_boxes(row)
    eligible, ignored_gt, ignored_dt, dontcare = evaluator['clean_data'](gt, candidate, PED_ID, 1)
    matrix = overlaps(candidate, gt)
    dt = np.column_stack((candidate['bbox'], candidate['alpha'], scores))
    return ((matrix, gt_data, dt, np.asarray(ignored_gt, dtype=np.int64),
             np.asarray(ignored_dt, dtype=np.int64), np.asarray(dontcare, dtype=float).reshape(-1, 4),
             2, .5), eligible)


def rerank(frame, camera_weight, quality_weight, rivalry, new_penalty, depth_quality_shift=0.):
    (match, eligible), camera, quality, rivals, source, selected, original_count, _ = frame
    dt = match[2].copy()
    weight = pedestrian_quality_weight(quality_weight, depth_quality_shift, source['location'][selected, 2])
    scores = (dt[selected, -1] + camera_weight*camera[selected] + weight*quality[selected]
              - rivalry*rivals[selected] - new_penalty*(selected >= original_count))
    dt[selected, -1] = suppress_duplicate_scores(source, selected, scores)
    return ((*match[:2], dt, *match[3:]), eligible)


def pedestrian_quality_weight(base, depth_shift, depth_m):
    if not depth_shift:
        return base
    relative_depth = np.clip((depth_m.astype(np.float64)-20.)/20., -1., 1.)
    return base + depth_shift*relative_depth


def suppress_duplicate_scores(source, selected, scores):
    if not len(selected):
        return scores
    boxes = source['bbox'][selected]
    similar = image_box_ious(boxes, boxes) >= .60
    depths = source['location'][selected, 2]
    similar &= np.abs(depths[:, None]-depths) <= .55
    return greedy_duplicate_scores(similar, scores)


def greedy_duplicate_scores(similar, scores):
    removed = np.zeros(len(scores), dtype=bool)
    order = np.argsort(-scores, kind='stable')
    for position, index in enumerate(order):
        if not removed[index]:
            later = order[position+1:]
            removed[later] |= similar[index, later]
    return np.where(removed, -1., scores)


def rank_pedestrian_proposals(row, alternative, points, camera, model, rule):
    """Score the merged pedestrian proposals without reading labels."""
    if any(rule[key] != 0. for key in ('geometry_strength', 'other_camera_weight', 'new_box_penalty')):
        raise ValueError('The published inference mode uses ranking only')
    proposals = merge_frame(row, alternative)
    selected = np.flatnonzero(proposals['name'] == PED)
    if not len(selected):
        return proposals, selected, np.empty(0), np.empty(0), None
    descriptors = point_features(points, proposals['boxes_lidar'][selected], proposals['score'][selected])
    _, quality = predict_frame(model, descriptors, proposals, camera)
    evidence = camera_overlap(proposals['bbox'][selected], proposals['name'][selected],
                              camera, score_weighted=True)
    weight = pedestrian_quality_weight(rule['quality_weight'], rule.get('depth_quality_shift', 0.),
                                       proposals['location'][selected, 2])
    scores = (proposals['score'][selected].astype(np.float64) + rule['camera_weight']*evidence
              + weight*quality.astype(np.float64))
    scores = suppress_duplicate_scores(proposals, selected, scores)
    return proposals, selected, scores, evidence, descriptors


def ranked_pedestrians(row, alternative, points, camera, model, rule):
    """Return merged proposals and selected indices from the ranked mode."""
    proposals, selected, scores, evidence, _ = rank_pedestrian_proposals(row, alternative, points, camera, model, rule)
    keep = scores >= rule['score_threshold']
    return proposals, selected[keep], evidence[keep]


def correct_pedestrian_boxes(row, indices, current, features, regressor, components, blend):
    """Blend fitted residuals into the selected components of calibrated LiDAR boxes."""
    mean, scale, coefficients = regressor
    standardized = ((features[:, BOX_FIT_FEATURE_START:]-mean)/scale).clip(-6., 6.)
    design = np.column_stack((np.ones(len(features)), standardized))
    residuals = design @ coefficients
    fitted = decode_repairs(row['boxes_lidar'][indices], residuals, 1.)
    corrected = current['boxes_lidar'][indices].copy()
    fields = BOX_FIT_COMPONENTS[components]
    corrected[:, fields] += blend*(fitted[:, fields]-corrected[:, fields])
    return corrected


def restore_box_fit(report):
    if report['schema'] != 'song_pedestrian_robust_box_fit_v1':
        raise ValueError('Unsupported pedestrian box fit')
    mean, scale = (np.asarray(report['regressor'][field], dtype=np.float32) for field in ('mean', 'scale'))
    weights = np.asarray(report['regressor']['coefficients'], dtype=float)
    features = POINT_FEATURE_COUNT + 6 - BOX_FIT_FEATURE_START
    if (mean.shape != (features,) or scale.shape != mean.shape or weights.shape != (features+1, 6)
            or not all(np.isfinite(array).all() for array in (mean, scale, weights)) or np.any(scale <= 0)):
        raise ValueError('Invalid pedestrian fit coefficients')
    selected = report['selected_rule']
    fields = selected['box_components']
    blend = float(selected['blend'])
    if fields not in BOX_FIT_COMPONENTS or not 0 < blend <= 1:
        raise ValueError('Invalid pedestrian box fit parameters')
    return (mean, scale, weights), fields, blend


def refined_pedestrian_frame(row, alternative, points, camera, model, rule, info, dimensions, box_fit=None):
    """Produce ranked boxes and scores for the display and full KITTI verification."""
    proposals, pedestrians, scores, evidence, descriptors = rank_pedestrian_proposals(
        row, alternative, points, camera, model, rule)
    output = resize_pedestrians(proposals, info, dimensions, (0., 0., 1.))
    active = scores >= 0.
    if box_fit is not None and active.any():
        indices = pedestrians[active]
        features = with_camera_features(descriptors, proposals, camera)[active]
        boxes = correct_pedestrian_boxes(proposals, indices, output, features, *box_fit)
        output = projected_camera_row(output, indices, boxes, info)
    return output, pedestrians, scores, evidence


def surface_boxes(row, indices, camera_boxes, calib, points, policy, lateral_blend=None, min_ray_shift=0.):
    """Estimate the box center from foreground points and the camera rays through the person."""
    blend, front_offset, size = policy
    boxes = row['boxes_lidar'][indices].copy()
    for box, original, image_box in zip(boxes, row['location'][indices], camera_boxes, strict=True):
        near = (abs(points[:, :3]-box[:3]) <= [1.3, 1.3, 1.25]).all(axis=1)
        camera_points = calib.lidar_to_rect(points[near, :3])
        if len(camera_points) < 5:
            continue
        pixels, _ = calib.rect_to_img(camera_points)
        width, height = image_box[2:]-image_box[:2]
        interior = ((pixels >= image_box[:2]+[.22*width, .15*height])
                    & (pixels <= image_box[2:]-[.22*width, .20*height])).all(axis=1)
        interior &= abs(camera_points[:, 2]-original[2]) <= .55
        if interior.sum() < 5:
            continue
        depth = np.median(camera_points[interior, 2]) + front_offset
        u = (image_box[0]+image_box[2])/2.
        center_x = (u-calib.cu)*depth/calib.fu+calib.tx
        residual = np.clip([center_x-original[0], 0., depth-original[2]], -.35, .35)
        gains = [blend, blend, blend]
        if lateral_blend is not None and abs(residual[0]) >= min_ray_shift:
            # Grounded returns and the image center contribute independently to depth and lateral position.
            gains[0] = lateral_blend
        target = original+residual*gains
        box[:3] += calib.rect_to_lidar(target[None, :])[0] - calib.rect_to_lidar(original[None, :])[0]
        box[2] += box[5]*(size-1.)/2.
        box[3:6] *= size
    return boxes


def camera_scaled_pedestrian_boxes(row, indices, image_boxes, calib, points, image_shape, surface_blend,
                                   size_blend, foot_blend):
    """Estimate size from the image silhouette at the LiDAR depth, then update the box about its feet."""
    from pcdet.utils.box_utils import boxes3d_kitti_camera_to_imageboxes, boxes3d_lidar_to_kitti_camera

    boxes = surface_boxes(row, indices, image_boxes, calib, points, (surface_blend, .18, 1.))
    has_foreground = np.any(boxes != row['boxes_lidar'][indices], axis=1)
    height, width = image_shape
    visible = ((image_boxes[:, :2] > 2).all(axis=1)
               & (image_boxes[:, 2:] < [width-3, height-3]).all(axis=1))
    eligible = has_foreground & visible
    if not eligible.any():
        return boxes
    current = boxes[eligible]
    measured = image_boxes[eligible]
    camera_boxes = boxes3d_lidar_to_kitti_camera(current.copy(), calib)
    predicted = boxes3d_kitti_camera_to_imageboxes(camera_boxes, calib, image_shape)
    projected_size = np.maximum(predicted[:, 2:]-predicted[:, :2], 1.)
    measured_size = measured[:, 2:]-measured[:, :2]
    # Blend a bounded ratio since a 2D detection can omit an occluded limb.
    ratio_x, ratio_y = np.clip(measured_size/projected_size, .80, 1.20).T
    scale = 1.+size_blend*(np.column_stack((ratio_x, ratio_x, ratio_y))-1.)
    current[:, 2] += current[:, 5]*(scale[:, 2]-1.)/2.
    current[:, 3:6] *= scale
    feet = camera_boxes[:, :3]
    updated_feet = feet.copy()
    updated_feet[:, 1] += foot_blend*np.clip((measured[:, 3]-predicted[:, 3])*feet[:, 2]/calib.fv, -.25, .25)
    current[:, :3] += calib.rect_to_lidar(updated_feet) - calib.rect_to_lidar(feet)
    boxes[eligible] = current
    return boxes


def matched_camera_boxes(row, indices, camera, minimum_overlap):
    people = [item['bbox'] for item in camera if item['category'] == PED_ID and item['score'] >= .45]
    if not people or not len(indices):
        return indices[:0], np.empty((0, 4))
    people = np.asarray(people)
    matches = image_box_ious(row['bbox'][indices], people)
    best = matches.argmax(axis=1)
    inverse = matches.argmax(axis=0)
    rows = np.arange(len(indices))
    keep = (inverse[best] == rows) & (matches[rows, best] >= minimum_overlap)
    return indices[keep], people[best[keep]]


def ground_aligned_pedestrian_boxes(boxes, points, blend, radius):
    """Estimate the local ground below each box from low returns around its footprint."""
    updated = boxes.copy()
    for box in updated:
        bottom = box[2]-box[5]/2.
        local = points[:, :3]-[box[0], box[1], bottom]
        distance_squared = np.square(local[:, :2]).sum(axis=1)
        near_ground = ((distance_squared >= .35**2) & (distance_squared <= radius**2)
                       & (abs(local[:, 2]) <= .35))
        local = local[near_ground]
        if len(local) < 10:
            continue
        # Use lower returns in each quadrant separately so the densest scan does not dominate.
        quadrant = 2*(local[:, 0] >= 0)+(local[:, 1] >= 0)
        positions = []
        for sector in range(4):
            values = local[quadrant == sector]
            if len(values) >= 3:
                level = np.quantile(values[:, 2], .25)
                returns = values[abs(values[:, 2]-level) <= .08]
                if not len(returns):
                    positions.clear()
                    break
                positions.append(np.median(returns, axis=0))
        if len(positions) < 3:
            continue
        anchors = np.asarray(positions)
        if not np.isfinite(anchors).all() or np.ptp(anchors[:, 2]) > .22:
            continue
        design = np.column_stack((anchors[:, :2], np.ones(len(anchors))))
        plane, _, rank, _ = np.linalg.lstsq(design, anchors[:, 2], rcond=None)
        if rank == 3 and np.linalg.norm(plane[:2]) <= .25 and abs(plane[2]) <= .25:
            box[2] += blend*plane[2]
    return updated


def apply_surface(row, indices, points, camera, info, policy, silhouette=None):
    blend, offset, minimum_overlap = policy
    selected, image_boxes = matched_camera_boxes(row, indices, camera, minimum_overlap)
    if not len(selected):
        return row, selected
    calib = module.Calibration(str(DATA/'training/calib'/f'{row["frame_id"]}.txt'))
    if silhouette is None:
        boxes = surface_boxes(row, selected, image_boxes, calib, points, (blend, offset, 1.))
    else:
        boxes = camera_scaled_pedestrian_boxes(row, selected, image_boxes, calib, points,
                                               info['image']['image_shape'], blend, *silhouette)
    changed = np.any(boxes != row['boxes_lidar'][selected], axis=1)
    selected = selected[changed]
    if not len(selected):
        return row, selected
    return projected_camera_row(row, selected, boxes[changed], info), selected


def summarize(frames, evaluator, threshold):
    matches, counts = zip(*frames, strict=True)
    statistics = evaluator['compute_statistics_jit']
    # Keep removed proposals below all thresholds, including AP ranking.
    filtered = [(match[0][match[2][:, -1] >= 0], match[1], match[2][match[2][:, -1] >= 0],
                 match[3], match[4][match[2][:, -1] >= 0], *match[5:]) for match in matches]
    totals = np.sum([statistics(*match, threshold, True)[:3] for match in filtered], axis=0)
    result = summary(totals)
    result['f1'] = 2*result['tp']/max(1, 2*result['tp']+result['fp']+result['fn'])
    result['3d_ap_r40_percent'] = ap_r40(filtered, sum(counts), evaluator)
    return result


def load_evaluation(split, nms_report):
    source = PREDICTIONS if split == 'val' else HOLDOUT
    infos, base, ids, base_hash = load_split(split, source)
    alternative = nms_report['selected_alternative']
    variant = SOURCE/f'{split}_{alternative}.pkl'
    _, alternatives, _, alt_hash = load_split(split, variant)
    section = 'validation' if split == 'val' else split
    if alt_hash != nms_report[section]['results'][alternative]['predictions_sha256']:
        raise ValueError(f'Invalid {split} alternative predictions')
    camera_path = CAMERA/f'{split}.json'
    camera = json.loads(camera_path.read_text())['frames']
    if list(camera) != ids:
        raise ValueError('Camera frames differ')
    union = [merge_frame(a, b) for a, b in zip(base, alternatives, strict=True)]
    return infos, base, union, list(camera.values()), ids, {
        'baseline_sha256': base_hash, 'alternative_sha256': alt_hash, 'camera_sha256': sha256(camera_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-proposals', type=Path, required=True)
    parser.add_argument('--train-camera', type=Path, help='Use matching YOLO evidence as refiner input')
    parser.add_argument('--score-adjusted-boxes', action='store_true',
                        help='Supervise ranking with IoU after the existing length calibration')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()
    output = args.output.resolve()
    proposals = args.train_proposals.resolve()
    if OUT not in output.parents or output.exists() or OUT not in proposals.parents or args.epochs < 1:
        parser.error('Use Song proposal data, a new output directory and positive epochs')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    data = prepare_training(proposals, args.train_camera, args.score_adjusted_boxes)
    if not len(data[0]) or not data[3].any() or not (data[2] >= .5).any() or (data[2] >= .5).all():
        raise ValueError('Training requires both valid positive and negative proposals')
    output.mkdir()
    weight_path = output/'refiner.pt'
    model = fit(data, args.epochs, 666, weight_path)
    evaluator = functions()
    evaluator['image_box_overlap'] = numba.njit(evaluator['image_box_overlap'])
    evaluator['compute_statistics_jit'] = numba.njit(evaluator['compute_statistics_jit'])
    policy = json.loads((CAMERA/'balance_v2.json').read_text())
    nms = json.loads((SOURCE/'comparison.json').read_text())
    if args.train_camera:
        configs = tuple(product((0.,), (.5, 1., 1.5), (.35, .7, 1.05, 1.4), (0.,), (0., .10)))
    else:
        configs = tuple(product((0., .5, 1.), (.75, 1.25), (0., .5, 1.), (0., .5), (.0, .10)))
    expected = {split: policy[f'{split}_predictions_sha256'] for split in ('val', 'holdout')}
    info, base, union, camera, ids, inputs = load_evaluation('val', nms)
    if inputs['baseline_sha256'] != expected['val']:
        raise ValueError('Invalid validation baseline')
    dims = training_dimensions(ids)
    strengths = tuple(sorted({config[0] for config in configs}))
    reference, frames = evaluated_frames(info, base, union, camera, dataset_features(union), model,
                                          dims, evaluator, strengths)
    baseline = summarize(reference, evaluator, .75)
    trials = {}
    for number, config in enumerate(configs, 1):
        strength, *score_rule = config
        candidates = [rerank(frame, *score_rule) for frame in frames[strength]]
        trials[config] = summarize(candidates, evaluator, .75)
        if number % 12 == 0 or number == len(configs):
            print(f'[validation] {number}/{len(configs)}, current best AP '
                  f'{max(item["3d_ap_r40_percent"] for item in trials.values()):.2f}', flush=True)
    chosen = max(configs, key=lambda config: trials[config]['3d_ap_r40_percent'])
    validation_frames = [rerank(frame, *chosen[1:]) for frame in frames[chosen[0]]]
    threshold = .75
    feasible = []
    match, _ = zip(*validation_frames, strict=True)
    for value in np.arange(.35, 2.26, .025):
        counts = np.sum([evaluator['compute_statistics_jit'](*entry, value, True)[:3] for entry in match], axis=0)
        result = summary(counts)
        if result['fp'] <= baseline['fp']:
            feasible.append((result['tp'], -result['fp'], value))
    if feasible:
        threshold = max(feasible)[-1]
    print('[selection]', chosen, threshold, flush=True)
    val_result = summarize(validation_frames, evaluator, threshold)
    del reference, frames, validation_frames

    info, base, union, camera, holdout_ids, holdout_inputs = load_evaluation('holdout', nms)
    if holdout_inputs['baseline_sha256'] != expected['holdout'] or set(holdout_ids).intersection(ids):
        raise ValueError('Invalid holdout baseline')
    reference, frames = evaluated_frames(info, base, union, camera, dataset_features(union), model,
                                          dims, evaluator, (chosen[0],))
    holdout_baseline = summarize(reference, evaluator, .75)
    published = policy['holdout'][PED]['balanced']
    if any(holdout_baseline[key] != published[key] for key in ('tp', 'fp', 'fn')) or abs(
            holdout_baseline['3d_ap_r40_percent']-published['3d_ap_r40_percent']) > .001:
        raise ValueError('Published baseline could not be reproduced')
    holdout_result = summarize([rerank(frame, *chosen[1:]) for frame in frames[chosen[0]]], evaluator, threshold)
    names = ('geometry_strength', 'camera_weight', 'quality_weight', 'other_camera_weight', 'new_box_penalty')
    report = {
        'schema': 'song_pedestrian_refinement_v1', 'difficulty': 'KITTI Moderate', 'iou_3d': .5,
        'training_proposals_sha256': sha256(proposals), 'checkpoint_sha256': sha256(weight_path),
        'training_camera_sha256': sha256(args.train_camera) if args.train_camera else None,
        'quality_target': 'length-calibrated 3D IoU' if args.score_adjusted_boxes else 'raw 3D IoU',
        'training_candidates': len(data[0]), 'positive_regression_candidates': int(data[3].sum()),
        'epochs': args.epochs, 'seed': 666, 'device': 'cpu',
        'selected_on_validation': {**dict(zip(names, chosen, strict=True)), 'score_threshold': float(threshold)},
        'validation': {'frames': len(ids), 'inputs': inputs, 'baseline': baseline, 'candidate': val_result},
        'holdout': {'frames': len(holdout_ids), 'inputs': holdout_inputs,
                    'baseline': holdout_baseline, 'candidate': holdout_result},
        'validation_grid': [{**dict(zip(names, config, strict=True)), **value} for config, value in trials.items()],
        'scope': 'Frozen PointPillars and YOLO, learned refinement and candidate ranking. Holdout previously used for development.',
    }
    with (output/'report.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: report[key] for key in ('selected_on_validation', 'validation', 'holdout')}, indent=2))


if __name__ == '__main__':
    main()

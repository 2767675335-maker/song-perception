"""YOLOv8 loss: negatives only where detection annotations are complete.

The official assigner, box and DFL losses remain untouched. Training images
are pre-letterboxed squares; geometry augmentation MUST stay disabled.
Legacy datasets supervise background footprints only; reviewed datasets can
also supervise unassigned anchors inside their existing tight target boxes.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.utils.loss import v8DetectionLoss


class KnownBackgroundBCE(nn.Module):
    def __init__(self):
        super().__init__()
        self.known_background = None

    def forward(self, logits, targets):
        if self.known_background is None or self.known_background.shape != logits.shape[:2]:
            raise ValueError('Known background anchor dimensions differ')
        # Positive assignments are supplied by the official box assigner.
        # Unassigned anchors in unknown regions never become negative examples.
        # "known_background" also admits explicitly reviewed detection regions;
        # it never overrides an official positive assignment with a zero target.
        valid = self.known_background[..., None] | (targets > 0)
        return F.binary_cross_entropy_with_logits(logits, targets, reduction='none') * valid


def background_anchors(mask, feature_shapes):
    """Every pixel in an anchor's grid footprint must be known background."""
    if mask.ndim != 3 or mask.dtype != torch.bool:
        raise ValueError('Expected BxHxW boolean background masks')
    parts = []
    for gh, gw in feature_shapes:
        h, w = mask.shape[-2:]
        if h % gh or w % gw:
            raise ValueError('Grid footprint does not divide fixed input')
        pooled = F.avg_pool2d(mask[:, None].float(), kernel_size=(h//gh, w//gw), stride=(h//gh, w//gw))
        parts.append((pooled[:, 0] == 1).flatten(1))
    return torch.cat(parts, dim=1)


def padding_background(image_size, content_bounds):
    """Synthetic letterbox pixels contain no image targets and are negatives."""
    if (len(content_bounds) != 4 or any(type(v) is not int for v in content_bounds)):
        raise ValueError('Expected integer image-content bounds')
    left, top, right, bottom = content_bounds
    if not (0 <= left < right <= image_size and 0 <= top < bottom <= image_size):
        raise ValueError('Image-content bounds outside model input')
    known = torch.ones((image_size, image_size), dtype=torch.bool)
    known[top:bottom, left:right] = False
    return known


class SparseArrowV8Loss(v8DetectionLoss):
    def __init__(self, model, dataset_root, image_size):
        super().__init__(model)
        self.dataset_root = Path(dataset_root).resolve()
        self.image_size = image_size
        manifest = json.loads((self.dataset_root/'manifest.json').read_text())
        # Detection annotation completeness differs from painted-pixel
        # background. Within a fully annotated target box, the assigner still
        # chooses the positives; other anchors receive the usual negative BCE.
        # Old datasets retain exactly their original background-only behavior.
        review = manifest.get('classification_review')
        if review not in (None, 'known_background_and_tight_annotated_boxes_v1',
                          'visually_reviewed_detection_regions_v2'):
            raise ValueError('Unsupported detection review protocol')
        self.mask_directory = 'reviewed_detection' if review else 'known_background'
        self.bce = KnownBackgroundBCE()
        self.cached_masks = {}
        self.calls = 0
        bounds = manifest.get('classification_padding_content_bounds')
        self.padding_bounds = bounds
        self.padding_background = padding_background(image_size, bounds) if bounds is not None else None

    def __call__(self, predictions, batch):
        if tuple(batch['img'].shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError('Sparse masks require fixed pre-letterboxed square inputs')
        masks = []
        for index, image in enumerate(batch['im_file']):
            path = Path(image).resolve()
            if (self.dataset_root/'images/train').resolve() != path.parent:
                raise ValueError('Image outside sparse training set')
            name = path.stem
            mask_path = self.dataset_root/self.mask_directory/f'{name}.png'
            if name not in self.cached_masks:
                encoded = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if encoded is None or encoded.shape != (self.image_size, self.image_size) or not set(np.unique(encoded)) <= {0, 255}:
                    raise ValueError('Invalid explicit background mask')
                known_mask = torch.from_numpy(encoded == 0)
                if self.padding_background is not None:
                    known_mask = known_mask | self.padding_background
                self.cached_masks[name] = known_mask
            masks.append(self.cached_masks[name])
            # Detect accidental geometry augmentation before mask supervision.
            label_path = self.dataset_root/'labels/train'/f'{name}.txt'
            expected = [list(map(float, line.split()[1:])) for line in label_path.read_text().splitlines()]
            if self.padding_bounds is not None:
                left, top, right, bottom = self.padding_bounds
                for cx, cy, width, height in expected:
                    if ((cx-width/2)*self.image_size < left-1e-4 or
                            (cy-height/2)*self.image_size < top-1e-4 or
                            (cx+width/2)*self.image_size > right+1e-4 or
                            (cy+height/2)*self.image_size > bottom+1e-4):
                        raise ValueError('Positive target overlaps supervised padding')
            selected = batch['batch_idx'].reshape(-1) == index
            actual = batch['bboxes'][selected].detach().cpu().tolist()
            if len(expected) != len(actual) or (expected and not np.allclose(sorted(expected), sorted(actual), atol=2e-5)):
                raise ValueError('Training box geometry changed; mask alignment is invalid')
        feats = predictions[1] if isinstance(predictions, tuple) else predictions
        known = background_anchors(torch.stack(masks).to(self.device), [f.shape[-2:] for f in feats])
        self.bce.known_background = known
        self.calls += 1
        return super().__call__(predictions, batch)

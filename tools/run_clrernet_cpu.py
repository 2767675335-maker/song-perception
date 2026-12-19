"""Run the official CLRerNet DLA-34 checkpoint without its CUDA extension."""
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import cv2
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'external/clrernet/CLRerNet-0.3.0'
WEIGHTS = ROOT / 'checkpoints/clrernet/clrernet_culane_dla34.pth'


class Registry(dict):
    def register_module(self):
        def register(cls):
            self[cls.__name__] = cls
            return cls
        return register

    def build(self, config):
        options = vars(config).copy() if isinstance(config, SimpleNamespace) else dict(config)
        return self[options.pop('type')](**options)


class ConvModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, *, norm_cfg=None,
                 act_cfg={'type': 'ReLU'}, conv_cfg=None, inplace=True, bias=None, **options):
        super().__init__()
        assert conv_cfg is None
        assert norm_cfg in (None, {'type': 'BN'})
        assert act_cfg in (None, {'type': 'ReLU'})
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              bias=norm_cfg is None if bias is None else bias, **options)
        self.bn = nn.BatchNorm2d(out_channels) if norm_cfg else nn.Identity()
        self.activate = nn.ReLU(inplace=inplace) if act_cfg else nn.Identity()

    def forward(self, inputs):
        return self.activate(self.bn(self.conv(inputs)))


def lane_nms(boxes, scores, overlap, top_k):
    """Apply the upstream 72-row CUDA kernel's greedy distance rule on CPU."""
    starts = (boxes[:, 2] * 71 + .5).int()
    lengths = boxes[:, 4] - 1
    ends = (starts + lengths + .5 - (lengths < 0).int()).int().clamp(max=71)
    keep = []
    order = scores.argsort(descending=True).tolist()
    while order and len(keep) < top_k:
        index, *remaining = order
        keep.append(index)
        order = []
        for candidate in remaining:
            start = max(starts[index].item(), starts[candidate].item(), 0)
            end = min(ends[index].item(), ends[candidate].item())
            if start > end:
                order.append(candidate)
                continue
            distance = (boxes[index, 5 + start:6 + end] - boxes[candidate, 5 + start:6 + end]).abs().sum()
            if distance >= overlap * (end - start + 1):
                order.append(candidate)
    return torch.tensor(keep, dtype=torch.long), len(keep), None


def module(name, **attributes):
    result = ModuleType(name)
    result.__dict__.update(attributes)
    sys.modules[name] = result
    return result


def load_source(path):
    name = '.'.join(path.split('/')[:-1] + [Path(path).stem])
    spec = importlib.util.spec_from_file_location(name, SOURCE / path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def load_model(weights=None):
    weights_path = Path(weights) if weights is not None else WEIGHTS
    models, tasks = Registry(), Registry()
    module('mmcv.cnn', ConvModule=ConvModule)
    module('mmcv.cnn.bricks.transformer', build_attention=models.build)
    module('mmdet.registry', MODELS=models, TASK_UTILS=tasks)
    module('mmdet.structures', SampleList=list)
    module('mmdet.models.dense_heads.base_dense_head', BaseDenseHead=nn.Module)
    module('nms', nms=lane_nms)
    module('libs.utils.lane_utils', Lane=SimpleNamespace)
    for path in (
        'libs/models/backbones/dla.py', 'libs/models/necks/clrernet_fpn.py',
        'libs/core/anchor/anchor_generator.py', 'libs/models/layers/attentions.py',
        'libs/models/dense_heads/seg_decoder.py', 'libs/models/dense_heads/clrernet_head.py',
    ):
        load_source(path)
    config = runpy.run_path(str(SOURCE / 'configs/clrernet/base_clrernet.py'))['model']
    config['backbone']['pretrained'] = False
    models['UnusedTrainingLoss'] = nn.Identity
    head = config['bbox_head']
    for key in ('loss_cls', 'loss_bbox', 'loss_iou'):
        head[key] = {'type': 'UnusedTrainingLoss'}
    head['loss_seg'] = {'loss_weight': 0}
    head['attention'] = SimpleNamespace(**head['attention'])
    head['test_cfg'] = SimpleNamespace(**config['test_cfg'])
    model = nn.Module()
    model.backbone = models.build(config['backbone'])
    model.neck = models.build(config['neck'])
    model.bbox_head = models.build(head)
    state = torch.load(weights_path, map_location='cpu', weights_only=True)['state_dict']
    model.load_state_dict(state, strict=True)
    return model.eval(), len(state)


@torch.inference_mode()
def image_predictions(model, image):
    # Match upstream crop proportion, BGR channel order, resize and scaling.
    test = model.bbox_head.test_cfg
    crop = round(image.shape[0] * test.cut_height / test.ori_img_h)
    resized = cv2.resize(image[crop:], (model.bbox_head.img_w, model.bbox_head.img_h))
    inputs = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    return model.bbox_head(model.neck(model.backbone(inputs)))[-1], crop


@torch.inference_mode()
def decoded_lines(model, raw, crop, image_shape, *, with_confidence=False):
    height, width = image_shape[:2]
    test = model.bbox_head.test_cfg
    lines, _ = model.bbox_head.get_lanes(raw, as_lanes=with_confidence, extend_bottom=test.extend_bottom)
    predictions = []
    for lane in lines[0]:
        line = torch.from_numpy(lane.points) if with_confidence else lane
        valid = (line[:, 0] >= 0) & (line[:, 0] < 1)
        points = line[valid].clone()
        points[:, 0] = (points[:, 0] * width).clamp(max=width - 1)
        y = (points[:, 1] * test.ori_img_h - test.cut_height) / (test.ori_img_h - test.cut_height)
        points[:, 1] = (crop + y * (height - crop)).clamp(0, height - 1)
        if len(points) >= 2:
            points = points.tolist()
            predictions.append({'points': points, 'confidence': float(lane.metadata['conf'])}
                               if with_confidence else points)
    return predictions


def predict(model, image, *, with_confidence=False):
    raw, crop = image_predictions(model, image)
    return decoded_lines(model, raw, crop, image.shape, with_confidence=with_confidence)


def main():
    reports = ROOT / 'outputs/road_training'
    sample = reports / 'lane_clrernet_sample'
    output = reports / 'lane_clrernet_dla34_predictions'
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, count = load_model()
    print(f'Loaded {count} checkpoint tensors', flush=True)
    manifest = json.loads((sample / 'manifest.json').read_text())
    output.mkdir()
    for group, frames in manifest['groups'].items():
        (output / group).mkdir()
        for frame, entry in frames.items():
            image = cv2.imread(str(sample / entry['image']))
            lines = predict(model, image)
            destination = output / group / f'{frame}.lines.txt'
            destination.write_text(''.join(' '.join(f'{value:.5f}' for point in line for value in point)
                                           + '\n' for line in lines))
            print(f'{group}/{frame}: {len(lines)} lanes', flush=True)


if __name__ == '__main__':
    main()

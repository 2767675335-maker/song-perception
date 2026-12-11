"""Evaluate a frozen VGG16-SCNN checkpoint on Song visible lane segments."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.vgg import cfgs, make_layers

from audit_lane_ceiling import paint_support, snap_to_paint
from evaluate_clrernet_paint_trim import supported_fragments
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles, remove_occluded
from evaluate_lane_holdout import ROOT, SIZE, counts, digest, dump, metrics, rasterize
from evaluate_lane_release import REPORTS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from train_visible_lane_segments import TOP, decode as decode_segments
from train_visible_lane_segments import read_road_group
from ultralytics import YOLO


# Architecture and preprocessing follow pytorch-auto-drive's VGG16 CULane
# configuration and the SCNN paper (https://arxiv.org/abs/1712.06080).
class SpatialConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_d = nn.Conv2d(128, 128, (1, 9), padding=(0, 4))
        self.conv_u = nn.Conv2d(128, 128, (1, 9), padding=(0, 4))
        self.conv_r = nn.Conv2d(128, 128, (9, 1), padding=(4, 0))
        self.conv_l = nn.Conv2d(128, 128, (9, 1), padding=(4, 0))

    def forward(self, features):
        for axis, reverse, conv in ((2, False, self.conv_d), (2, True, self.conv_u),
                                    (3, False, self.conv_r), (3, True, self.conv_l)):
            slices = list(features.split(1, dim=axis))
            if reverse:
                slices.reverse()
            # The released implementation leaves the last slice unchanged
            # on the two reverse passes.
            for i in range(1, len(slices) - int(reverse)):
                slices[i] = slices[i] + conv(slices[i - 1]).relu()
            features = torch.cat(list(reversed(slices)) if reverse else slices, dim=axis)
        return features


class VggScnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.net = make_layers(cfgs['D'], batch_norm=True)
        for index in ('34', '37', '40'):
            self.encoder.net._modules[index] = nn.Conv2d(512, 512, 3, padding=2, dilation=2)
        for index in ('33', '43'):
            del self.encoder.net._modules[index]
        self.fc67 = nn.Sequential(
            nn.Conv2d(512, 1024, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(1024), nn.ReLU(), nn.Conv2d(1024, 128, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.scnn = SpatialConv()
        self.fc8 = nn.Sequential(nn.Dropout2d(.1), nn.Conv2d(128, 5, 1))
        self.lane_classifier = nn.Module()
        self.lane_classifier.linear1 = nn.Linear(4500, 128)
        self.lane_classifier.linear2 = nn.Linear(128, 4)

    @staticmethod
    def image_tensor(image, size):
        rgb = cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_BGR2RGB)
        pixels = rgb.astype(np.float32) / 255.
        pixels = (pixels - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        return torch.from_numpy(pixels.transpose(2, 0, 1).copy())[None]

    @torch.inference_mode()
    def prediction(self, image):
        tensor = self.image_tensor(image, (800, 288))
        logits = self.fc8(self.scnn(self.fc67(self.encoder.net(tensor))))
        pooled = nn.functional.avg_pool2d(logits.softmax(dim=1), 2, stride=2).flatten(1)
        classifier = self.lane_classifier
        existence = classifier.linear2(classifier.linear1(pooled).relu()).sigmoid()[0]
        dense = nn.functional.interpolate(logits, size=(1080, 1080), mode='bilinear',
                                          align_corners=True)
        return dense.softmax(dim=1)[0, 1:].numpy(), existence.numpy()


class OpenLaneScnn(VggScnn):
    def __init__(self):
        super().__init__()
        del self.fc8, self.lane_classifier

        def conv(inputs, outputs, size=3):
            return nn.Sequential(nn.Conv2d(inputs, outputs, size, padding=size // 2, bias=False),
                                 nn.BatchNorm2d(outputs), nn.ReLU())

        def up(inputs, outputs):
            return nn.Sequential(nn.ConvTranspose2d(inputs, outputs, 4, stride=2, padding=1, bias=False),
                                 nn.BatchNorm2d(outputs), nn.ReLU())

        self.up8_to4 = up(128, 64)
        self.skip4_proj = conv(128, 16, 1)
        self.fuse4 = conv(80, 64)
        self.up4_to2 = up(64, 32)
        self.skip2_proj = conv(64, 8, 1)
        self.fuse2 = conv(40, 32)
        self.up2_to1 = up(32, 16)
        self.output_head = nn.Sequential(nn.Dropout2d(.1), nn.Conv2d(16, 15, 1))

    @torch.inference_mode()
    def prediction(self, image):
        features = self.image_tensor(image, (960, 640))
        skips = {}
        for name, layer in self.encoder.net.named_children():
            features = layer(features)
            if name in ('6', '13'):
                skips[name] = features
        features = self.up8_to4(self.scnn(self.fc67(features)))
        features = self.fuse4(torch.cat((features, self.skip4_proj(skips['13'])), dim=1))
        features = self.up4_to2(features)
        features = self.fuse2(torch.cat((features, self.skip2_proj(skips['6'])), dim=1))
        probability = self.output_head(self.up2_to1(features)).softmax(dim=1)[0].numpy()
        # OpenLane IDs 20 and 21 map to the final two channels.
        paint = cv2.resize(probability[1:13].sum(axis=0), SIZE)[TOP:]
        all_boundaries = cv2.resize(1. - probability[0], SIZE)[TOP:]
        return paint, all_boundaries


def decode(probabilities, existence):
    for score_map, score in zip(probabilities, existence, strict=True):
        if score < .95:
            continue
        smooth = cv2.blur(score_map, (9, 9), borderType=cv2.BORDER_REPLICATE)
        ys = np.arange(SIZE[1] - 1, -1, -10)
        sample = smooth[(ys * smooth.shape[0] / SIZE[1]).astype(int)]
        xs = sample.argmax(axis=1)
        good = sample[np.arange(len(xs)), xs] >= .5
        if good.sum() >= 2:
            points = np.column_stack((xs[good] * SIZE[0] / smooth.shape[1], ys[good]))
            yield {'points': points.tolist(), 'confidence': float(score)}


def evaluate(rows, model, vehicle, classes, openlane=False):
    totals = defaultdict(lambda: defaultdict(Counter))
    frames = {}
    for row in rows:
        image = row['pixels']
        if openlane:
            paint, boundaries = model.prediction(image)
            variants = {f'{name}_{threshold:.2f}': [{'points': line} for line in decode_segments(prob, threshold)]
                        for name, prob in (('paint', paint), ('boundaries', boundaries))
                        for threshold in (.40, .55, .70)}
        else:
            probabilities, existence = model.prediction(image)
            curves = list(decode(probabilities, existence))
            mask, _ = mask_vehicles(vehicle, image, classes)
            lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
            variants = {'whole_curves': curves}
            for name, gap, support in (('fixed_paint', 4, .75), ('loose_paint', 8, .60)):
                fragments = [snap_to_paint(part, lightness) for lane in curves
                             for part in supported_fragments(lane, lightness, 8, gap)]
                variants[name] = [line for line in remove_occluded(fragments, mask)
                                  if paint_support(line, lightness) >= support]
        measured = {}
        for name, lines in variants.items():
            measured[name] = counts(rasterize(line['points'] for line in lines), row['reference'])
            totals[row['lighting']][name].update(measured[name])
        frames[row['frame']] = {'lighting': row['lighting'], 'metrics': measured, 'predictions': variants}
        print(row['frame'], measured['paint_0.55' if openlane else 'fixed_paint'], flush=True)
    return {'metrics': {key: {name: metrics(total) for name, total in group.items()}
                        for key, group in totals.items()}, 'frames': frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--openlane', action='store_true', help='Use the OpenLane category segmentation decoder')
    parser.add_argument('--data', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    datasets = [path.resolve() for path in args.data]
    if output.parent != REPORTS or output.exists() or any(not path.is_relative_to(ROOT) for path in datasets):
        parser.error('Use Song data and a new road_training output')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    model = (OpenLaneScnn() if args.openlane else VggScnn()).eval()
    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'], strict=True)
    vehicle = None if args.openlane else YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [] if vehicle is None else [index for index, name in vehicle.names.items() if name in VEHICLES]
    results = {}
    for path in datasets:
        results[path.name] = {'manifest_sha256': digest(path/'manifest.json'),
                              'annotations_sha256': digest(path/'annotations.json'),
                              **evaluate(read_road_group(path), model, vehicle, classes, args.openlane)}
    output.mkdir()
    with (output/'report.json').open('x') as stream:
        stream.write(dump({'scope': 'Fixed SCNN inference, followed by Song visible-paint variants.',
                           'weights_sha256': digest(args.weights),
                           'vehicle_sha256': digest(DEFAULT_SEG_WEIGHTS) if vehicle is not None else None,
                           'architecture': 'openlane_category' if args.openlane else 'culane_instance',
                           'datasets': results}))


if __name__ == '__main__':
    main()

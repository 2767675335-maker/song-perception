"""Read sparse road-label pilots without silently changing unknown to background."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def contained(root, relative):
    path = (root/relative).resolve()
    if root not in path.parents:
        raise ValueError('Dataset path escapes root')
    return path


class RoadPilotDataset(Dataset):
    """Inspect geometry and directions; not a complete negative-supervision dataset."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        if self.manifest.get('schema') != 'song_sparse_road_pilot_v1':
            raise ValueError('Unsupported dataset schema')
        if self.manifest.get('direction_order') != ['straight','left','right','u_turn']:
            raise ValueError('Unexpected direction order')
        self.frames = self.manifest['frames']

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        row = self.frames[index]
        folder = contained(self.root,row['folder'])
        image = cv2.imread(str(folder/'image.jpg'),cv2.IMREAD_COLOR)
        def read(name):
            array = cv2.imread(str(folder/name),cv2.IMREAD_UNCHANGED)
            if array is None or array.ndim != 2:
                raise ValueError('Missing or invalid '+name)
            return array
        lane = read('lane_geometry.png')
        arrow = read('arrow_region.png')
        instance = read('arrow_instances.png')
        ignore = read('ignore.png')
        if image is None:
            raise ValueError('Missing image')
        shape = image.shape[:2]
        if any(x.shape != shape for x in (lane,arrow,instance,ignore)):
            raise ValueError('Image/mask shape mismatch')
        if list(shape[::-1]) != row['image_size']:
            raise ValueError('Manifest/image size mismatch')
        if instance.dtype != np.uint16:
            raise ValueError('Instance mask must be uint16')
        for mask in (lane,arrow):
            if not set(np.unique(mask)).issubset({0,1,255}):
                raise ValueError('Invalid semantic mask values')
            if np.any(mask[ignore>0] != 255):
                raise ValueError('Ignore area contains supervised semantic pixels')
        if np.any(instance[ignore>0] != 0):
            raise ValueError('Ignore area contains supervised instance pixels')
        meta = json.loads((folder/'arrow_directions.json').read_text())
        if meta['direction_order'] != self.manifest['direction_order']:
            raise ValueError('Instance direction order mismatch')
        instances = meta['instances']
        ids = [x['instance_id'] for x in instances]
        if len(ids) != len(set(ids)) or any(type(x) is not int or x<1 for x in ids):
            raise ValueError('Invalid instance IDs')
        if set(np.unique(instance))-{0}-set(ids):
            raise ValueError('Mask refers to missing instance metadata')
        targets = []
        masks = []
        for item in instances:
            expected = [int(d in item['directions']) for d in meta['direction_order']]
            if not any(expected) or item['direction_targets'] != expected:
                raise ValueError('Direction targets mismatch')
            mask = instance==item['instance_id']
            if int(mask.sum()) != item['visible_export_pixels'] or not mask.any():
                raise ValueError('Instance pixel count mismatch/empty instance')
            if np.any(arrow[mask] != 1):
                raise ValueError('Instance pixels outside arrow positives')
            targets.append(expected)
            masks.append(mask)
        return {'frame':row['frame'],
                'image':torch.from_numpy(cv2.cvtColor(image,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()/255.,
                'lane':torch.from_numpy(lane.astype(np.int64)),
                'arrow':torch.from_numpy(arrow.astype(np.int64)),
                'instance_masks':torch.from_numpy(np.stack(masks) if masks else np.empty((0,*shape),bool)),
                'directions':torch.tensor(targets,dtype=torch.float32).reshape(-1,4)}


def training_blockers(dataset):
    """Recompute basic coverage; manifest claims alone do not enable training."""
    stats = {'frames':len(dataset),'lane_positive_pixels':0,'arrow_positive_pixels':0,
             'lane_background_pixels':0,'arrow_background_pixels':0,
             'direction_positive_instances':[0,0,0,0]}
    for i in range(len(dataset)):
        sample = dataset[i]
        for name in ('lane','arrow'):
            stats[name+'_positive_pixels'] += int((sample[name]==1).sum())
            stats[name+'_background_pixels'] += int((sample[name]==0).sum())
        stats['direction_positive_instances'] = [a+int(b) for a,b in zip(
            stats['direction_positive_instances'],sample['directions'].sum(0).tolist())]
    blockers = []
    for name in ('lane','arrow'):
        if not stats[name+'_background_pixels']:
            blockers.append(f'{name}: no verified background supervision')
        if not stats[name+'_positive_pixels']:
            blockers.append(f'{name}: no positive supervision')
    if not stats['direction_positive_instances'][3]:
        blockers.append('u_turn: no positive instances')
    if dataset.manifest.get('training_ready') is not True:
        blockers.append('annotation quality not approved for training')
    # This pilot schema carries no drive/object split membership, so cannot establish isolation.
    blockers.append('independent drive/object train-validation split not defined in pilot schema')
    return stats,blockers


def masked_binary_loss(logits, labels):
    """Labels: positive=1, reviewed negative=0, unknown/ignore=255."""
    if logits.shape != labels.shape:
        raise ValueError('Logit/label shape mismatch')
    if not torch.all((labels==0)|(labels==1)|(labels==255)):
        raise ValueError('Invalid label value')
    valid = labels != 255
    if not valid.any():
        raise ValueError('No supervised pixels; cannot optimize this target')
    return torch.nn.functional.binary_cross_entropy_with_logits(logits[valid],labels[valid].to(logits.dtype))

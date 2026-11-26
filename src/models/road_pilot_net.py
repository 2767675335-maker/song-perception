"""Small joint road baseline for sparse-supervision feasibility experiments."""
import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs,outputs,3,padding=1),nn.ReLU(inplace=True),
                         nn.Conv2d(outputs,outputs,3,padding=1),nn.ReLU(inplace=True))


class RoadPilotNet(nn.Module):
    """Two semantic logits and four dense direction logits, without GT at inference."""
    def __init__(self):
        super().__init__()
        self.low = block(3,12)
        self.mid = block(12,24)
        self.deep = block(24,48)
        self.up_mid = block(72,24)
        self.up_low = block(36,12)
        self.head = nn.Conv2d(12,6,1)

    def forward(self, image):
        low = self.low(image)
        mid = self.mid(F.avg_pool2d(low,2))
        deep = self.deep(F.avg_pool2d(mid,2))
        up = self.up_mid(torch.cat([F.interpolate(deep,size=mid.shape[-2:],mode='bilinear',align_corners=False),mid],1))
        up = self.up_low(torch.cat([F.interpolate(up,size=low.shape[-2:],mode='bilinear',align_corners=False),low],1))
        return self.head(up)


def sparse_road_loss(logits, samples):
    """Balance observed positive/negative sets; ignore unknown pixels completely.

    Direction BCE pools each annotated instance equally, avoiding area weighting.
    A missing task contributes no loss. These are training losses, not accuracy.
    """
    if logits.ndim != 4 or logits.shape[1] != 6 or len(samples)!=len(logits):
        raise ValueError('Expected Bx6xHxW logits matching samples')
    terms = {}
    for channel,name in enumerate(('lane','arrow')):
        labels = torch.stack([s[name] for s in samples]).to(logits.device)
        if labels.shape != logits[:,channel].shape:
            raise ValueError('Semantic target dimensions differ')
        if not torch.all((labels==0)|(labels==1)|(labels==255)):
            raise ValueError('Invalid semantic label')
        pieces = []
        for value in (0,1):
            selected = labels==value
            if selected.any():
                values = logits[:,channel][selected]
                pieces.append(F.binary_cross_entropy_with_logits(values,torch.full_like(values,float(value))))
        if pieces:
            terms[name] = torch.stack(pieces).mean()
    direction_terms = []
    for index,sample in enumerate(samples):
        masks = sample['instance_masks'].to(logits.device)
        targets = sample['directions'].to(logits.device)
        if len(masks)!=len(targets) or targets.shape != (len(masks),4):
            raise ValueError('Instance/direction mismatch')
        for mask,target in zip(masks,targets):
            if mask.shape != logits.shape[-2:] or not mask.any():
                raise ValueError('Invalid or empty instance mask')
            if not torch.all((target==0)|(target==1)) or not target.any():
                raise ValueError('Invalid direction target')
            direction_terms.append(F.binary_cross_entropy_with_logits(logits[index,2:,mask].mean(1),target))
    if direction_terms:
        terms['directions'] = torch.stack(direction_terms).mean()
    if not terms:
        raise ValueError('No observed supervision in batch')
    return torch.stack(list(terms.values())).mean(),terms

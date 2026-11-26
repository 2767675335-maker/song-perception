#!/usr/bin/env python3
"""CPU input/gradient smoke check; never creates a trained checkpoint."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets.road_pilot import RoadPilotDataset, masked_binary_loss, training_blockers


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'data/processed/company_lane_pilot_v1')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/company_lane_test/pilot_cpu_check')
    args=parser.parse_args()
    out=args.output.resolve()
    if (ROOT/'outputs').resolve() not in out.parents or out.exists():
        parser.error('Output must be a new directory inside Song/outputs')
    torch.set_num_threads(2)
    dataset=RoadPilotDataset(args.dataset)
    stats,blockers=training_blockers(dataset)
    # A tiny untrained diagnostic head checks tensor order and ignore gradients only.
    # No optimizer or parameter update and no model checkpoint is saved.
    torch.manual_seed(666)
    head=torch.nn.Conv2d(3,2,1)
    sample=dataset[0]
    logits=head(sample['image'].unsqueeze(0))
    logits.retain_grad()
    loss=masked_binary_loss(logits[0,0],sample['lane'])
    loss.backward()
    assert torch.all(logits.grad[0,0][sample['lane']==255]==0)
    assert torch.isfinite(loss) and torch.isfinite(head.weight.grad).all()
    with torch.no_grad():
        sample=dataset[next(i for i in range(len(dataset)) if len(dataset[i]['directions']))]
        features=torch.nn.functional.avg_pool2d(sample['image'].unsqueeze(0),4)
        assert features.shape[1]==3
    report={'status':'cpu_input_and_ignore_gradient_check_passed','statistics':stats,
            'training_ready':False,'training_blockers':blockers,
            'checks':[f'all {len(dataset)} frames decoded and target dimensions validated',
                      'instance masks matched direction metadata and positive arrow pixels',
                      'ignored pixels produce zero loss gradient',
                      'finite CPU backward pass through a diagnostic 1x1 head'],
            'dataset_manifest_sha256':hashlib.sha256((args.dataset/'manifest.json').read_bytes()).hexdigest(),
            'torch_version':torch.__version__,'training_started':False,'checkpoint_created':False,
            'note':'Diagnostic head is not a lane detection model and its loss is not a model-quality metric.'}
    out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

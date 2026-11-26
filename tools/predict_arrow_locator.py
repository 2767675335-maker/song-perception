#!/usr/bin/env python3
"""Reload a sparse locator for image-only candidates, no label or ROI input."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from train_arrow_locator import ROOT,ArrowLocator,decode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/road_training/arrow_locator_upper_v2/last.pt')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();image_path=args.image.resolve();out=args.output.resolve()
    if ROOT not in image_path.parents or (ROOT/'outputs').resolve() not in out.parents or out.exists():
        parser.error('Use Song image copy and a new output inside Song/outputs')
    torch.set_num_threads(2)
    raw_checkpoint=args.checkpoint.read_bytes()
    state=torch.load(io.BytesIO(raw_checkpoint),weights_only=True,map_location='cpu')
    if state.get('schema')!='song_sparse_arrow_locator_v1':parser.error('Unsupported locator schema')
    model=ArrowLocator().eval();model.load_state_dict(state['state_dict'],strict=True)
    raw=image_path.read_bytes();im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
    if im is None:parser.error('Cannot decode image')
    width,height=state['input_size']
    tensor=torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()[None]/255
    tensor=F.interpolate(tensor,size=(height,width),mode='bilinear',align_corners=False)
    with torch.no_grad():outputs=model(tensor)[0]
    candidates=decode(outputs,width,height);overlay=im.copy()
    for index,c in enumerate(candidates,1):
        a,b,cc,d=c['box']
        c['native_box']=[a/width*im.shape[1],b/height*im.shape[0],cc/width*im.shape[1],d/height*im.shape[0]]
        c['directions_at_0_5']=[name for name,prob in zip(state['direction_order'],c['direction_probabilities']) if prob>=.5]
        x1,y1,x2,y2=[int(v) for v in c['native_box']]
        cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,165,255),1)
        cv2.putText(overlay,f'C{index}',(x1,max(12,y1-3)),0,.4,(0,165,255),1)
    out.mkdir(parents=True);assert cv2.imwrite(str(out/'candidates.jpg'),overlay)
    np.save(out/'center_logits.npy',outputs[0].numpy())
    report={'schema':'song_arrow_locator_image_inference_v1','image_sha256':hashlib.sha256(raw).hexdigest(),
            'checkpoint_sha256':hashlib.sha256(raw_checkpoint).hexdigest(),'ground_truth_used':False,
            'roi_restriction':None,'native_size':[im.shape[1],im.shape[0]],'candidate_count':len(candidates),
            'candidates':candidates,'threshold':.5,'threshold_calibrated':False,'independent_accuracy':None,
            'limits':'Sparse training baseline; all boxes are candidates, unknown regions and direction outputs unverified.'}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'candidate_count':len(candidates),'ground_truth_used':False,'output':str(out)},indent=2))


if __name__=='__main__':main()

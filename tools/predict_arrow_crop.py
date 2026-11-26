#!/usr/bin/env python3
"""Direction inference given an externally supplied box; does not detect arrows."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from diagnose_arrow_crops import ArrowCropNet, ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--box',type=int,nargs=4,required=True,metavar=('X1','Y1','X2','Y2'))
    p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/road_training/arrow_crop_diagnosis_v1/last.pt')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();image_path=a.image.resolve();out=a.output.resolve()
    if ROOT not in image_path.parents or (ROOT/'outputs').resolve() not in out.parents or out.exists():
        p.error('Use Song image copies and a new output directory inside Song/outputs')
    torch.set_num_threads(2)
    raw=image_path.read_bytes();image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if image is None:p.error('Cannot decode input image')
    x1,y1,x2,y2=a.box
    if not 0<=x1<x2<=image.shape[1] or not 0<=y1<y2<=image.shape[0]:
        p.error('Box must be nonempty, half-open, in the input image pixel coordinates')
    crop=image[y1:y2,x1:x2]
    tensor=torch.from_numpy(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()[None]/255
    tensor=F.interpolate(tensor,size=(64,64),mode='bilinear',align_corners=False)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if state.get('schema')!='song_arrow_crop_diagnostic_v1':p.error('Unsupported checkpoint')
    model=ArrowCropNet().eval();model.load_state_dict(state['state_dict'],strict=True)
    with torch.no_grad():probabilities=model(tensor).sigmoid()[0].tolist()
    out.mkdir(parents=True)
    assert cv2.imwrite(str(out/'crop.jpg'),crop)
    report={'status':'image_and_external_box_forward_passed','image':str(image_path),
            'image_sha256':hashlib.sha256(raw).hexdigest(),'box_half_open':a.box,
            'probabilities':dict(zip(state['direction_order'],probabilities)),
            'directions_at_0_5':[d for d,v in zip(state['direction_order'],probabilities) if v>=.5],
            'threshold':.5,'threshold_calibrated':False,
            'checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
            'requires_external_box':True,'mask_used_in_forward':False,'arrow_detected':None,
            'independent_accuracy':None,'limits':'Diagnostic classifier fitted on seven instances. External box does not establish an arrow is present; predictions on arbitrary crops are unverified.'}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

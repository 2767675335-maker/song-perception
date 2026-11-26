#!/usr/bin/env python3
"""Image-only model candidate extraction plus experimental crop classification."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from diagnose_arrow_crops import ArrowCropNet, ROOT
sys.path.insert(0,str(ROOT))
from src.models.road_pilot_net import RoadPilotNet


def component_boxes(probabilities,threshold=.6,min_area=12,padding=.15):
    if probabilities.ndim!=2 or not np.isfinite(probabilities).all():
        raise ValueError('Expected finite HxW probabilities')
    if not 0<threshold<1 or min_area<1 or padding<0:
        raise ValueError('Invalid candidate settings')
    count,labels,stats,_=cv2.connectedComponentsWithStats((probabilities>=threshold).astype(np.uint8),8)
    h,w=probabilities.shape;result=[]
    for index in range(1,count):
        x,y,bw,bh,area=map(int,stats[index])
        if area<min_area:continue
        dx,dy=max(1,round(bw*padding)),max(1,round(bh*padding))
        result.append({'box':[max(0,x-dx),max(0,y-dy),min(w,x+bw+dx),min(h,y+bh+dy)],
                       'component_box':[x,y,x+bw,y+bh],'component_area_pixels':area,
                       'mean_arrow_response':float(probabilities[labels==index].mean())})
    return result


def run(image_path,output,segmentation_checkpoint,classifier_checkpoint,threshold=.6,min_area=12):
    image_path=Path(image_path).resolve();output=Path(output).resolve()
    if ROOT not in image_path.parents or (ROOT/'outputs').resolve() not in output.parents or output.exists():
        raise ValueError('Use Song local images and a new output under Song/outputs')
    torch.set_num_threads(2)
    seg_raw=Path(segmentation_checkpoint).read_bytes();cls_raw=Path(classifier_checkpoint).read_bytes()
    import io
    seg=torch.load(io.BytesIO(seg_raw),weights_only=True,map_location='cpu')
    cls=torch.load(io.BytesIO(cls_raw),weights_only=True,map_location='cpu')
    if seg.get('schema')!='song_road_pilot_checkpoint_v1' or cls.get('schema')!='song_arrow_crop_diagnostic_v1':
        raise ValueError('Unsupported checkpoint schema')
    detector=RoadPilotNet().eval();detector.load_state_dict(seg['state_dict'],strict=True)
    classifier=ArrowCropNet().eval();classifier.load_state_dict(cls['state_dict'],strict=True)
    raw=image_path.read_bytes();im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
    if im is None:raise ValueError('Cannot decode image')
    width=seg['config']['width'];height=round(im.shape[0]*width/im.shape[1])
    resized=cv2.resize(im,(width,height),interpolation=cv2.INTER_AREA)
    tensor=torch.from_numpy(cv2.cvtColor(resized,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()[None]/255
    with torch.no_grad():probabilities=detector(tensor)[0,1].sigmoid().numpy()
    proposals=component_boxes(probabilities,threshold,min_area)
    overlay=im.copy();records=[]
    for i,proposal in enumerate(proposals):
        x1,y1,x2,y2=proposal['box']
        # Convert into the input image's coordinates, preserving full extent.
        box=[int(np.floor(x1*im.shape[1]/width)),int(np.floor(y1*im.shape[0]/height)),
             min(im.shape[1],int(np.ceil(x2*im.shape[1]/width))),min(im.shape[0],int(np.ceil(y2*im.shape[0]/height)))]
        a,b,c,d=box;crop=im[b:d,a:c]
        rgb=torch.from_numpy(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()[None]/255
        rgb=F.interpolate(rgb,size=(64,64),mode='bilinear',align_corners=False)
        with torch.no_grad():scores=classifier(rgb).sigmoid()[0].tolist()
        records.append({**proposal,'box_at_model_resolution':proposal['box'],'box_native_half_open':box,
                        'id':i+1,'direction_probabilities':dict(zip(cls['direction_order'],scores)),
                        'directions_at_0_5':[k for k,v in zip(cls['direction_order'],scores) if v>=.5],
                        'status':'unverified_candidate_not_confirmed_arrow'})
        cv2.rectangle(overlay,(a,b),(c-1,d-1),(0,165,255),2)
        cv2.putText(overlay,f'C{i+1}',(a,max(20,b-4)),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,165,255),2)
    output.mkdir(parents=True)
    assert cv2.imwrite(str(output/'candidates.jpg'),overlay)
    assert cv2.imwrite(str(output/'arrow_response.png'),np.rint(probabilities*65535).astype(np.uint16))
    report={'schema':'song_arrow_image_candidate_v1','status':'image_only_pipeline_completed','image':str(image_path),
            'image_sha256':hashlib.sha256(raw).hexdigest(),'native_size':[im.shape[1],im.shape[0]],
            'model_size':[width,height],'ground_truth_used':False,'roi_restriction':None,
            'threshold':threshold,'threshold_calibrated':False,'min_component_area':min_area,
            'segmentation_checkpoint_sha256':hashlib.sha256(seg_raw).hexdigest(),
            'classifier_checkpoint_sha256':hashlib.sha256(cls_raw).hexdigest(),
            'candidate_count':len(records),'candidates':records,'independent_accuracy':None,
            'limits':['Candidate extraction and RGB classification use only the image, no labels or manual boxes.',
                      'Segmentation and classifier fitted on sparse drafts; proposals are not confirmed detections.',
                      'Classifier has no background/rejection class and will assign directions to non-arrow crops.',
                      'Unknown pixels cannot be used as labelled background to calculate precision.']}
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--segmentation-checkpoint',type=Path,default=ROOT/'outputs/road_training/pilot_right_v6/last.pt')
    p.add_argument('--classifier-checkpoint',type=Path,default=ROOT/'outputs/road_training/arrow_crop_diagnosis_v1/last.pt')
    p.add_argument('--threshold',type=float,default=.6);p.add_argument('--min-area',type=int,default=12)
    a=p.parse_args()
    result=run(a.image,a.output,a.segmentation_checkpoint,a.classifier_checkpoint,a.threshold,a.min_area)
    print(json.dumps({'candidate_count':result['candidate_count'],'ground_truth_used':False,'output':str(a.output)},indent=2))


if __name__=='__main__':main()

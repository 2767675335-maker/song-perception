#!/usr/bin/env python3
"""Reload a pilot checkpoint and infer probability maps on a Song image copy."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.road_pilot_net import RoadPilotNet


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--image',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    out=a.output.resolve()
    if (ROOT/'outputs').resolve() not in out.parents or out.exists():
        p.error('Use a new output inside Song/outputs')
    image_path=a.image.resolve()
    if ROOT not in image_path.parents:
        p.error('Use a local image copy inside Song')
    torch.set_num_threads(2)
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    schema = checkpoint.get('schema')
    lane_only = schema == 'song_lane_pilot_checkpoint_v1'
    if schema != 'song_road_pilot_checkpoint_v1' and not lane_only:
        p.error('Unsupported checkpoint schema')
    model=RoadPilotNet().eval()
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    raw=image_path.read_bytes()
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        p.error('Cannot decode image')
    if lane_only:
        width, height = checkpoint['input_size']
    else:
        width = checkpoint['config']['width']
        height = round(image.shape[0]*width/image.shape[1])
    resized=cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
    tensor=torch.from_numpy(cv2.cvtColor(resized,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()[None]/255
    with torch.no_grad():
        prediction=model(tensor).sigmoid()[0].numpy()
    assert prediction.shape==(6,height,width) and np.isfinite(prediction).all()
    out.mkdir(parents=True)
    if lane_only:
        probability = cv2.resize(prediction[0], image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        threshold = checkpoint['positive_threshold']
        mask = (probability >= threshold).astype(np.uint8)
        overlay = image.copy()
        overlay[mask > 0] = (65, 230, 80)
        encoded = np.rint(probability*65535).astype(np.uint16)
        for name, pixels in [('lane_probability.png', encoded), ('lane_mask.png', mask),
                             ('preview.jpg', cv2.addWeighted(image, .6, overlay, .4, 0))]:
            if not cv2.imwrite(str(out/name), pixels):
                raise OSError(f'Unable to save {name}')
        report = {'status': 'lane_checkpoint_reload_and_image_only_forward_passed',
                  'checkpoint_sha256': hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                  'image_sha256': hashlib.sha256(raw).hexdigest(), 'epochs': checkpoint['epochs'],
                  'input_size': [width, height], 'output_size': list(image.shape[1::-1]),
                  'threshold': threshold, 'positive_pixels': int(mask.sum()),
                  'output': 'Native-resolution lane probability and binary mask'}
        (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    names=['lane','arrow','straight','left','right','u_turn']
    # Direction logits are trained only on sparse arrow instances; full-image values are not standalone labels.
    np.savez_compressed(out/'probabilities.npz',**dict(zip(names,prediction)))
    panels=[resized]
    for channel,name in enumerate(names):
        values=np.rint(prediction[channel]*65535).astype(np.uint16)
        assert cv2.imwrite(str(out/f'{name}_probability.png'),values)
        if channel<2:
            heat=cv2.applyColorMap((prediction[channel]*255).astype(np.uint8),cv2.COLORMAP_TURBO)
            panels.append(cv2.addWeighted(resized,.45,heat,.55,0))
    assert cv2.imwrite(str(out/'preview.jpg'),np.hstack(panels))
    report={'status':'checkpoint_reload_and_image_only_forward_passed','ground_truth_used':False,
            'checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
            'image':str(image_path),'image_sha256':hashlib.sha256(raw).hexdigest(),
            'input_size':[width,height],'output_shape':list(prediction.shape),
            'png_encoding':'uint16 probability * 65535','npz_encoding':'float32 [0,1]',
            'checkpoint_epoch':checkpoint['epoch'],'checkpoint_steps':checkpoint['steps'],
            'device':'cpu','independent_validation':False,
            'limits':'Pilot probability maps only. No instance extraction, direction decision, or independent detection accuracy.'}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

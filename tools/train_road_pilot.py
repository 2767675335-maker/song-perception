#!/usr/bin/env python3
"""Explicit sparse-label fitting experiment, not independent accuracy evaluation."""
import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets.road_pilot import RoadPilotDataset, training_blockers
from src.models.road_pilot_net import RoadPilotNet, sparse_road_loss


def resize_sample(sample, width):
    # Keep mask categories using nearest sampling; never infer unknown background.
    h,w = sample['image'].shape[-2:]
    shape = (round(h*width/w),width)
    result = dict(sample)
    result['image'] = F.interpolate(sample['image'][None],size=shape,mode='bilinear',align_corners=False)[0]
    for key in ('lane','arrow'):
        result[key] = F.interpolate(sample[key][None,None].float(),size=shape,mode='nearest')[0,0].long()
    if len(sample['instance_masks']):
        masks = F.interpolate(sample['instance_masks'][:,None].float(),size=shape,mode='nearest')[:,0].bool()
        kept = masks.flatten(1).any(1)
        if not kept.all():
            raise ValueError('Resolution removes an arrow instance; increase width')
        result['instance_masks'] = masks
    else:
        result['instance_masks'] = torch.empty((0,*shape),dtype=torch.bool)
    return result


def evaluate_fit(model,samples,device,batch_size):
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0,len(samples),batch_size):
            batch = samples[start:start+batch_size]
            logits = model(torch.stack([sample['image'] for sample in batch]).to(device))
            loss,_ = sparse_road_loss(logits,batch)
            values.append(float(loss))
    return sum(values)/len(values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'data/processed/company_lane_pilot_v5')
    p.add_argument('--output',type=Path)
    p.add_argument('--mode',choices=['pilot-fit','formal'],default='formal')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--width',type=int,default=480)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=14)
    p.add_argument('--resume',type=Path,help='Continue last.pt into a new output; --epochs is total target epochs')
    p.add_argument('--initialize-from',type=Path,help='Load model weights only; optimizer restarts for a revised pilot dataset')
    p.add_argument('--finetune-lr',type=float,help='Explicitly change learning rate after restoring optimizer; requires --resume')
    p.add_argument('--execute',action='store_true')
    a = p.parse_args()
    if a.epochs<1 or a.width<240 or a.width>960 or a.lr<=0 or a.threads<1 or a.batch_size<1:
        p.error('Invalid epochs/width/lr/threads')
    if a.finetune_lr is not None and (not a.resume or a.finetune_lr<=0):
        p.error('--finetune-lr requires --resume and a positive learning rate')
    if a.resume and a.initialize_from:
        p.error('--resume and --initialize-from are mutually exclusive')
    data_root = a.dataset.resolve()
    if (ROOT/'data/processed').resolve() not in data_root.parents:
        p.error('Use a dataset copy under Song/data/processed')
    dataset = RoadPilotDataset(data_root)
    torch.set_num_threads(a.threads)
    stats,blockers = training_blockers(dataset)
    if a.mode=='formal':
        p.error('Formal training is unavailable for this pilot: '+ '; '.join(blockers))
    device = 'cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
    if device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; use --device cpu for the pilot fit')
    out = (a.output or ROOT/'outputs/road_training'/datetime.now().strftime('pilot_fit_%Y%m%d-%H%M%S')).resolve()
    if (ROOT/'outputs').resolve() not in out.parents or out.exists():
        p.error('Use a new output directory under Song/outputs')
    print(f'[plan] explicit pilot fitting: {len(dataset)} frames, device={device}, epochs={a.epochs}; no validation accuracy',flush=True)
    if not a.execute:
        return
    torch.manual_seed(666);random.seed(666);np.random.seed(666)
    samples = [resize_sample(dataset[i],a.width) for i in range(len(dataset))]
    model = RoadPilotNet().to(device)
    if a.initialize_from:
        initialization=torch.load(a.initialize_from,map_location=device,weights_only=True)
        if initialization.get('schema')!='song_road_pilot_checkpoint_v1':
            p.error('Unsupported initialization checkpoint')
        model.load_state_dict(initialization['state_dict'],strict=True)
    optimizer = torch.optim.Adam(model.parameters(),lr=a.lr)
    # Immutable input provenance: hash all artifacts used by this run.
    input_hashes = {str(path.relative_to(data_root)):hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in data_root.rglob('*') if path.is_file()}
    start_epoch,steps=0,0
    if a.resume:
        state=torch.load(a.resume,map_location=device,weights_only=True)
        if state.get('schema')!='song_road_pilot_checkpoint_v1':
            p.error('Unsupported resume checkpoint')
        old_config=state['config']
        for key,value in [('input_hashes',input_hashes),('width',a.width),('batch_size',a.batch_size),('lr',a.lr)]:
            if old_config.get(key)!=value:
                p.error(f'Resume {key} differs from checkpoint; use its original dataset/configuration')
        model.load_state_dict(state['state_dict'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
        if a.finetune_lr is not None:
            a.lr=a.finetune_lr
            for group in optimizer.param_groups:
                group['lr']=a.lr
        start_epoch,steps=state['epoch'],state['steps']
        if start_epoch>=a.epochs:
            p.error('--epochs must exceed completed checkpoint epochs')
        # Reconstruct the deterministic epoch shuffle sequence.
        for _ in range(start_epoch):
            order=list(range(len(samples)));random.shuffle(order)
    parameters_before = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    config = {'mode':'pilot-fit','device':device,'epochs':a.epochs,'width':a.width,'lr':a.lr,'seed':666,'batch_size':a.batch_size,
              'dataset':str(data_root),'training_frames':[s['frame'] for s in samples],
              'validation_frames':[],'formal_training_ready':False,'training_blockers':blockers,
              'dataset_statistics':stats,'direction_order':dataset.manifest['direction_order'],
              'input_hashes':input_hashes,'architecture':'RoadPilotNet v1; small encoder-decoder, 6 output logits',
              'model_code_sha256':hashlib.sha256((ROOT/'src/models/road_pilot_net.py').read_bytes()).hexdigest(),
              'training_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'versions':{'torch':str(torch.__version__),'opencv':cv2.__version__,'numpy':np.__version__},
              'note':'All samples used to fit. No held-out accuracy, no best-checkpoint selection. Draft labels are used only for feasibility.'}
    config['resume_checkpoint']=str(a.resume.resolve()) if a.resume else None
    config['starting_epoch']=start_epoch
    config['explicit_finetune_learning_rate']=a.finetune_lr
    config['initialize_from']=str(a.initialize_from.resolve()) if a.initialize_from else None
    config['initialization_checkpoint_sha256']=hashlib.sha256(a.initialize_from.read_bytes()).hexdigest() if a.initialize_from else None
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    initial = evaluate_fit(model,samples,device,a.batch_size)
    started = time.monotonic()
    history = []
    lowest_fit=float('inf')
    lowest_fit_epoch=None
    with (out/'metrics.jsonl').open('w') as log:
        for epoch in range(start_epoch+1,a.epochs+1):
            model.train()
            order=list(range(len(samples)));random.shuffle(order)
            losses=[]
            for start in range(0,len(order),a.batch_size):
                batch=[samples[index] for index in order[start:start+a.batch_size]]
                optimizer.zero_grad(set_to_none=True)
                logits=model(torch.stack([sample['image'] for sample in batch]).to(device))
                loss,terms=sparse_road_loss(logits,batch)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss; stopping')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
                optimizer.step();steps+=1
                losses.append(float(loss.detach()))
            fit_loss=evaluate_fit(model,samples,device,a.batch_size)
            row={'epoch':epoch,'steps':steps,'optimization_loss':sum(losses)/len(losses),'training_set_fit_loss':fit_loss}
            history.append(row);log.write(json.dumps(row)+'\n');log.flush()
            print(f'[train] epoch {epoch}/{a.epochs} steps={steps} train_fit_loss={fit_loss:.5f}',flush=True)
            # Save completed epochs for recovery; these are last-epoch weights, not a validated best model.
            temporary=out/'last.tmp'
            torch.save({'schema':'song_road_pilot_checkpoint_v1','state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'optimizer':optimizer.state_dict(),'epoch':epoch,'steps':steps,'config':config},temporary)
            temporary.replace(out/'last.pt')
            if fit_loss<lowest_fit:
                lowest_fit,lowest_fit_epoch=fit_loss,epoch
                # A training-fit diagnostic snapshot, never a validation-selected best model.
                temporary=out/'lowest_fit.tmp'
                shutil.copyfile(out/'last.pt',temporary)
                temporary.replace(out/'lowest_training_fit.pt')
    changed=any(not torch.equal(parameters_before[k],v.detach().cpu()) for k,v in model.state_dict().items())
    assert changed and steps>0
    model.eval()
    preview_frames=['frame_002549.json','2026-08-26-16-44-44_frame_001595','2026-08-26-16-28-35_frame_002310']
    cards=[]
    with torch.no_grad():
        for index,sample in enumerate(samples):
            if sample['frame'] not in preview_frames:
                continue
            probabilities=model(sample['image'][None].to(device))[0].sigmoid().cpu().numpy()
            im=(sample['image'].permute(1,2,0).numpy()*255).astype(np.uint8)
            im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
            panels=[im]
            for channel in (0,1):
                heat=cv2.applyColorMap((probabilities[channel]*255).astype(np.uint8),cv2.COLORMAP_TURBO)
                panels.append(cv2.addWeighted(im,.45,heat,.55,0))
            name=f'fit_preview_{index:02}.jpg'
            assert cv2.imwrite(str(out/name),np.hstack(panels))
            cards.append(f'<h3>{sample["frame"]}</h3><img src="{name}">')
    for rel,digest in input_hashes.items():
        assert hashlib.sha256((data_root/rel).read_bytes()).hexdigest()==digest, 'Input changed during training'
    report={'status':'pilot_training_completed','training_started':True,'optimizer_steps':steps,
            'optimizer_steps_this_run':steps-(state['steps'] if a.resume else 0),'starting_epoch':start_epoch,
            'epochs_completed':a.epochs,'device':device,'elapsed_seconds':round(time.monotonic()-started,2),
            'parameters_changed':changed,'parameters':sum(p.numel() for p in model.parameters()),
            'initial_training_set_fit_loss':initial,'final_training_set_fit_loss':history[-1]['training_set_fit_loss'],
            'loss_decreased':history[-1]['training_set_fit_loss']<initial,
            'lowest_training_fit_loss_this_run':lowest_fit,'lowest_training_fit_epoch_this_run':lowest_fit_epoch,
            'lowest_training_fit_checkpoint':'lowest_training_fit.pt; selected on training loss only, not independently validated',
            'validation_metrics':None,'validation_frames':0,'checkpoint':'last.pt',
            'checkpoint_sha256':hashlib.sha256((out/'last.pt').read_bytes()).hexdigest(),
            'input_files_unchanged':True,'formal_training_ready':False,
            'limits':['Training-set fit only; no independent detection or lane accuracy.',
                      'Draft labels and limited directions/background; one u-turn-bearing instance.',
                      'Dense direction head is supervised inside labelled arrows; inference instances/postprocessing are not implemented.',
                      'Small baseline trained from scratch, not the final graduation model.']}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>道路模型短程试训</title>
<style>body{max-width:1500px;margin:30px auto;font:18px sans-serif}img{max-width:100%}</style>
<h1>道路模型短程试训：训练集拟合检查</h1><p>本次实际进行了反向传播和参数更新，并保存last.pt。全部样本都用于训练，没有独立验证集，因此不能报告检测准确率，也不代表正式模型完成。</p>
<p>下图从左至右：输入图、车道几何线概率热图、箭头区域概率热图。蓝色概率低、红色概率高；未标区域的预测未经验证。</p>
<p>四方向分支仍只是稀疏监督基线，尚未实现独立箭头实例提取与方向输出验收。</p>
<p><a href="report.json">实际训练报告</a> · <a href="metrics.jsonl">逐轮损失</a> · <a href="config.json">配置与输入哈希</a></p>'''+''.join(cards)+'</html>')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    print('[output]',out/'index.html',flush=True)


if __name__=='__main__':
    main()

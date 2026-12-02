import re, glob, csv, sys
base='/home/sti/桌面/Song/external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/eval'
rows=[]
for f in glob.glob(base+'/epoch_*/val/*/log_eval_*.txt'):
    if '/epoch_sweep/' not in f and '/epoch_80/val/val/' not in f: continue
    t=open(f).read()
    m=re.search(r'Car AP_R40@0.70, 0.70, 0.70:\n(.*)\n(.*)\n(.*)\n',t)
    if not m: continue
    e=int(re.search(r'epoch_(\d+)',f)[1])
    v={}
    for line in m.groups():
        k,nums=line.split('AP:'); v[k.strip()]=[float(x) for x in nums.split(',')]
    rows.append((e,v))
rows.sort()
w=csv.writer(open('/home/sti/桌面/Song/outputs/epoch_sweep/pointpillars_epochs.csv','w'))
w.writerow(['epoch']+[f'{k}_{d}' for k in ('3d','bev','bbox') for d in ('easy','mod','hard')])
for e,v in rows:
    w.writerow([e]+v['3d']+v['bev']+v['bbox'])
    print(f"{e:3d}  3D {v['3d'][0]:.2f}/{v['3d'][1]:.2f}/{v['3d'][2]:.2f}  BEV {v['bev'][0]:.2f}/{v['bev'][1]:.2f}/{v['bev'][2]:.2f}")
for i,k in [(1,'3d'),(1,'bev')]:
    b=max(rows,key=lambda r:r[1][k][i]); print(f'best {k} moderate: epoch {b[0]} {b[1][k][i]:.4f}')

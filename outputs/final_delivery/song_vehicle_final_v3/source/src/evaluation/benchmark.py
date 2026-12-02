"""统一测速循环：同步边界、预热排除、分阶段记录；不依赖CUDA。"""
import time
import numpy as np


def select_ids(ids, count):
    if count < 1 or not ids or len(ids) != len(set(ids)):
        raise ValueError('样本列表必须非空且不重复，count须为正数')
    return [ids[i] for i in np.linspace(0,len(ids)-1,min(count,len(ids)),dtype=int)]


def measure(adapter, ids, warmup=10, repeats=3, progress=None):
    if not ids or warmup < 1 or repeats < 1:
        raise ValueError('须有样本，warmup和repeats必须为正数')
    for index in range(warmup):
        batch=adapter.prepare(ids[index % len(ids)])
        output=adapter.forward(batch)
        result=adapter.finish(output,batch)
        adapter.synchronize()
        del batch,output,result
    rows=[]
    for repeat in range(repeats):
        for sample in ids:
            adapter.synchronize()
            adapter.reset_peak()
            start=time.perf_counter()
            batch=adapter.prepare(sample)
            adapter.synchronize()
            prepared=time.perf_counter()
            output=adapter.forward(batch)
            adapter.synchronize()
            inferred=time.perf_counter()
            result=adapter.finish(output,batch)
            adapter.synchronize()
            finished=time.perf_counter()
            row={'repeat':repeat+1,'frame_id':sample,'prepare_seconds':prepared-start,
                 'compute_seconds':inferred-prepared,'finish_seconds':finished-inferred,
                 'pipeline_seconds':finished-start,'detections':len(result),
                 'peak_allocated_mib':adapter.peak_mib()}
            rows.append(row)
            # 不让上一帧张量存活并抬高下一帧显存或耗时。
            del batch,output,result
            if progress:progress(row)
    return rows


def summarize(rows):
    if not rows:raise ValueError('不能汇总空测速记录')
    summary={}
    for key in ['prepare_seconds','compute_seconds','finish_seconds','pipeline_seconds']:
        values=np.array([r[key] for r in rows],dtype=float)
        if not np.isfinite(values).all() or np.any(values<=0):raise ValueError('计时必须为有限正数')
        summary[key]={'mean_ms':float(values.mean()*1000),'median_ms':float(np.median(values)*1000),
                      'p95_ms':float(np.percentile(values,95)*1000)}
    summary['serial_pipeline_fps']=1000/summary['pipeline_seconds']['mean_ms']
    summary['peak_allocated_mib']=max(r['peak_allocated_mib'] for r in rows)
    summary['measurements']=len(rows)
    return summary

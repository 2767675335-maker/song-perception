#!/usr/bin/env python3
"""Build a readable stage report and PNG from saved, unmodified predictions."""
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT/'outputs/road_training/yolo_arrow_consistent_image_check_v3'
    run = ROOT/'outputs/road_training/yolov8n_arrow_sparse_v2'
    out = ROOT/'outputs/road_training/arrow_detection_current'
    if out.exists():
        raise SystemExit('Refusing overwrite')
    report = json.loads((source/'report.json').read_text())
    training = json.loads((run/'report.json').read_text())
    checkpoint = run/'train/weights/last.pt'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != report['checkpoint_sha256'] or digest != training['checkpoint_sha256']:
        raise ValueError('Prediction/training checkpoints differ')
    if report['known_training_source_matches_iou_0_5'] != 7:
        raise ValueError('Stage report expected seven known source matches')
    standalone = json.loads((run/'standalone_reload_check/prediction.json').read_text())
    if standalone['checkpoint_sha256'] != digest or len(standalone['detections']) != 1:
        raise ValueError('Standalone inference check failed')
    right = next(row for row in report['full_source_images'] if row['frame'].endswith('002310'))
    actual = standalone['detections'][0]
    reference = right['predictions'][0]
    if max(abs(a-b) for a, b in zip(actual['box'], reference['box'])) > 1e-5 or abs(actual['score']-reference['score']) > 1e-6:
        raise ValueError('Standalone detector differs from evaluator')
    out.mkdir(parents=True)
    selections = [
        ('train_full_frame_002549.jpg', '训练来源：三个完整箭头'),
        ('train_full_2026-08-26-16-28-35_frame_002310.jpg', '训练来源：较小的纯右转箭头'),
        ('train_full_2026-08-26-16-44-44_frame_001595.jpg', '训练来源：直行＋掉头箭头区域'),
        ('new_frame_001400.jpg', '新片段：未检出箭头（结果仍需审核）'),
    ]
    for name, _ in selections:
        shutil.copyfile(source/name, out/name)
    new_cards = []
    for row in report['diagnostic_clip_images']:
        name = 'new_'+row['frame']+'.jpg'
        if not (out/name).exists():
            shutil.copyfile(source/name, out/name)
        new_cards.append(f'<figure><img loading="lazy" src="{name}"><figcaption>{row["frame"]}：预测{len(row["predictions"])}个箭头。新画面没有完整标签，空图不能当作检测正确。</figcaption></figure>')
    summary = {'schema': 'song_yolo_arrow_stage_report_v1', 'architecture': 'YOLOv8n',
               'latest_checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': digest,
               'training_run_epochs': 100, 'training_run_optimizer_steps': 400,
               'trained_on': '15 sparse full-scene development frames, 7 known arrow instances',
               'known_training_source_matches': 7, 'known_training_source_arrows': 7,
               'new_diagnostic_frames': 6, 'new_diagnostic_predictions': report['diagnostic_clip_prediction_count'],
               'crop_scale_probe_matches': report['training_tile_positive_matches'], 'crop_scale_probe_known_arrows': 5,
               'inference_protocol': 'Full image, AREA resize and centered padding consistent with training; no manual ROI or GT',
               'checkpoint_reload_and_standalone_inference_verified': True,
               'validation_metrics': None, 'formal_training_ready': False,
               'class_scope': 'Arrow regions only; direction output not part of detector',
               'limits': ['Seven source arrows participated in training; not independent accuracy.',
                          'New diagnostic clip had no predictions; recall cannot be inferred without complete labels.',
                          'Crop-scale probes failed: small pilot remains dependent on training scale/context.',
                          'Cannot claim final detection quality or deployment readiness.'],
               'company_source_access_this_iteration': 'none; all preparation and training from Song copies'}
    (out/'report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    known_cards = ''.join(f'<figure><img src="{name}"><figcaption>{caption}。绿色框是模型实际输出，只表示箭头区域。</figcaption></figure>' for name, caption in selections[:3])
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Song · YOLO箭头检测试验</title>
<style>*{box-sizing:border-box}body{font:18px system-ui,sans-serif;line-height:1.7;margin:30px auto;padding:0 20px;max-width:1040px;background:#f4f7fb;color:#17233b}h1{font-size:30px}h2{font-size:23px}img{width:100%;height:auto;border-radius:9px}figure{margin:20px 0}figcaption{font-size:16px;color:#435169;margin-top:7px}section{background:#fff;border:1px solid #e0e6ee;border-radius:12px;padding:20px;margin:20px 0}.notice{background:#fff1d2;border-left:5px solid #d78c1a;padding:15px;border-radius:6px}a{color:#175bb3}details{margin:20px 0}summary{cursor:pointer}.stats{display:flex;gap:16px;flex-wrap:wrap}.stats>div{flex:1;min-width:210px;background:#edf2fb;border-radius:8px;padding:15px}strong.big{font-size:28px;display:block}</style>
<h1>Song · YOLOv8n路面箭头试验</h1>
<p class="notice"><strong>已完成模型切换与试训，新的绿色框来自YOLO实际预测。新场景效果仍未通过验收。</strong></p>
<div class="stats"><div>原训练来源图<strong class="big">已标箭头 7 / 7 定位</strong>这些箭头用于训练，不能当独立准确率。</div><div>未参与训练的新片段<strong class="big">6帧 · 输出0个框</strong>没有完整标注，不能断言没有漏检。</div></div>
<section><h2>现在的检测画面</h2><p>本页仅显示路面箭头区域。框上分数是模型分数，不是准确率；直行、左转等方向尚未接入这个检测器。</p>'''+known_cards+'''</section>
<section><h2>新片段仍需检查</h2><p>下面没有人工补框或用真实标注替代预测。空图照实展示，尚未证明新路段能可靠识别。</p>'''+''.join(new_cards)+'''</section>
<section><h2>本次改了什么</h2><p>使用本机YOLOv8n预训练模型，先在完整箭头局部图上试训，再用15张真实场景图微调。未知区域在训练中忽略，只用明确背景和已有目标监督。</p><p>还修复了训练和推理缩放方式不一致的问题：统一整图缩放与居中填充，较小右转箭头恢复检出。未用手工框或裁天空、车头来过滤推理结果。</p><p>当前只有7个已标箭头实例，局部裁剪的尺度检查仍失败，说明模型依赖训练尺度和场景。后续应优先扩充不同路段的完整箭头标注，保留不参与调参的验证集。</p></section>
<details><summary>训练记录与详细检查</summary><p>本轮100轮CPU训练、400次参数更新，权重重载和独立推理入口核对通过。没有独立验证集，不报告AP。公司原文件没有修改，旧模型与失败记录保留。</p><p><a href="report.json">阶段结果</a> · <a href="../yolov8n_arrow_sparse_v2/report.json">实际训练记录</a> · <a href="../yolo_arrow_consistent_image_check_v3/index.html">所有检查图</a> · <a href="../untrained_clip_check_v1/reviewed_road_diagnostic/index.html">旧模型历史问题图</a></p></details>
<p><a href="overview.png">直接打开图片总览</a></p></html>''')
    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    title = ImageFont.truetype(font_path, 36)
    body = ImageFont.truetype(font_path, 27)
    canvas = Image.new('RGB', (1980, 1440), '#f4f7fb')
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 18), 'YOLOv8n 路面箭头试验 · 实际模型输出', font=title, fill='#17233b')
    draw.text((24, 75), '原训练来源已标箭头定位7/7；新片段6帧无框输出，尚不能认定检测合格。', font=body, fill='#9b3418')
    for index, (name, caption) in enumerate(selections):
        x, y = 20+(index % 2)*980, 140+(index//2)*620
        draw.text((x, y), caption, font=body, fill='#17233b')
        with Image.open(out/name) as im:
            canvas.paste(im.convert('RGB').resize((960, 540)), (x, y+42))
    draw.text((24, 1392), '7个标注实例仍是小样本。仅输出箭头区域；方向和独立新场景准确率尚未验证。', font=body, fill='#344156')
    canvas.save(out/'overview.png')
    direct = ROOT/'YOLO箭头试验结果.png'
    if direct.exists():
        raise SystemExit('Refusing to overwrite existing root overview')
    shutil.copyfile(out/'overview.png', direct)
    print(out/'index.html')
    print(direct)


if __name__ == '__main__':
    main()

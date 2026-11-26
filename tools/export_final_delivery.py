#!/usr/bin/env python3
"""Archive verified models and evidence; no inference, training or dataset copy."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'outputs/final_delivery/song_vehicle_final'
PIPELINE = ROOT / 'outputs/yolo_pipeline/20261118-182601-197559'
BENCH = ROOT / 'outputs/benchmark_comparison/20261119-095528-139468175'
PP = ROOT / 'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car'
DEMO = ROOT / 'outputs/demo_acceptance/1795055774730790333'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(folder):
    manifest = json.loads((folder / 'manifest.json').read_text())
    for item in manifest['files']:
        path = folder / item['path']
        if not path.is_file() or path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError(f'校验失败: {path}')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    expected = {item['path'] for item in manifest['files']} | {'manifest.json'}
    if actual != expected:
        raise ValueError('交付目录文件集合与清单不一致')
    print(f'[verified] {len(manifest["files"])} files: {folder}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--verify', type=Path, help='仅检查已解压交付包，不依赖训练环境')
    args = parser.parse_args()
    if args.verify:
        verify(args.verify.resolve())
        return
    output = args.output.resolve()
    archive = output.with_suffix('.zip')
    if output.exists() or archive.exists():
        parser.error('交付目录或 ZIP 已存在，请指定新 --output；不会覆盖归档')
    for folder in [BENCH / 'pointpillars', BENCH / 'yolo', PIPELINE / 'yolo_eval']:
        report = folder / ('manifest.json' if folder.name == 'yolo_eval' else 'report.json')
        if json.loads(report.read_text())['status'] != 'complete':
            raise ValueError(f'报告未完成: {report}')
    weights = [(PP / 'ckpt/checkpoint_epoch_80.pth', 'pointpillars', 'pointpillars_epoch80.pth'),
               (ROOT / 'outputs/yolo/yolov8n_car_seed666/weights/last.pt', 'yolo', 'yolov8n_epoch80.pt')]
    for source, model, _ in weights:
        report = json.loads((BENCH / model / 'report.json').read_text())
        if sha(source) != report['checkpoint_sha256']:
            raise ValueError(f'权重与实测报告不一致: {source}')
        demo_manifest = json.loads((DEMO / model / 'manifest.json').read_text())
        if demo_manifest['status'] != 'complete' or demo_manifest['checkpoint_sha256'] != sha(source):
            raise ValueError(f'权重与统一入口验收不一致: {source}')
    if (json.loads((DEMO / 'status.json').read_text())['status'] != 'complete'
            or not json.loads((DEMO / 'output_validation.json').read_text())['passed']
            or not json.loads((DEMO / 'pointpillars/verification.json').read_text())['passed']):
        raise ValueError('统一入口GPU验收未完成或未通过')
    output.mkdir(parents=True)
    def copy(source, target):
        destination = output / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    for source, _, name in weights:
        copy(source, 'models/' + name)
    copy(PP / 'song_pointpillar_car.yaml', 'configs/song_pointpillar_car.yaml')
    copy(ROOT / 'external/OpenPCDet/tools/cfgs/dataset_configs/song_kitti_dataset.yaml', 'configs/dataset_configs/song_kitti_dataset.yaml')
    copy(ROOT / 'configs/yolo/yolov8n_car.yaml', 'configs/yolov8n_car.yaml')
    copy(ROOT / 'outputs/yolo/yolov8n_car_seed666/args.yaml', 'configs/yolo_effective_training_args.yaml')
    for name in ['train.txt', 'val.txt']:
        copy(ROOT / 'data/processed/kitti_format/ImageSets' / name, 'splits/' + name)
    shutil.copytree(BENCH, output / 'reports/benchmark')
    for model in ['pointpillars_unified', 'yolo_unified']:
        shutil.copytree(PIPELINE / model, output / 'reports' / model)
    copy(PIPELINE / 'comparison.md', 'reports/unified_2d_comparison.md')
    copy(PIPELINE / 'yolo_eval/manifest.json', 'reports/yolo_standard_metrics.json')
    copy(ROOT / 'outputs/localization_launch/20261116-113318-632112/comparison.md', 'reports/center15_comparison.md')
    copy(ROOT / 'outputs/inference_acceptance/20261116-111932/verification.json', 'reports/pointpillars_inference_acceptance.json')
    shutil.copytree(DEMO, output / 'preview/gpu_acceptance')
    copy(ROOT / 'docs/project_status.md', '项目完成情况.md')
    shutil.copytree(ROOT / 'outputs/sequence_audit/current_split', output / 'reports/sequence_audit')
    for source, target in [('outputs/pointcloud_viewer/epoch80', 'preview/pointcloud'),
                           ('outputs/visual_comparison/epoch80_with_dontcare', 'preview/comparison')]:
        shutil.copytree(ROOT / source, output / target)
    # Keep the authored implementation/configuration as a snapshot, without environments,
    # dataset, external compiled binaries, or unrelated historical output directories.
    for directory in ['scripts', 'src', 'tools', 'configs', 'docs', 'tests']:
        shutil.copytree(ROOT / directory, output / 'source' / directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for path in ROOT.glob('requirements*.txt'):
        copy(path, 'source/' + path.name)
    copy(ROOT / 'README.md', 'source/README.md')
    copy(Path(__file__), 'verify_delivery.py')
    copy(ROOT / 'docs/final_delivery.md', '使用说明.md')
    (output / 'Windows先读我.txt').write_text('''Song 已完成内容传输包

1. 在Windows右键ZIP，选择“全部解压”，保留整个目录结构。
2. 双击index.html，选择二维对比、三维点云或GPU验收页面。
3. 查看离线展示无需Ubuntu、Python、显卡或网络。
4. 最新二维对比已显示灰色DontCare忽略区域；绿色为Car真实标注。
5. 项目介绍、演示讲解及新实验记录模板在source/docs中。
6. models中是已完成训练的两套基线权重，非正在训练的新序列隔离模型。
7. 此包不包含完整KITTI原始数据、Conda环境或OpenPCDet第三方源码/编译扩展。
   如要在Windows重新训练或对新数据推理，需要完整项目和WSL2环境。
8. source包含当前工程代码及新实验准备代码，但没有新实验权重或成绩。
9. 归档报告与配置保留Linux来源路径，用于追溯；这些路径不影响离线页面。
10. 安装Python后，可在解压目录运行 python verify_delivery.py --verify . 校验文件。

先查看source/docs/project_introduction.md和source/docs/demo_walkthrough.md。
新序列划分的结果仍待评价，不要把基线成绩标为新实验成绩。
''', encoding='utf-8')
    (output / 'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Song 车辆检测项目交付</title><style>body{max-width:960px;margin:40px auto;font:18px/1.7 sans-serif;padding:16px}a{color:#165caa}table{border-collapse:collapse}td,th{padding:8px 20px;border:1px solid #ddd}</style>
<h1>Song 车辆检测项目</h1><p>PointPillars 三维点云车辆检测与 YOLOv8n 二维图像车辆检测；类别为 Car。</p>
<p><a href="preview/comparison/index.html">查看同帧二维检测对比（8帧）</a></p>
<p><a href="preview/pointcloud/index.html">打开交互式三维点云查看器（8帧）</a></p>
<p><a href="preview/gpu_acceptance/index.html">查看统一入口 GPU 验收（同帧新推理）</a></p>
<table><tr><th>模型</th><th>平均处理耗时</th><th>串行 FPS</th></tr><tr><td>PointPillars</td><td>68.294 ms</td><td>14.64</td></tr><tr><td>YOLOv8n</td><td>19.357 ms</td><td>51.66</td></tr></table>
<p>GTX 1060 6GB，FP32，batch1；包含读取、预处理、网络与后处理。不同输入与任务不能仅凭速度判断模型优劣。</p>
<p>KITTI 固定随机帧划分：训练5984、验证1497。场景独立性未确认，无独立测试集。三维 Moderate AP_R40 为88.5647%；统一二维 Moderate AP_R40：PointPillars 95.6789%，YOLOv8n 96.3647%。</p>
<p>以上页面读取保存的真实预测，无需联网或显卡。新数据推理请阅读包内“使用说明.md”。</p></html>''', encoding='utf-8')
    files = [{'path': p.relative_to(output).as_posix(), 'bytes': p.stat().st_size,
              'sha256': sha(p)} for p in sorted(output.rglob('*')) if p.is_file()]
    (output / 'manifest.json').write_text(json.dumps({
        'status': 'complete', 'classes': ['Car'], 'files': files,
        'scope': 'Frozen final epoch models, evidence, offline previews, authored source snapshot; not a standalone installed inference environment.',
        'source_project': str(ROOT)}, ensure_ascii=False, indent=2), encoding='utf-8')
    verify(output)
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob('*')):
            if path.is_file():
                bundle.write(path, output.name + '/' + path.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError('ZIP CRC 校验失败')
    print(f'[archive] {archive} ({archive.stat().st_size / 1024**2:.1f} MiB)')


if __name__ == '__main__':
    main()

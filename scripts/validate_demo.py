#!/usr/bin/env python3
"""One-frame sequential GPU acceptance of the unified demo, without training."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.detection_defaults import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', help='KITTI 验证集帧号，默认使用第一帧')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    ids = (DATA / 'ImageSets/val.txt').read_text().split()
    sample = args.sample or ids[0]
    if sample not in ids:
        parser.error('样本必须属于现有验证集')
    output = ROOT / 'outputs/demo_acceptance' / str(time.time_ns())
    conda = shutil.which('conda') or str(Path.home() / 'miniconda3/bin/conda')
    commands = [[sys.executable, str(ROOT / 'scripts/demo.py'), model, '--input',
                 str(DATA / 'training' / sub / (sample + suffix)),
                 '--output', str(output / model), '--score-thresh', '0.5']
                for model, sub, suffix in [('pointpillars', 'velodyne', '.bin'), ('yolo', 'image_2', '.png')]]
    if args.dry_run:
        for command in commands:
            subprocess.run(command + ['--dry-run'], cwd=ROOT, check=True)
        print('[dry-run] 两入口检查通过，未运行GPU；不代表端到端验收通过。')
        return
    gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], capture_output=True, text=True)
    if gpu.returncode:
        parser.error('当前会话无法访问 NVIDIA GPU；请在普通桌面终端运行。未启动推理。')
    if gpu.stdout.strip():
        parser.error('GPU 有计算进程，请待现有任务结束再验收。未启动推理。')
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'sample': sample, 'commands': commands,
              'note': 'One-frame integration check, not accuracy evaluation, benchmark or independent generalization test.'}
    def save():
        (output / 'status.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    save()
    try:
        for command in commands:
            subprocess.run(command, cwd=ROOT, check=True)
        prefix = [conda, 'run', '--no-capture-output', '-n', 'song', 'python']
        subprocess.run(prefix + ['tools/verify_inference.py', '--predictions', str(output / 'pointpillars')], cwd=ROOT, check=True)
        subprocess.run(prefix + ['tools/render_demo_acceptance.py', '--input', str(output)], cwd=ROOT, check=True)
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=type(error).__name__ + ': ' + str(error))
        raise
    finally:
        save()
    print('[PASS] 统一入口端到端验收完成:', output / 'index.html')


if __name__ == '__main__':
    main()

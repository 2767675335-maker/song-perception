#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一键导出全部论文材料")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/thesis_bundle",
        help="总输出目录",
    )
    parser.add_argument(
        "--title",
        default="基于 PointPillars 的自动驾驶点云车辆 3D 检测系统设计与实现",
        help="论文标题",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="插图扫描目录",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="训练日志扫描目录",
    )
    parser.add_argument(
        "--paper-csv",
        type=Path,
        default=None,
        help="论文实验表格的输入 CSV，可选",
    )
    return parser.parse_args()


def run_step(command: list[str], step_name: str) -> None:
    print(f"[step] {step_name}")
    print(f"[cmd] {' '.join(command)}")
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    log_summary_csv = output_root / "logs" / "log_summary.csv"
    experiment_report_md = output_root / "logs" / "experiment_report.md"
    paper_tables_dir = output_root / "paper_tables"
    paper_figures_dir = output_root / "paper_figures"
    thesis_outline_dir = output_root / "thesis_outline"

    run_step(
        [
            sys.executable,
            str(TOOLS_DIR / "summarize_training_logs.py"),
            "--log-dir",
            str(args.log_dir),
            "--output",
            str(log_summary_csv),
        ],
        "汇总训练日志",
    )

    run_step(
        [
            sys.executable,
            str(TOOLS_DIR / "export_experiment_report.py"),
            "--summary-csv",
            str(log_summary_csv),
            "--output",
            str(experiment_report_md),
            "--title",
            f"{args.title}：实验结果报告",
        ],
        "导出实验报告",
    )

    paper_table_command = [
        sys.executable,
        str(TOOLS_DIR / "export_paper_tables.py"),
        "--output-dir",
        str(paper_tables_dir),
        "--title",
        "表 4-1  不同实验设置下的检测结果对比",
    ]
    if args.paper_csv is not None:
        paper_table_command.extend(["--input-csv", str(args.paper_csv)])
    run_step(paper_table_command, "导出论文实验表格")

    run_step(
        [
            sys.executable,
            str(TOOLS_DIR / "export_paper_figures.py"),
            "--image-dir",
            str(args.image_dir),
            "--output-dir",
            str(paper_figures_dir),
            "--title",
            f"{args.title}：论文插图清单",
        ],
        "导出论文插图清单",
    )

    run_step(
        [
            sys.executable,
            str(TOOLS_DIR / "export_thesis_outline.py"),
            "--output-dir",
            str(thesis_outline_dir),
            "--title",
            args.title,
        ],
        "导出论文目录模板",
    )

    print(f"[done] {output_root}")


if __name__ == "__main__":
    main()

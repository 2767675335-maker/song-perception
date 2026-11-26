#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
from pathlib import Path


DEFAULT_ROWS = [
    {
        "experiment": "PointPillars Baseline",
        "dataset": "Custom KITTI",
        "epoch": "80",
        "batch_size": "4",
        "lr": "0.003",
        "map": "0.0000",
        "notes": "待填写实际实验结果",
    },
    {
        "experiment": "PointPillars + Augmentation",
        "dataset": "Custom KITTI",
        "epoch": "80",
        "batch_size": "4",
        "lr": "0.003",
        "map": "0.0000",
        "notes": "可用于对比增强策略",
    },
]

FIELDS = ["experiment", "dataset", "epoch", "batch_size", "lr", "map", "notes"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出论文实验结果表格")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="已有实验 CSV；不传则生成模板表格",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/paper_tables",
        help="导出目录",
    )
    parser.add_argument(
        "--title",
        default="表 4-1  不同实验设置下的检测结果对比",
        help="Markdown 表格标题",
    )
    return parser.parse_args()


def load_rows(input_csv: Path | None) -> list[dict[str, str]]:
    if input_csv is None:
        return DEFAULT_ROWS
    if not input_csv.exists():
        raise FileNotFoundError(f"输入 CSV 不存在: {input_csv}")
    with input_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"输入 CSV 为空: {input_csv}")
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})


def build_markdown(title: str, rows: list[dict[str, str]]) -> str:
    lines = [f"# {title}", "", "| 实验名称 | 数据集 | Epoch | Batch Size | 学习率 | mAP/AP | 备注 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        lines.append(
            "| {experiment} | {dataset} | {epoch} | {batch_size} | {lr} | {map} | {notes} |".format(
                experiment=row.get("experiment", ""),
                dataset=row.get("dataset", ""),
                epoch=row.get("epoch", ""),
                batch_size=row.get("batch_size", ""),
                lr=row.get("lr", ""),
                map=row.get("map", ""),
                notes=row.get("notes", ""),
            )
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input_csv)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "paper_experiments.csv"
    md_path = output_dir / "paper_experiments.md"

    write_csv(csv_path, rows)
    md_path.write_text(build_markdown(args.title, rows), encoding="utf-8")

    print(f"[csv] {csv_path}")
    print(f"[markdown] {md_path}")
    print(f"[rows] {len(rows)}")


if __name__ == "__main__":
    main()

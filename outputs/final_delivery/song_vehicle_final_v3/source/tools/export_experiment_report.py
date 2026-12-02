#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出实验结果 Markdown 报告")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/log_summary.csv",
        help="日志汇总 CSV 路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/experiment_report.md",
        help="Markdown 报告输出路径",
    )
    parser.add_argument(
        "--title",
        default="PointPillars 实验报告",
        help="报告标题",
    )
    return parser.parse_args()


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"日志汇总文件不存在: {csv_path}")
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def pick_last_nonempty(rows: list[dict[str, str]], key: str) -> str:
    for row in reversed(rows):
        value = row.get(key, "").strip()
        if value:
            return value
    return "N/A"


def build_markdown(title: str, csv_path: Path, rows: list[dict[str, str]]) -> str:
    files = sorted({row.get("file", "") for row in rows if row.get("file")})
    last_epoch = pick_last_nonempty(rows, "epoch")
    last_loss = pick_last_nonempty(rows, "loss")
    last_lr = pick_last_nonempty(rows, "lr")
    best_map = "N/A"

    map_values = []
    for row in rows:
        value = row.get("map", "").strip()
        if not value:
            continue
        try:
            map_values.append(float(value))
        except ValueError:
            continue
    if map_values:
        best_map = f"{max(map_values):.4f}"

    lines = [
        f"# {title}",
        "",
        "## 汇总信息",
        "",
        f"- 日志来源：`{csv_path}`",
        f"- 记录条数：`{len(rows)}`",
        f"- 涉及日志文件数：`{len(files)}`",
        f"- 最后 epoch：`{last_epoch}`",
        f"- 最后 loss：`{last_loss}`",
        f"- 最后学习率：`{last_lr}`",
        f"- 最佳 mAP/AP：`{best_map}`",
        "",
        "## 日志文件",
        "",
    ]

    if files:
        lines.extend([f"- `{file_path}`" for file_path in files])
    else:
        lines.append("- 无")

    lines.extend([
        "",
        "## 最近 10 条记录",
        "",
        "| file | epoch | loss | lr | map |",
        "| --- | --- | --- | --- | --- |",
    ])

    for row in rows[-10:]:
        lines.append(
            "| {file} | {epoch} | {loss} | {lr} | {map} |".format(
                file=Path(row.get("file", "")).name,
                epoch=row.get("epoch", ""),
                loss=row.get("loss", ""),
                lr=row.get("lr", ""),
                map=row.get("map", ""),
            )
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = load_rows(args.summary_csv)
    content = build_markdown(args.title, args.summary_csv, rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(f"[report] {args.output}")


if __name__ == "__main__":
    main()

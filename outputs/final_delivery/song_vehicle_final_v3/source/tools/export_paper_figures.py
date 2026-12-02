#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出论文图片清单与插图说明模板")
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs",
        help="扫描图片的根目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/paper_figures",
        help="导出目录",
    )
    parser.add_argument(
        "--title",
        default="论文插图清单",
        help="Markdown 文档标题",
    )
    return parser.parse_args()


def collect_images(image_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(image_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            files.append(path)
    return files


def make_caption(index: int, path: Path) -> dict[str, str]:
    stem = path.stem.replace("_", " ").replace("-", " ")
    return {
        "figure_no": f"图 4-{index}",
        "file_name": path.name,
        "relative_path": str(path),
        "suggested_title": f"{stem} 结果示意图",
        "caption": f"{stem} 的可视化结果，用于展示模型输出或实验现象。",
        "usage": "结果分析 / 方法展示 / 对比实验",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = ["figure_no", "file_name", "relative_path", "suggested_title", "caption", "usage"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_markdown(title: str, rows: list[dict[str, str]]) -> str:
    lines = [f"# {title}", ""]
    if not rows:
        lines.append("当前未扫描到图片文件。")
        lines.append("")
        return "\n".join(lines)

    lines.extend([
        "## 图片总览",
        "",
        "| 编号 | 文件名 | 建议标题 | 建议用途 |",
        "| --- | --- | --- | --- |",
    ])
    for row in rows:
        lines.append(
            f"| {row['figure_no']} | {row['file_name']} | {row['suggested_title']} | {row['usage']} |"
        )

    lines.extend(["", "## 插图说明模板", ""])
    for row in rows:
        lines.extend([
            f"### {row['figure_no']} {row['suggested_title']}",
            "",
            f"- 文件路径：`{row['relative_path']}`",
            f"- 图题建议：{row['suggested_title']}",
            f"- 说明模板：{row['caption']}",
            f"- 建议章节：{row['usage']}",
            "",
        ])

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    images = collect_images(args.image_dir)
    rows = [make_caption(index, path) for index, path in enumerate(images, start=1)]

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "paper_figures.csv"
    md_path = output_dir / "paper_figures.md"

    write_csv(csv_path, rows)
    md_path.write_text(build_markdown(args.title, rows), encoding="utf-8")

    print(f"[images] {len(images)}")
    print(f"[csv] {csv_path}")
    print(f"[markdown] {md_path}")


if __name__ == "__main__":
    main()

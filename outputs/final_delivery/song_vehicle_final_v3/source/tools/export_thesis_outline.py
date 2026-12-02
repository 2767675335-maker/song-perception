#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_CHAPTERS = [
    {
        "title": "绪论",
        "sections": ["研究背景与意义", "国内外研究现状", "研究内容与创新点", "论文结构安排"],
        "summary": "本章介绍课题背景、研究意义、相关研究现状以及本文的主要研究内容与整体结构。",
    },
    {
        "title": "相关理论与关键技术",
        "sections": ["激光雷达点云基础", "3D目标检测方法概述", "PointPillars算法原理", "实验开发环境"],
        "summary": "本章说明本文涉及的点云处理、三维目标检测和 PointPillars 相关理论基础。",
    },
    {
        "title": "系统设计与数据集构建",
        "sections": ["系统总体方案", "项目模块设计", "数据采集与清洗", "KITTI格式转换与划分"],
        "summary": "本章介绍系统整体设计思路，以及数据集构建、清洗、转换与组织方式。",
    },
    {
        "title": "模型训练与实验分析",
        "sections": ["训练配置设计", "评估指标说明", "实验结果对比", "结果可视化分析"],
        "summary": "本章围绕模型训练流程、实验设置、性能评估与结果分析展开。",
    },
    {
        "title": "总结与展望",
        "sections": ["全文总结", "存在的问题", "未来工作展望"],
        "summary": "本章总结本文工作成果，分析不足，并对后续改进方向进行展望。",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出论文目录与章节小结模板")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/thesis_outline",
        help="导出目录",
    )
    parser.add_argument(
        "--title",
        default="基于 PointPillars 的自动驾驶点云车辆 3D 检测系统设计与实现",
        help="论文标题",
    )
    return parser.parse_args()


def build_markdown(title: str) -> str:
    lines = [f"# {title}", "", "## 论文目录建议", ""]
    for index, chapter in enumerate(DEFAULT_CHAPTERS, start=1):
        lines.append(f"### 第{index}章 {chapter['title']}")
        lines.append("")
        for section_index, section in enumerate(chapter["sections"], start=1):
            lines.append(f"- {index}.{section_index} {section}")
        lines.append("")
        lines.append("**章节小结模板**")
        lines.append("")
        lines.append(chapter["summary"])
        lines.append("")
        lines.append("可扩写：")
        lines.append("")
        lines.append("- 本章围绕上述内容展开，为后续章节的实现与实验分析奠定基础。")
        lines.append("- 若需结合个人项目，可补充本章在实际系统开发中的对应模块与作用。")
        lines.append("")
    return "\n".join(lines)


def build_text(title: str) -> str:
    lines = [title, "", "论文目录建议", ""]
    for index, chapter in enumerate(DEFAULT_CHAPTERS, start=1):
        lines.append(f"第{index}章 {chapter['title']}")
        for section_index, section in enumerate(chapter["sections"], start=1):
            lines.append(f"  {index}.{section_index} {section}")
        lines.append("  章节小结：")
        lines.append(f"  {chapter['summary']}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    md_path = args.output_dir / "thesis_outline.md"
    txt_path = args.output_dir / "thesis_outline.txt"

    md_path.write_text(build_markdown(args.title), encoding="utf-8")
    txt_path.write_text(build_text(args.title), encoding="utf-8")

    print(f"[markdown] {md_path}")
    print(f"[text] {txt_path}")
    print(f"[chapters] {len(DEFAULT_CHAPTERS)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


EPOCH_PATTERN = re.compile(r"epoch\s*[:=]?\s*(\d+)", re.IGNORECASE)
LOSS_PATTERN = re.compile(r"loss\s*[:=]?\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
LR_PATTERN = re.compile(r"lr\s*[:=]?\s*([0-9eE+\-.]+)", re.IGNORECASE)
MAP_PATTERN = re.compile(r"(?:mAP|AP)\s*[:=]?\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总训练日志中的关键指标")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs",
        help="训练日志根目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/log_summary.csv",
        help="CSV 汇总输出路径",
    )
    return parser.parse_args()


def extract_metric(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text)
    return match.group(1) if match else ""


def parse_line(line: str) -> dict[str, str] | None:
    epoch = extract_metric(EPOCH_PATTERN, line)
    loss = extract_metric(LOSS_PATTERN, line)
    lr = extract_metric(LR_PATTERN, line)
    map_value = extract_metric(MAP_PATTERN, line)
    if not any([epoch, loss, lr, map_value]):
        return None
    return {
        "epoch": epoch,
        "loss": loss,
        "lr": lr,
        "map": map_value,
        "raw": line.strip(),
    }


def iter_log_files(log_dir: Path) -> list[Path]:
    patterns = ["*.txt", "*.log", "*.jsonl"]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(log_dir.rglob(pattern)))
    return files


def main() -> None:
    args = parse_args()
    log_files = iter_log_files(args.log_dir)
    rows: list[dict[str, str]] = []

    for log_file in log_files:
        for line_number, line in enumerate(log_file.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            parsed = parse_line(line)
            if not parsed:
                continue
            parsed["file"] = str(log_file)
            parsed["line"] = str(line_number)
            rows.append(parsed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "line", "epoch", "loss", "lr", "map", "raw"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "log_dir": str(args.log_dir),
        "output": str(args.output),
        "files_scanned": len(log_files),
        "rows_written": len(rows),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate updated 2027-01-10 opening defense figures (fig1-fig3, PNG 300 DPI + vector PDF).

Data sources (all locked & verified on 2026-12-26):
  - configs/ensemble_5arch_16way_lock.yaml (Val 86.61% / Holdout 81.22%, Ped 70.07%)
  - docs/defense_20270110_summary.md (Stage 10 lane 0.7595, CLRerNet night 0.7532)
  - docs/kitti_5arch_meta_fusion_negative_ablation.json (GatedCrossModalRescorer 5-Fold OOF)
  - docs/lane_temporal_fusion_ablation.json (LaneTemporalSmoother zero-VRAM gains)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'writing' / '开题答辩' / 'figures'

# Color palette aligned with the existing defense slide style
NAVY = '#112B4A'
STEEL = '#1D6996'
STEEL_LIGHT = '#DCEBF7'
TEAL = '#0F8C79'
TEAL_LIGHT = '#E1F4F1'
AMBER = '#D97706'
AMBER_LIGHT = '#FEF3C7'
SLATE = '#8C9BAE'
SLATE_LIGHT = '#EBF0F5'
BAND_TOP = '#F3F8FD'
BAND_BOT = '#F4F6F9'
TEXT_DARK = '#10243A'
TEXT_MUTED = '#4B5E73'
BORDER_LIGHT = '#CBD5E1'


def configure_style() -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'axes.edgecolor': '#334155',
        'axes.linewidth': 0.9,
    })


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.6,
    radius: float = 0.018,
    zorder: int = 3,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f'round,pad=0.004,rounding_size={radius}',
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = NAVY,
    lw: float = 2.0,
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    arrow = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f'arc3,rad={rad}',
        arrowstyle='-|>,head_length=7.0,head_width=4.2',
        color=color,
        linewidth=lw,
        mutation_scale=1.0,
        zorder=zorder,
    )
    ax.add_patch(arrow)


def generate_fig1() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 6.4), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis('off')

    # Outer bands
    draw_box(ax, 0.018, 0.515, 0.964, 0.435, facecolor=BAND_TOP, edgecolor='#BFD6EC', lw=1.2, radius=0.020, zorder=1)
    ax.text(0.036, 0.916, '相机视觉与昼夜自适应车道线分支（单目图像 · 逐类 2D 软路由 · 零显存时序车道线）',
            fontsize=11.0, fontweight='bold', color=NAVY, va='center', zorder=5)

    draw_box(ax, 0.018, 0.045, 0.964, 0.420, facecolor=BAND_BOT, edgecolor='#CFD9E3', lw=1.2, radius=0.020, zorder=1)
    ax.text(0.036, 0.432, '激光雷达五架构三维检测、跨模态融合与 FSD v15 实景回放主线（正式冠军 5-Arch 16-Way）',
            fontsize=11.0, fontweight='bold', color=NAVY, va='center', zorder=5)

    # Top band nodes
    # 1. Camera input
    draw_box(ax, 0.036, 0.565, 0.160, 0.295, facecolor='white', edgecolor=STEEL, lw=1.8)
    ax.text(0.116, 0.775, '前视相机图像', fontsize=12.0, fontweight='bold', color=TEXT_DARK, ha='center', va='center')
    ax.text(0.116, 0.675, 'KITTI / 实车 RGB\n同步标定 P2 / R0\nDA2-S 单目深度(可选)',
            fontsize=9.2, color=TEXT_MUTED, ha='center', va='center', linespacing=1.55)

    # 2a. 2D per-class routing
    draw_box(ax, 0.232, 0.728, 0.220, 0.148, facecolor=STEEL_LIGHT, edgecolor=STEEL, lw=1.7)
    ax.text(0.342, 0.838, '逐类 2D 软路由（零重训增补）', fontsize=10.5, fontweight='bold', color=NAVY, ha='center', va='center')
    ax.text(0.342, 0.774, 'Car: YOLO11m@1280 · Cyc: YOLOv8s@1024\nPed: Y11m + COCO Y26m 救援并集',
            fontsize=8.6, color=TEXT_MUTED, ha='center', va='center', linespacing=1.45)

    # 2b. Day/Night adaptive lane
    draw_box(ax, 0.232, 0.552, 0.220, 0.148, facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.7)
    ax.text(0.342, 0.662, '昼夜自适应车道线', fontsize=10.5, fontweight='bold', color='#0A5C50', ha='center', va='center')
    ax.text(0.342, 0.598, '亮度路由 103/103 = 100%\n白天 Stage 10 F1 0.7595 · 夜间 CLRerNet 0.7532',
            fontsize=8.4, color=TEXT_MUTED, ha='center', va='center', linespacing=1.45)

    # 3. Temporal lane output
    draw_box(ax, 0.708, 0.565, 0.246, 0.295, facecolor='white', edgecolor=TEAL, lw=1.8)
    ax.text(0.831, 0.790, '跨帧时序车道线输出', fontsize=11.8, fontweight='bold', color='#0A5C50', ha='center', va='center')
    ax.text(0.831, 0.672, 'LaneTemporalSmoother（零额外显存）\n中心化二次 EMA + 防交叉守卫\n横向抖动 Δx -14.5%（夜间 -22.4%）\n人工眩光注入零线帧 14 → 0',
            fontsize=9.0, color=TEXT_MUTED, ha='center', va='center', linespacing=1.55)

    # Bottom band nodes
    # 1. LiDAR input
    draw_box(ax, 0.036, 0.095, 0.160, 0.295, facecolor='white', edgecolor=NAVY, lw=1.8)
    ax.text(0.116, 0.305, '64 线激光雷达\n+ 语义涂色', fontsize=11.5, fontweight='bold', color=TEXT_DARK, ha='center', va='center', linespacing=1.35)
    ax.text(0.116, 0.185, 'Velodyne 64E 点云\nU1 8 维 PointPainting\n(x, y, z, r + 4 语义)',
            fontsize=9.0, color=TEXT_MUTED, ha='center', va='center', linespacing=1.55)

    # 2. 5-Arch 16-Way WBF
    draw_box(ax, 0.232, 0.095, 0.220, 0.295, facecolor=SLATE_LIGHT, edgecolor='#334E68', lw=1.7)
    ax.text(0.342, 0.332, '5 架构 16 路 3D WBF', fontsize=11.4, fontweight='bold', color=NAVY, ha='center', va='center')
    ax.text(0.342, 0.212, 'Voxel R-CNN (4-TTA)\nPV-RCNN (4-TTA)\nPointPillars 0.12m (2-TTA)\nCenterPoint (ep70 + ep60)\nPart-A²-Free 0.05m (4-TTA)',
            fontsize=8.7, color=TEXT_MUTED, ha='center', va='center', linespacing=1.52)

    # 3. Cross-modal fusion & refiner
    draw_box(ax, 0.488, 0.088, 0.200, 0.312, facecolor=AMBER_LIGHT, edgecolor=AMBER, lw=2.0)
    ax.text(0.588, 0.344, '跨模态三维融合与精修', fontsize=10.8, fontweight='bold', color='#7C3E00', ha='center', va='center')
    ax.text(0.588, 0.205, '1. Car 0.25 / Cyc 0.75 协同\n2. 冻结 880fr 176 维精修器\n    RescueUnion cw=0.5\n3. 先验(长1.0/宽0.5)+中心拟合\n4. Val 锁定阈值 1.125\n    Holdout 81.22% / Ped 70.07%',
            fontsize=8.4, color='#5B3410', ha='center', va='center', linespacing=1.48)

    # 4. FSD v15 UI
    draw_box(ax, 0.724, 0.095, 0.230, 0.295, facecolor=NAVY, edgecolor=NAVY, lw=1.8)
    ax.text(0.839, 0.326, 'FSD v15 三维实景与预警', fontsize=11.2, fontweight='bold', color='white', ha='center', va='center')
    ax.text(0.839, 0.204, 'Three.js 60 FPS 对象池\n+ 18k RGB/LiDAR 点云渲染\nCV-Kalman + CIPV / TTC 预警\n追尾 / 鸟瞰 / 自由三视角\n200 帧长视频压测零显存泄漏',
            fontsize=8.7, color='#D8E6F3', ha='center', va='center', linespacing=1.55)

    # Arrows - top band
    draw_arrow(ax, (0.200, 0.745), (0.228, 0.802), color=STEEL, lw=2.0)
    draw_arrow(ax, (0.200, 0.675), (0.228, 0.626), color=TEAL, lw=2.0)
    draw_arrow(ax, (0.456, 0.626), (0.704, 0.695), color=TEAL, lw=2.0, rad=-0.06)

    # Arrows - bottom band
    draw_arrow(ax, (0.200, 0.242), (0.228, 0.242), color=NAVY, lw=2.1)
    draw_arrow(ax, (0.456, 0.242), (0.484, 0.242), color=NAVY, lw=2.1)
    draw_arrow(ax, (0.692, 0.242), (0.720, 0.242), color=AMBER, lw=2.2)

    # Cross-band arrows
    draw_arrow(ax, (0.456, 0.785), (0.580, 0.405), color=STEEL, lw=2.1, rad=-0.16)
    ax.text(
        0.530, 0.493,
        '2D 视觉证据\n(RescueUnion 投影 IoU × 置信度)',
        fontsize=8.3,
        fontweight='bold',
        color=STEEL,
        ha='center',
        va='center',
        bbox=dict(boxstyle='round,pad=0.26', facecolor='#EAF4FC', edgecolor='#93C5E8', lw=1.0),
        zorder=6,
    )
    draw_arrow(ax, (0.839, 0.561), (0.839, 0.394), color=TEAL, lw=2.1)

    fig.subplots_adjust(left=0.0, right=1.0, top=0.98, bottom=0.02)
    fig.savefig(OUT_DIR / 'fig1_system_architecture.png', dpi=300, bbox_inches='tight', pad_inches=0.12)
    fig.savefig(OUT_DIR / 'fig1_system_architecture.pdf', bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)


def generate_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), dpi=300, gridspec_kw={'width_ratios': [1.06, 1.0]})

    # --- Panel a: Holdout 986fr 3D AP evolution ---
    categories = ['汽车\n(IoU 0.70)', '行人\n(IoU 0.50)', '骑行者\n(IoU 0.50)', '三类 mAP']
    x = np.arange(len(categories))
    w = 0.255

    planb = np.array([83.11, 60.90, 73.57, 72.52])
    arch4 = np.array([89.77, 67.19, 82.84, 79.93])
    arch5 = np.array([89.81, 70.07, 83.77, 81.22])

    b1 = ax1.bar(x - w, planb, width=w, color=SLATE, edgecolor='white', linewidth=0.6, label='早期 Plan B (0.12m 柱体)')
    b2 = ax1.bar(x, arch4, width=w, color='#5B9BC2', edgecolor='white', linewidth=0.6, label='4-Arch 12-Way + Y11m')
    b3 = ax1.bar(x + w, arch5, width=w, color=STEEL, edgecolor='white', linewidth=0.6, label='5-Arch 16-Way + RescueUnion (现役冠军)')

    for bars, fw, col in ((b1, 'normal', TEXT_MUTED), (b2, 'normal', TEXT_DARK), (b3, 'bold', NAVY)):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.55, f'{val:.2f}',
                     ha='center', va='bottom', fontsize=8.0, fontweight=fw, color=col)

    # Highlight gains
    ax1.annotate(
        '+9.17 pp\n(破 70%)',
        xy=(1 + w, 70.07 + 2.3),
        xytext=(1 + w + 0.02, 79.5),
        ha='center',
        va='center',
        fontsize=8.6,
        fontweight='bold',
        color='#B45309',
        arrowprops=dict(arrowstyle='->', color='#B45309', lw=1.4),
        bbox=dict(boxstyle='round,pad=0.22', facecolor='#FFFBEB', edgecolor='#F59E0B', lw=0.9),
    )
    ax1.annotate(
        '+8.70 pp',
        xy=(3 + w, 81.22 + 2.3),
        xytext=(3 + w - 0.02, 88.8),
        ha='center',
        va='center',
        fontsize=8.6,
        fontweight='bold',
        color=NAVY,
        arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.4),
        bbox=dict(boxstyle='round,pad=0.22', facecolor='#EFF6FF', edgecolor='#60A5FA', lw=0.9),
    )

    ax1.set_title('a  986 帧留出集三类 3D AP 演进对照（参数全冻结）', fontsize=12.0, fontweight='bold', color=TEXT_DARK, pad=14, loc='left')
    ax1.set_ylabel('Moderate 3D AP_R40 (%)', fontsize=10.5, fontweight='bold', color=TEXT_DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9.8, color=TEXT_DARK)
    ax1.set_ylim(50, 102.5)
    ax1.grid(axis='y', linestyle='--', alpha=0.45, color='#CBD5E1')
    ax1.set_axisbelow(True)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#E2E8F0', fontsize=8.4)

    # --- Panel b: Day/Night lane blind F1 horizontal bar chart ---
    lane_labels = [
        'CLRerNet (白天 TRIM8_14, FP=45)',
        'Mask2Former Sem+Pan v3 (FP=19)',
        'Stage 8 四模型集成 B4 (FP=12)',
        'Stage 9 五模型 · 工程默认 (FP=12)',
        'CLRerNet DLA-34 · 夜间 60 帧主场\n(亮度路由 103/103 = 100%)',
        'Stage 10 六模型异构共识\n(论文冠军 · 白天, FP=12)',
    ]
    lane_scores = [0.3111, 0.6494, 0.7407, 0.7500, 0.7532, 0.7595]
    lane_colors = [SLATE, '#7AA9C9', '#4B90BD', STEEL, TEAL, '#C26A00']

    y = np.arange(len(lane_labels))
    bars_h = ax2.barh(y, lane_scores, height=0.58, color=lane_colors, edgecolor='white', linewidth=0.6)
    for idx, (bar, val) in enumerate(zip(bars_h, lane_scores)):
        fw = 'bold' if idx >= 4 else 'normal'
        col = '#9A4E00' if idx == 5 else ('#0A5C50' if idx == 4 else TEXT_DARK)
        suffix = '  (+44.84 pp)' if idx == 5 else ''
        ax2.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f'{val:.4f}{suffix}',
                 va='center', ha='left', fontsize=8.6, fontweight=fw, color=col)

    ax2.set_title('b  昼夜车道线盲测 F1 演进（KITTI 22 帧 / CULane 夜间 60 帧）', fontsize=12.0, fontweight='bold', color=TEXT_DARK, pad=14, loc='left')
    ax2.set_xlabel('车道线盲测 F1 分数', fontsize=10.5, fontweight='bold', color=TEXT_DARK)
    ax2.set_yticks(y)
    ax2.set_yticklabels(lane_labels, fontsize=8.9, color=TEXT_DARK)
    ax2.set_xlim(0.0, 0.99)
    ax2.grid(axis='x', linestyle='--', alpha=0.45, color='#CBD5E1')
    ax2.set_axisbelow(True)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout(w_pad=3.2)
    fig.savefig(OUT_DIR / 'fig2_model_comparison.png', dpi=300, bbox_inches='tight', pad_inches=0.14)
    fig.savefig(OUT_DIR / 'fig2_model_comparison.pdf', bbox_inches='tight', pad_inches=0.14)
    plt.close(fig)


def generate_fig3() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.9), dpi=300, gridspec_kw={'width_ratios': [1.14, 1.0]})

    # --- Panel a: KITTI Val 1,218fr cross-modal fusion & negative ablation ---
    methods = [
        '纯 3D 5-Arch 16-Way\nWBF (α = 0)',
        'GatedRescorer OOF\n(三类全启用, α = 0.25)',
        '4-Arch 12-Way\n+ RescueUnion (旧冠军)',
        'GatedRescorer OOF\n(仅 Pedestrian, α = 0.25)',
        '5-Arch 16-Way\n+ RescueUnion (现役冠军)',
    ]
    ped_ap = np.array([64.44, 79.13, 78.83, 79.13, 79.30])
    map_ap = np.array([79.92, 85.48, 86.30, 86.56, 86.61])

    y = np.arange(len(methods))
    h = 0.34
    bars_map = ax1.barh(y + h / 2, map_ap, height=h, color=STEEL, edgecolor='white', linewidth=0.6, label='三类 3D mAP (%)')
    bars_ped = ax1.barh(y - h / 2, ped_ap, height=h, color=TEAL, edgecolor='white', linewidth=0.6, label='行人 3D AP (%)')

    # Emphasize active champion row
    bars_map[-1].set_facecolor(NAVY)
    bars_ped[-1].set_facecolor('#0B6E5F')

    for i, (bm, bp) in enumerate(zip(bars_map, bars_ped)):
        fw = 'bold' if i == len(methods) - 1 else 'normal'
        ax1.text(bm.get_width() + 0.35, bm.get_y() + bm.get_height() / 2, f'{map_ap[i]:.2f}%',
                 va='center', ha='left', fontsize=8.4, fontweight=fw, color=NAVY if i == 4 else TEXT_DARK)
        ax1.text(bp.get_width() + 0.35, bp.get_y() + bp.get_height() / 2, f'{ped_ap[i]:.2f}%',
                 va='center', ha='left', fontsize=8.4, fontweight=fw, color='#0A5C50' if i == 4 else TEXT_DARK)

    ax1.set_title('a  KITTI Val (1,218 帧) 跨模态融合与负向消融对照', fontsize=12.0, fontweight='bold', color=TEXT_DARK, pad=14, loc='left')
    ax1.set_xlabel('Moderate 3D AP_R40 (%)  [Val 行人约束 FP ≤ 244]', fontsize=10.0, fontweight='bold', color=TEXT_DARK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(methods, fontsize=8.8, color=TEXT_DARK)
    ax1.set_xlim(58.0, 93.0)
    ax1.grid(axis='x', linestyle='--', alpha=0.45, color='#CBD5E1')
    ax1.set_axisbelow(True)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#E2E8F0', fontsize=8.8)

    ax1.text(
        0.5, -0.20,
        '注：GatedCrossModalRescorer 5-Fold OOF 较纯 3D 行人 +14.69 pp，但未超越现役 86.61% 冠军（验证低自由度单调协同最优）。',
        transform=ax1.transAxes,
        ha='center',
        va='top',
        fontsize=8.3,
        color='#526477',
    )

    # --- Panel b: Holdout 986fr Pedestrian working point ---
    metrics = ['检出 TP\n(越高越好)', '误检 FP\n(越低越好)', '漏检 FN\n(越低越好)']
    x = np.arange(len(metrics))
    w = 0.255

    wp_planb = [579, 194, 396]
    wp_arch4 = [629, 236, 346]
    wp_arch5 = [664, 237, 311]

    b1 = ax2.bar(x - w, wp_planb, width=w, color=SLATE, edgecolor='white', linewidth=0.6, label='早期 Plan B (th=1.025 · F1 0.6625)')
    b2 = ax2.bar(x, wp_arch4, width=w, color='#5CB8A9', edgecolor='white', linewidth=0.6, label='4-Arch 12-Way + Y11m (th=0.950 · F1 0.6837)')
    b3 = ax2.bar(x + w, wp_arch5, width=w, color=TEAL, edgecolor='white', linewidth=0.6, label='5-Arch 16-Way + RescueUnion (th=1.125 · F1 0.7079)')

    for bars, fw, col in ((b1, 'normal', TEXT_MUTED), (b2, 'normal', TEXT_DARK), (b3, 'bold', '#0A5C50')):
        for bar in bars:
            val = int(bar.get_height())
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 10, f'{val}',
                     ha='center', va='bottom', fontsize=8.8, fontweight=fw, color=col)

    ax2.text(0, 725, '+85 检出 TP', ha='center', va='center', fontsize=9.0, fontweight='bold', color='#0A5C50',
             bbox=dict(boxstyle='round,pad=0.28', facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.0))
    ax2.text(2, 468, '−85 漏检 FN', ha='center', va='center', fontsize=9.0, fontweight='bold', color='#0A5C50',
             bbox=dict(boxstyle='round,pad=0.28', facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.0))
    ax2.text(1, 305, 'F1 +4.54 pp\n(vs Plan B)', ha='center', va='center', fontsize=8.4, fontweight='bold', color=STEEL,
             bbox=dict(boxstyle='round,pad=0.26', facecolor=STEEL_LIGHT, edgecolor=STEEL, lw=0.9))

    ax2.set_title('b  986 帧留出集行人锁定工作点演进（975 可评行人）', fontsize=12.0, fontweight='bold', color=TEXT_DARK, pad=14, loc='left')
    ax2.set_ylabel('目标数量（个）', fontsize=10.5, fontweight='bold', color=TEXT_DARK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=9.8, color=TEXT_DARK)
    ax2.set_ylim(0, 815)
    ax2.grid(axis='y', linestyle='--', alpha=0.45, color='#CBD5E1')
    ax2.set_axisbelow(True)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#E2E8F0', fontsize=8.2)

    plt.tight_layout(w_pad=3.2)
    fig.subplots_adjust(bottom=0.19)
    fig.savefig(OUT_DIR / 'fig3_pedestrian_ablation_audit.png', dpi=300, bbox_inches='tight', pad_inches=0.14)
    fig.savefig(OUT_DIR / 'fig3_pedestrian_ablation_audit.pdf', bbox_inches='tight', pad_inches=0.14)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    generate_fig1()
    generate_fig2()
    generate_fig3()
    for name in (
        'fig1_system_architecture.png',
        'fig1_system_architecture.pdf',
        'fig2_model_comparison.png',
        'fig2_model_comparison.pdf',
        'fig3_pedestrian_ablation_audit.png',
        'fig3_pedestrian_ablation_audit.pdf',
    ):
        p = OUT_DIR / name
        print(f'SAVED {p} ({p.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()

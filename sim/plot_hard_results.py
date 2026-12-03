#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""高分辨率学术对比图绘制器（优先 matplotlib；缺失时自动用 OpenCV 抗锯齿渲染 1800x1000 清晰论文图）。"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

METHODS = ["B1_SingleView", "B2_FixedHover", "B3_FixedMultiView", "B4_Ours"]
SHORT_NAMES = {
    "B1_SingleView": "B1: Single-View",
    "B2_FixedHover": "B2: Fixed-Hover",
    "B3_FixedMultiView": "B3: Fixed-MV",
    "B4_Ours": "B4: Ours (Active)",
}
# OpenCV BGR 科研配色 (Tableau 风格)
COLORS_BGR = {
    "B1_SingleView": (165, 155, 140),
    "B2_FixedHover": (167, 121, 78),
    "B3_FixedMultiView": (43, 142, 242),
    "B4_Ours": (89, 87, 225),
}
HARD_SCENARIOS = ["H1_Elongated", "H2_HeavyOccl", "H3_Overhang", "H4_TightClutter"]
SC_LABELS = ["H1: Elongated", "H2: Heavy Occl.", "H3: Overhang", "H4: Tight Clutter", "Overall (All 48)"]


def put_centered_text(img, text, cx, y, scale=0.65, color=(30, 30, 30), thickness=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(img, text, (int(cx - tw / 2), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_fig1_success_rate(records: list[dict], out_path: Path) -> None:
    W, H = 1800, 980
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # 标题
    put_centered_text(
        img,
        "Grasp Success Rate Across Hard Elongated & Occlusion Scenarios (Piper + Gemini 2, N=192)",
        W // 2, 62, scale=0.95, color=(20, 20, 20), thickness=2,
    )

    x0, y0, x1, y1 = 150, 120, 1710, 790
    # 背景网格与 Y 轴刻度 (0..100%)
    for pct in range(0, 101, 20):
        yy = int(y1 - (y1 - y0) * (pct / 110.0))
        cv2.line(img, (x0, yy), (x1, yy), (225, 225, 225), 1, cv2.LINE_AA)
        cv2.putText(img, f"{pct}%", (x0 - 78, yy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.line(img, (x0, y1), (x1, y1), (50, 50, 50), 2)
    cv2.line(img, (x0, y0), (x0, y1), (50, 50, 50), 2)

    grouped = defaultdict(list)
    by_m = defaultdict(list)
    for r in records:
        grouped[(r["scenario"], r["method"])].append(r)
        by_m[r["method"]].append(r)

    n_cats = len(SC_LABELS)
    cat_w = (x1 - x0) / n_cats
    bar_w = int(cat_w * 0.17)
    gap = int(bar_w * 0.18)

    for ci in range(n_cats):
        cx = x0 + (ci + 0.5) * cat_w
        # 分隔线突出 Overall
        if ci == n_cats - 1:
            sep_x = int(x0 + ci * cat_w)
            cv2.line(img, (sep_x, y0), (sep_x, y1), (180, 180, 180), 2, cv2.LINE_AA)
        put_centered_text(img, SC_LABELS[ci], cx, y1 + 42, scale=0.68, color=(25, 25, 25), thickness=2)

        for mi, m in enumerate(METHODS):
            rs = by_m[m] if ci == n_cats - 1 else grouped[(HARD_SCENARIOS[ci], m)]
            sr = 100.0 * sum(1 for r in rs if r["success"]) / max(len(rs), 1)
            bx_center = cx + (mi - 1.5) * (bar_w + gap)
            bx0 = int(bx_center - bar_w / 2)
            bx1 = int(bx_center + bar_w / 2)
            by = int(y1 - (y1 - y0) * (sr / 110.0))
            cv2.rectangle(img, (bx0, by), (bx1, y1), COLORS_BGR[m], -1)
            cv2.rectangle(img, (bx0, by), (bx1, y1), (40, 40, 40), 1, cv2.LINE_AA)
            label_col = (20, 20, 180) if m == "B4_Ours" else (45, 45, 45)
            put_centered_text(
                img, f"{sr:.1f}%", bx_center, by - 12,
                scale=0.52, color=label_col, thickness=2 if m == "B4_Ours" else 1,
            )

    # 底部图例
    ly = 905
    start_lx = 270
    step_lx = 340
    for mi, m in enumerate(METHODS):
        lx = start_lx + mi * step_lx
        cv2.rectangle(img, (lx, ly - 20), (lx + 34, ly + 6), COLORS_BGR[m], -1)
        cv2.rectangle(img, (lx, ly - 20), (lx + 34, ly + 6), (40, 40, 40), 1)
        cv2.putText(img, SHORT_NAMES[m], (lx + 46, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2, cv2.LINE_AA)

    cv2.imwrite(str(out_path), img)


def draw_fig2_errors(records: list[dict], out_path: Path) -> None:
    W, H = 1800, 860
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    put_centered_text(
        img,
        "Positioning & Orientation Precision Comparison (Mean +/- IQR Boxplots, N=192)",
        W // 2, 58, scale=0.92, color=(20, 20, 20), thickness=2,
    )

    by_m = defaultdict(list)
    for r in records:
        by_m[r["method"]].append(r)

    panels = [
        ("XY Positioning Error (mm)", "pos_err_mm", 45.0, (120, 125, 840, 730)),
        ("Yaw Alignment Error (deg)", "yaw_err_deg", 95.0, (980, 125, 1700, 730)),
    ]

    for title, field, ymax, (x0, y0, x1, y1) in panels:
        put_centered_text(img, title, (x0 + x1) // 2, y0 - 15, scale=0.76, color=(30, 30, 30), thickness=2)
        n_ticks = 5
        for i in range(n_ticks + 1):
            val = ymax * i / n_ticks
            yy = int(y1 - (y1 - y0) * (val / ymax))
            cv2.line(img, (x0, yy), (x1, yy), (228, 228, 228), 1, cv2.LINE_AA)
            cv2.putText(img, f"{val:.0f}", (x0 - 52, yy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (60, 60, 60), 2, cv2.LINE_AA)
        cv2.line(img, (x0, y1), (x1, y1), (50, 50, 50), 2)
        cv2.line(img, (x0, y0), (x0, y1), (50, 50, 50), 2)

        step = (x1 - x0) / len(METHODS)
        box_w = int(step * 0.42)
        for mi, m in enumerate(METHODS):
            vals = np.array([r[field] for r in by_m[m] if r[field] >= 0], dtype=float)
            cx = int(x0 + (mi + 0.5) * step)
            put_centered_text(img, SHORT_NAMES[m].split(":")[0], cx, y1 + 36, scale=0.66, color=(30, 30, 30), thickness=2)
            put_centered_text(img, SHORT_NAMES[m].split(":")[1].strip(), cx, y1 + 65, scale=0.52, color=(80, 80, 80), thickness=1)
            if len(vals) == 0:
                continue
            q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
            mean_v = float(np.mean(vals))

            def to_y(v: float) -> int:
                return int(y1 - (y1 - y0) * min(max(v / ymax, 0.0), 1.0))

            # 须线 (P10 - P90)
            cv2.line(img, (cx, to_y(q10)), (cx, to_y(q90)), (70, 70, 70), 2, cv2.LINE_AA)
            cv2.line(img, (cx - 16, to_y(q10)), (cx + 16, to_y(q10)), (70, 70, 70), 2, cv2.LINE_AA)
            cv2.line(img, (cx - 16, to_y(q90)), (cx + 16, to_y(q90)), (70, 70, 70), 2, cv2.LINE_AA)
            # 箱体 (P25 - P75)
            cv2.rectangle(img, (cx - box_w // 2, to_y(q75)), (cx + box_w // 2, to_y(q25)), COLORS_BGR[m], -1)
            cv2.rectangle(img, (cx - box_w // 2, to_y(q75)), (cx + box_w // 2, to_y(q25)), (35, 35, 35), 2, cv2.LINE_AA)
            # 中位线
            cv2.line(img, (cx - box_w // 2, to_y(q50)), (cx + box_w // 2, to_y(q50)), (255, 255, 255), 3, cv2.LINE_AA)
            # 均值标注
            put_centered_text(img, f"mean={mean_v:.1f}", cx, to_y(q90) - 14, scale=0.52, color=(30, 30, 30), thickness=2)

    cv2.imwrite(str(out_path), img)


def draw_fig3_failure_modes(records: list[dict], out_path: Path) -> None:
    W, H = 1650, 860
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    put_centered_text(
        img,
        "Outcome & Failure Mode Breakdown Across All Hard Scenarios (48 Episodes / Method)",
        W // 2, 58, scale=0.88, color=(20, 20, 20), thickness=2,
    )

    modes = [
        ("ok", "Success (ok)", (79, 161, 89)),
        ("yaw_miss", "Yaw Misalignment", (89, 87, 225)),
        ("xy_miss", "XY Position Miss", (43, 142, 242)),
        ("ik_unreachable", "IK / Obst. Blocked", (72, 201, 237)),
        ("slip_drop", "Slip / Drop", (95, 117, 156)),
        ("occlusion_abort", "Occlusion Abort", (161, 122, 176)),
    ]

    x0, y0, x1, y1 = 150, 120, 1230, 740
    ymax = 50.0
    for val in range(0, 51, 10):
        yy = int(y1 - (y1 - y0) * (val / ymax))
        cv2.line(img, (x0, yy), (x1, yy), (228, 228, 228), 1, cv2.LINE_AA)
        cv2.putText(img, f"{val}", (x0 - 52, yy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.line(img, (x0, y1), (x1, y1), (50, 50, 50), 2)
    cv2.line(img, (x0, y0), (x0, y1), (50, 50, 50), 2)

    by_m = defaultdict(list)
    for r in records:
        by_m[r["method"]].append(r)

    step = (x1 - x0) / len(METHODS)
    bar_w = int(step * 0.48)
    for mi, m in enumerate(METHODS):
        cx = int(x0 + (mi + 0.5) * step)
        put_centered_text(img, SHORT_NAMES[m], cx, y1 + 42, scale=0.62, color=(25, 25, 25), thickness=2)
        acc = 0
        for key, _, bgr in modes:
            cnt = sum(1 for r in by_m[m] if r["failure_mode"] == key)
            if cnt == 0:
                continue
            y_bot = int(y1 - (y1 - y0) * (acc / ymax))
            y_top = int(y1 - (y1 - y0) * ((acc + cnt) / ymax))
            cv2.rectangle(img, (cx - bar_w // 2, y_top), (cx + bar_w // 2, y_bot), bgr, -1)
            cv2.rectangle(img, (cx - bar_w // 2, y_top), (cx + bar_w // 2, y_bot), (255, 255, 255), 2)
            if cnt >= 3:
                put_centered_text(img, str(cnt), cx, (y_top + y_bot) // 2 + 7, scale=0.62, color=(255, 255, 255), thickness=2)
            acc += cnt

    # 右侧图例
    lx = 1280
    ly0 = 180
    cv2.putText(img, "Outcome / Failure Mode", (lx, ly0 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2, cv2.LINE_AA)
    for idx, (_, label, bgr) in enumerate(modes):
        ly = ly0 + idx * 58
        cv2.rectangle(img, (lx, ly - 22), (lx + 36, ly + 8), bgr, -1)
        cv2.rectangle(img, (lx, ly - 22), (lx + 36, ly + 8), (50, 50, 50), 1)
        cv2.putText(img, label, (lx + 48, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 35, 35), 2, cv2.LINE_AA)

    cv2.imwrite(str(out_path), img)


def main() -> None:
    jsonl = Path(sys.argv[1])
    fig_dir = Path(sys.argv[2])
    fig_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    f1 = fig_dir / "fig1_success_rate_comparison.png"
    f2 = fig_dir / "fig2_error_boxplots.png"
    f3 = fig_dir / "fig3_failure_mode_breakdown.png"
    draw_fig1_success_rate(records, f1)
    draw_fig2_errors(records, f2)
    draw_fig3_failure_modes(records, f3)
    print("已生成 3 张高清对比图:")
    for f in (f1, f2, f3):
        print(" ", f)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成论文级 300 DPI 高清对比图表（支持英文 IEEE RA-L 投稿版与简体中文汇报版）。"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def configure_fonts(lang: str) -> None:
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 300
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]


METHOD_COLORS = {
    "B1_SingleView": "#94A3B8",
    "V1_NBV": "#64748B",
    "TsaiLenz_AXB": "#F59E0B",
    "V2_LinearNoExcite": "#FB7185",
    "V2_NoRSE": "#A78BFA",
    "V2_AlwaysRSE": "#10B981",
    "V2_NoGates_BA": "#F97316",
    "V2_Ours": "#0EA5E9",
}

METHOD_LABELS_EN = {
    "B1_SingleView": "Single-View",
    "V1_NBV": "V1 NBV (Fixed Extr.)",
    "TsaiLenz_AXB": "SVD + Tsai-Lenz AX=XB",
    "V2_LinearNoExcite": "V2 Linear (No Excite)",
    "V2_NoRSE": "V2 w/o Hover RSE",
    "V2_AlwaysRSE": "V2 Always-RSE (No BA)",
    "V2_NoGates_BA": "V2 Unconstrained BA",
    "V2_Ours": "V2 Ours (Full 3-Tier)",
}

METHOD_LABELS_ZH = {
    "B1_SingleView": "单视角基线",
    "V1_NBV": "V1 主动视角(固定外参)",
    "TsaiLenz_AXB": "经典两阶段 Tsai-Lenz",
    "V2_LinearNoExcite": "V2 无微旋消融",
    "V2_NoRSE": "V2 无悬停RSE消融",
    "V2_AlwaysRSE": "V2 直奔悬停RSE(无BA)",
    "V2_NoGates_BA": "V2 无门控BA消融",
    "V2_Ours": "V2 本文完整方法",
}

SCENARIO_TITLES_EN = {
    "S1_SmallErr": "S1: Accurate Calib\n(1.5mm / 0.4°)",
    "S2_LargeErr": "S2: Large Drift\n(18mm / 6.0°)",
    "S3_OcclLargeErr": "S3: Occlusion + Drift\n(15mm / 5.0°)",
    "S4_GlareLargeErr": "S4: 100% Depth Failure\n(15mm / 5.0°)",
}

SCENARIO_TITLES_ZH = {
    "S1_SmallErr": "S1 准外参快抓\n(1.5mm / 0.4°)",
    "S2_LargeErr": "S2 大外参盲测自愈\n(18mm / 6.0°)",
    "S3_OcclLargeErr": "S3 近场遮挡+大误差\n(15mm / 5.0°)",
    "S4_GlareLargeErr": "S4 深度全盲+大误差\n(15mm / 5.0°)",
}


def plot_all(jsonl_path: Path, out_dir: Path, lang: str = "en") -> None:
    configure_fonts(lang)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(r["scenario"], r["method"])].append(r)

    labels = METHOD_LABELS_ZH if lang == "zh" else METHOD_LABELS_EN
    sc_titles = SCENARIO_TITLES_ZH if lang == "zh" else SCENARIO_TITLES_EN
    suffix = "_zh" if lang == "zh" else "_en"

    # ---------------- Fig 1: 四工况成功率对比 + 95% Wilson CI ----------------
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2), sharey=True)
    scenarios = ["S1_SmallErr", "S2_LargeErr", "S3_OcclLargeErr", "S4_GlareLargeErr"]
    for ax, sc in zip(axes, scenarios):
        methods = [m for m in METHOD_COLORS.keys() if (sc, m) in grouped]
        xs = np.arange(len(methods))
        srs, err_lo, err_hi, colors = [], [], [], []
        for m in methods:
            rows = grouped[(sc, m)]
            n = len(rows)
            k = sum(1 for r in rows if r["success"])
            sr = 100.0 * k / max(n, 1)
            lo, hi = wilson_ci(k, n)
            srs.append(sr)
            err_lo.append(max(0.0, sr - lo))
            err_hi.append(max(0.0, hi - sr))
            colors.append(METHOD_COLORS[m])

        bars = ax.bar(xs, srs, width=0.62, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
        ax.errorbar(xs, srs, yerr=[err_lo, err_hi], fmt="none", ecolor="#0F172A", elinewidth=1.2, capsize=3.5, zorder=4)
        for b, sr, eh in zip(bars, srs, err_hi):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                min(sr + eh + 2.5, 108.0),
                f"{sr:.0f}%",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A",
            )
        ax.set_title(sc_titles[sc], fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(xs)
        ax.set_xticklabels([labels[m] for m in methods], rotation=24, ha="right", fontsize=8.0)
        ax.set_ylim(0, 118)
        ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    n_grp = max((len(v) for v in grouped.values()), default=0)
    axes[0].set_ylabel("抓取成功率 (%)" if lang == "zh" else "Grasp Success Rate (%)", fontsize=10.5, fontweight="bold")
    fig.suptitle(
        f"大样本配对消融：各工况抓取成功率对比 (N={n_grp}, 95% Wilson CI)"
        if lang == "zh"
        else f"Grasp Success Rate Across Extrinsic Drift, Occlusion, and Depth Failure (N={n_grp}, 95% Wilson CI)",
        fontsize=12.0, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"fig1_success_rates{suffix}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ---------------- Fig 2: S2 大误差外参收敛与定位误差箱线图 ----------------
    sc = "S2_LargeErr"
    s2_methods = [
        m for m in [
            "B1_SingleView", "V1_NBV", "TsaiLenz_AXB",
            "V2_LinearNoExcite", "V2_NoRSE", "V2_AlwaysRSE", "V2_NoGates_BA", "V2_Ours"
        ] if (sc, m) in grouped
    ]
    if s2_methods:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
        xy_data = [[r["pos_err_mm"] for r in grouped[(sc, m)] if r["pos_err_mm"] >= 0] for m in s2_methods]
        rot_data = [[r.get("calib_rot_after_deg", 6.0) for r in grouped[(sc, m)]] for m in s2_methods]

        bp1 = ax1.boxplot(xy_data, patch_artist=True, showfliers=False, widths=0.55)
        for patch, m in zip(bp1["boxes"], s2_methods):
            patch.set_facecolor(METHOD_COLORS[m])
            patch.set_alpha(0.82)
        ax1.set_xticklabels([labels[m] for m in s2_methods], rotation=20, ha="right", fontsize=8.5)
        ax1.set_ylabel("末端定位 XY 误差 (mm)" if lang == "zh" else "Grasp XY Error (mm)", fontsize=10, fontweight="bold")
        ax1.set_title("S2 最终抓点定位误差" if lang == "zh" else "S2: Final Grasp Localization Error", fontsize=10.5, fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.45)

        bp2 = ax2.boxplot(rot_data, patch_artist=True, showfliers=False, widths=0.55)
        for patch, m in zip(bp2["boxes"], s2_methods):
            patch.set_facecolor(METHOD_COLORS[m])
            patch.set_alpha(0.82)
        ax2.axhline(6.0, color="#DC2626", linestyle="--", linewidth=1.2, label="初始外参误差 (6.0°)" if lang == "zh" else "Initial Error (6.0°)")
        ax2.set_xticklabels([labels[m] for m in s2_methods], rotation=20, ha="right", fontsize=8.5)
        ax2.set_ylabel("标定后旋转误差 (°)" if lang == "zh" else "Post-Calib Rotation Error (deg)", fontsize=10, fontweight="bold")
        ax2.set_title("S2 在线手眼外参旋转收敛" if lang == "zh" else "S2: Online Hand-Eye Rotation Convergence", fontsize=10.5, fontweight="bold")
        ax2.legend(fontsize=8.5)
        ax2.grid(axis="y", linestyle="--", alpha=0.45)

        fig.tight_layout()
        fig.savefig(out_dir / f"fig2_s2_accuracy_calib{suffix}.png", bbox_inches="tight", dpi=300)
        plt.close(fig)

    # ---------------- Fig 3: S1 效率 vs S2 鲁棒性综合对比 ----------------
    if ("S1_SmallErr", "V2_Ours") in grouped and ("S1_SmallErr", "V1_NBV") in grouped:
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        for m in ["V1_NBV", "TsaiLenz_AXB", "V2_Ours"]:
            if ("S1_SmallErr", m) not in grouped or ("S2_LargeErr", m) not in grouped:
                continue
            r1 = grouped[("S1_SmallErr", m)]
            r2 = grouped[("S2_LargeErr", m)]
            l1_s1 = float(np.mean([r.get("total_joint_l1_deg", 0.0) for r in r1]))
            sr_s2 = 100.0 * sum(1 for r in r2 if r["success"]) / max(len(r2), 1)
            views_s1 = float(np.mean([r["n_views"] for r in r1]))
            ax.scatter([l1_s1], [sr_s2], s=260, color=METHOD_COLORS[m], edgecolors="#0F172A", linewidth=1.2, zorder=5)
            ax.annotate(
                f"{labels[m]}\n(S1: {views_s1:.1f} views, {l1_s1:.0f}° | S2: {sr_s2:.1f}%)",
                (l1_s1, sr_s2),
                textcoords="offset points",
                xytext=(10, -14 if m != "V2_Ours" else 10),
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_xlabel("S1 准外参平均关节行程 L1 (°) — 越低越快" if lang == "zh" else "S1 Mean Joint Travel L1 (deg) — Lower is Faster", fontsize=10, fontweight="bold")
        ax.set_ylabel("S2 大误差抓取成功率 (%) — 越高越稳" if lang == "zh" else "S2 Large-Error Success Rate (%) — Higher is Better", fontsize=10, fontweight="bold")
        ax.set_title("快抓效率与抗漂移鲁棒性 Pareto 权衡" if lang == "zh" else "Efficiency vs. Robustness Pareto Trade-off", fontsize=11, fontweight="bold")
        ax.set_ylim(-5, 112)
        ax.grid(True, linestyle="--", alpha=0.45)
        fig.tight_layout()
        fig.savefig(out_dir / f"fig3_pareto_tradeoff{suffix}.png", bbox_inches="tight", dpi=300)
        plt.close(fig)

    print(f"[PLOT] 已生成 300 DPI 论文图表 ({lang}) -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    plot_all(Path(args.jsonl), Path(args.out_dir), lang="en")
    plot_all(Path(args.jsonl), Path(args.out_dir), lang="zh")


if __name__ == "__main__":
    main()

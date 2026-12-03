#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2.5 严苛细长物体 + 强遮挡消融评测与论文级高清图表生成脚本。

四档严苛工况（目标：112x30x42mm 细长物体，长边远超 70mm 夹爪张口）：
  H1_Elongated    : 无遮挡随机位置与 360° 朝向（直击不修偏航的 B1/B2）
  H2_HeavyOccl    : 重度前向高墙遮挡默认高位视线（检验遮挡触发主动找回与反侧 NBV）
  H3_SideWallOccl : 紧邻高墙 + 侧偏遮挡（目标靠近遮挡体，考验多视角融合与避障 4-DoF）
  H4_TightClutter : 双侧窄缝杂乱环境（同时打击单视角、无偏航复测、与固定偏角 B3）
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.fsm import run_policy
from core.types import RGBDFrame
from sim.hard_backend import HardBarBackend, build_hard_scene_xml
from sim.sim_backend import SimGemini2Sensor

METHODS = ["B1_SingleView", "B2_FixedHover", "B3_FixedMultiView", "B4_Ours"]
HARD_SCENARIOS = ["H1_Elongated", "H2_HeavyOccl", "H3_Overhang", "H4_TightClutter"]


def sample_hard_scenario(scenario: str, seed: int) -> dict:
    rng = np.random.default_rng(seed * 1301 + HARD_SCENARIOS.index(scenario) * 131)
    dx = float(rng.uniform(0.25, 0.34))
    dy = float(rng.uniform(-0.09, 0.09))
    # 确保测试充分覆盖需要旋转夹爪的斜向/横向朝向（避免退化成全竖放）
    yaw_deg = float(rng.uniform(-180.0, 180.0))
    bar_xyz = np.array([dx, dy, 0.021])

    rad = np.array([dx, dy]) / max(math.hypot(dx, dy), 1e-6)
    tan = np.array([-rad[1], rad[0]])
    rad_deg = math.degrees(math.atan2(rad[1], rad[0]))

    obstacles: dict[str, tuple[np.ndarray, float]] = {}
    noise_scale = 1.2
    calib_bias = np.zeros(3, dtype=np.float64)

    if scenario == "H2_HeavyOccl":
        # 高位扫描默认从基座斜看目标；在目标前侧 74~88mm 放一块高 136mm、宽 130mm 的高墙，
        # 强烈阻挡默认高位扫描视线（部分或完全挡住，迫使触发主动恢复/反侧 NBV），且保留足够下压净空
        d_front = float(rng.uniform(0.074, 0.088))
        d_side = float(rng.uniform(-0.012, 0.012))
        ox = dx - d_front * rad[0] + d_side * tan[0]
        oy = dy - d_front * rad[1] + d_side * tan[1]
        obstacles["obs_0"] = (np.array([ox, oy, 0.068]), rad_deg + float(rng.uniform(-8.0, 8.0)))

    elif scenario == "H3_Overhang":
        # 侧上方悬挑遮挡（货架/箱沿半遮顶）：挡住高位视线与偏移抓点，
        # 但保留精准对准目标中心时的无碰撞抓握净空（离中心 82mm 侧前方，高 z=118mm）
        side = float(rng.choice([-1.0, 1.0]))
        ox = dx - 0.102 * rad[0] + side * 0.032 * tan[0]
        oy = dy - 0.102 * rad[1] + side * 0.032 * tan[1]
        obstacles["obs_1"] = (np.array([ox, oy, 0.056]), rad_deg)
        hx = dx - 0.082 * rad[0] + side * 0.042 * tan[0]
        hy = dy - 0.082 * rad[1] + side * 0.042 * tan[1]
        obstacles["obs_3"] = (np.array([hx, hy, 0.118]), rad_deg)

    elif scenario == "H4_TightClutter":
        # 前向偏侧高墙 + 另一侧立柱：双侧半包围杂乱，同时打击固定偏角和固定高位
        side = float(rng.choice([-1.0, 1.0]))
        ox1 = dx - 0.090 * rad[0] + side * 0.022 * tan[0]
        oy1 = dy - 0.090 * rad[1] + side * 0.022 * tan[1]
        obstacles["obs_0"] = (np.array([ox1, oy1, 0.068]), rad_deg + side * 12.0)

        ox2 = dx + 0.010 * rad[0] - side * 0.108 * tan[0]
        oy2 = dy + 0.010 * rad[1] - side * 0.108 * tan[1]
        obstacles["obs_2"] = (np.array([ox2, oy2, 0.052]), 0.0)

        noise_scale = 1.6

    return {
        "bar_xyz": bar_xyz,
        "yaw_deg": yaw_deg,
        "obstacles": obstacles,
        "noise_scale": noise_scale,
        "calib_bias": calib_bias,
    }


def save_debug_frame(out_dir: Path, prefix: str, tag: str, frame: RGBDFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    d = frame.depth_m
    valid = np.isfinite(d) & (d > 0)
    norm = np.zeros(d.shape, dtype=np.uint8)
    if np.any(valid):
        norm[valid] = (np.clip((d[valid] - 0.08) / 0.50, 0.0, 1.0) * 255).astype(np.uint8)
    dvis = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
    dvis[~valid] = (30, 30, 30)
    vis = np.hstack([frame.bgr, dvis])
    cv2.putText(vis, f"{prefix} | {tag}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
    cv2.imwrite(str(out_dir / f"{prefix}_{tag}.png"), vis)


def generate_plots(records: list[dict], out_dir: Path) -> list[str]:
    """使用 matplotlib 生成 3 张论文级高清统计图（300 DPI）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"! matplotlib 不可用，跳过绘图: {exc}")
        return []

    saved_files: list[str] = []
    short_names = {
        "B1_SingleView": "B1: Single-View",
        "B2_FixedHover": "B2: Fixed-Hover",
        "B3_FixedMultiView": "B3: Fixed-MV",
        "B4_Ours": "B4: Ours (Active)",
    }
    colors = {
        "B1_SingleView": "#8C9BA5",
        "B2_FixedHover": "#4E79A7",
        "B3_FixedMultiView": "#F28E2B",
        "B4_Ours": "#E15759",
    }

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_method: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        grouped[(r["scenario"], r["method"])].append(r)
        by_method[r["method"]].append(r)

    # ---- 图 1：各工况抓取成功率分组柱状图 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    cats = HARD_SCENARIOS + ["Overall"]
    x = np.arange(len(cats))
    width = 0.19
    for idx, m in enumerate(METHODS):
        vals = []
        for sc in HARD_SCENARIOS:
            rs = grouped[(sc, m)]
            vals.append(100.0 * sum(1 for r in rs if r["success"]) / max(len(rs), 1))
        rs_all = by_method[m]
        vals.append(100.0 * sum(1 for r in rs_all if r["success"]) / max(len(rs_all), 1))
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=short_names[m], color=colors[m], edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if m == "B4_Ours" else "normal")

    ax.set_ylabel("Grasp Success Rate (%)", fontsize=11)
    ax.set_title("Ablation Study on Elongated Object & Heavy Occlusion Scenarios (Piper + Gemini 2)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["H1: Elongated\n(Random Yaw)", "H2: Heavy\nFront Occl.", "H3: Overhang\nHalf-Occl.", "H4: Tight\nClutter", "Overall\n(All 48 eps)"], fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9)
    plt.tight_layout()
    p1 = out_dir / "fig1_success_rate_comparison.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(p1))

    # ---- 图 2：XY 定位误差与偏航角误差箱线图 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=300)
    pos_data = [[r["pos_err_mm"] for r in by_method[m] if r["pos_err_mm"] >= 0] for m in METHODS]
    yaw_data = [[r["yaw_err_deg"] for r in by_method[m] if r["yaw_err_deg"] >= 0] for m in METHODS]
    labels = [short_names[m] for m in METHODS]

    bp1 = ax1.boxplot(pos_data, tick_labels=labels, patch_artist=True, showfliers=True)
    for patch, m in zip(bp1["boxes"], METHODS):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.75)
    ax1.set_title("Final Grasp XY Positioning Error", fontsize=11, fontweight="bold")
    ax1.set_ylabel("XY Error (mm)", fontsize=10)
    ax1.tick_params(axis="x", rotation=15, labelsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    bp2 = ax2.boxplot(yaw_data, tick_labels=labels, patch_artist=True, showfliers=True)
    for patch, m in zip(bp2["boxes"], METHODS):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.75)
    ax2.set_title("Final Grasp Yaw Alignment Error", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Yaw Error (deg)", fontsize=10)
    ax2.tick_params(axis="x", rotation=15, labelsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    p2 = out_dir / "fig2_error_boxplots.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(p2))

    # ---- 图 3：失败归因堆叠分布图 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=300)
    mode_order = ["ok", "yaw_miss", "xy_miss", "occlusion_abort", "detect_fail", "ik_unreachable", "slip_drop"]
    mode_colors = {
        "ok": "#59A14F",
        "yaw_miss": "#E15759",
        "xy_miss": "#F28E2B",
        "occlusion_abort": "#B07AA1",
        "detect_fail": "#76B7B2",
        "ik_unreachable": "#EDC948",
        "slip_drop": "#9C755F",
    }
    xm = np.arange(len(METHODS))
    bottom = np.zeros(len(METHODS))
    for mode in mode_order:
        counts = np.array([sum(1 for r in by_method[m] if r["failure_mode"] == mode) for m in METHODS], dtype=float)
        if np.sum(counts) == 0:
            continue
        ax.bar(xm, counts, 0.52, bottom=bottom, label=mode, color=mode_colors.get(mode, "#999999"), edgecolor="white", linewidth=0.6)
        bottom += counts

    ax.set_xticks(xm)
    ax.set_xticklabels([short_names[m] for m in METHODS], fontsize=9.5)
    ax.set_ylabel("Episode Count", fontsize=10.5)
    ax.set_title("Outcome & Failure Mode Breakdown Across All Hard Scenarios", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Outcome / Failure Mode", bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5)
    plt.tight_layout()
    p3 = out_dir / "fig3_failure_mode_breakdown.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(p3))
    return saved_files


def summarize_markdown(records: list[dict], out_md: Path) -> str:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        grouped[(r["scenario"], r["method"])].append(r)

    lines = [
        "# Step 2.5 严苛细长物体与强遮挡工况消融实验汇总",
        "",
        f"总评测轮数：**{len(records)}** 轮（目标 `112×30×42 mm` 细长物体，配对随机种子，OSMesa 对齐实机 Gemini 2 + `<100 mm` 盲区）。",
        "",
        "## 1. 各工况抓取成功率对比 (%)",
        "",
        "| 工况 | B1_SingleView | B2_FixedHover (原方案) | B3_FixedMultiView | **B4_Ours (主动视角+门控+4-DoF)** |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    overall_by_m: dict[str, list[dict]] = defaultdict(list)
    for sc in HARD_SCENARIOS:
        row = [sc]
        for m in METHODS:
            rs = grouped[(sc, m)]
            overall_by_m[m].extend(rs)
            sr = 100.0 * sum(1 for x in rs if x["success"]) / max(len(rs), 1)
            row.append(f"**{sr:.1f}%**" if m == "B4_Ours" else f"{sr:.1f}%")
        lines.append("| " + " | ".join(row) + " |")

    tot_row = ["**全工况总计**"]
    for m in METHODS:
        rs = overall_by_m[m]
        sr = 100.0 * sum(1 for x in rs if x["success"]) / max(len(rs), 1)
        tot_row.append(f"**{sr:.1f}%**")
    lines.append("| " + " | ".join(tot_row) + " |")

    lines += [
        "",
        "## 2. 精度、主动恢复与效率统计（全工况均值）",
        "",
        "| 方法 | 总成功率 | 平均 XY 误差 (mm) | 平均偏航误差 (°) | 平均观测次数 | 主动恢复触发次数 | 平均耗时 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in METHODS:
        rs = overall_by_m[m]
        sr = 100.0 * sum(1 for x in rs if x["success"]) / max(len(rs), 1)
        pos_errs = [x["pos_err_mm"] for x in rs if x["pos_err_mm"] >= 0]
        yaw_errs = [x["yaw_err_deg"] for x in rs if x["yaw_err_deg"] >= 0]
        pe = f"{np.mean(pos_errs):.1f}" if pos_errs else "-"
        ye = f"{np.mean(yaw_errs):.1f}" if yaw_errs else "-"
        nv = float(np.mean([x["n_views"] for x in rs]))
        nr = int(sum(x["n_recoveries"] for x in rs))
        ct = float(np.mean([x["cycle_time_s"] for x in rs]))
        lines.append(f"| {m} | {sr:.1f}% | {pe} | {ye} | {nv:.2f} | {nr} | {ct:.2f} |")

    lines += [
        "",
        "## 3. 失败归因分布",
        "",
        "| 方法 | 归因分布 (`failure_mode: 次数`) |",
        "| :--- | :--- |",
    ]
    for m in METHODS:
        cnt = Counter(x["failure_mode"] for x in overall_by_m[m])
        desc = ", ".join(f"`{k}`: {v}" for k, v in cnt.most_common())
        lines.append(f"| {m} | {desc} |")

    md = "\n".join(lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "step2_hard_eval"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_robots = Path.home() / "piper_mujoco" / "sim_uou" / "robots" / "piper"
    scene_xml = build_hard_scene_xml(src_robots, ROOT / "sim" / "bar_active_scene.xml")
    print(f"已生成严苛工况场景: {scene_xml}")

    backend = HardBarBackend(scene_xml)
    sensor = SimGemini2Sensor(backend.model, backend.data)

    n_ep = 1 if args.smoke else int(args.episodes)
    records: list[dict] = []
    jsonl_path = out_dir / ("hard_smoke.jsonl" if args.smoke else "hard_benchmark.jsonl")

    try:
        with jsonl_path.open("w", encoding="utf-8") as jf:
            for sc in HARD_SCENARIOS:
                for ep in range(n_ep):
                    seed = 200 + ep
                    cfg = sample_hard_scenario(sc, seed)
                    for m in METHODS:
                        backend.reset_scene(cfg["bar_xyz"], cfg["yaw_deg"], cfg["obstacles"])
                        sensor.reset_rng(
                            seed * 41 + METHODS.index(m),
                            noise_scale=cfg["noise_scale"],
                            calib_pos_bias_m=cfg["calib_bias"],
                        )
                        gt_pos, gt_yaw = backend.target_gt_pose()

                        hook = None
                        if (args.smoke or ep == 0) and m in ("B2_FixedHover", "B4_Ours"):
                            hook = lambda tag, fr, _sc=sc, _m=m: save_debug_frame(
                                out_dir / "key_frames", f"{_sc}_{_m}", tag, fr
                            )

                        res = run_policy(
                            method=m,
                            scenario=sc,
                            seed=seed,
                            backend=backend,
                            sensor=sensor,
                            gt_pos=gt_pos,
                            gt_yaw_deg=gt_yaw,
                            frame_hook=hook,
                        )
                        rec = dataclasses.asdict(res)
                        records.append(rec)
                        jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        jf.flush()
                        print(
                            f"[{sc:15s} ep={ep+1:02d}/{n_ep:02d} {m:17s}] "
                            f"ok={int(res.success)} mode={res.failure_mode:15s} "
                            f"xy_err={res.pos_err_mm:5.1f}mm yaw_err={res.yaw_err_deg:4.1f}° "
                            f"views={res.n_views} rec={res.n_recoveries} t={res.cycle_time_s:4.1f}s",
                            flush=True,
                        )
    finally:
        sensor.close()

    md_path = out_dir / ("hard_smoke_summary.md" if args.smoke else "hard_benchmark_summary.md")
    md = summarize_markdown(records, md_path)
    print("\n" + md)
    if not args.smoke:
        figs = generate_plots(records, out_dir / "figures")
        print("已生成高清对比图:", figs)


if __name__ == "__main__":
    main()

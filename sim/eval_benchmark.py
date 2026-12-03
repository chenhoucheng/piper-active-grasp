#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2 批量消融评测脚本：T1~T4 四档工况 × B1~B4 四组基线，输出 JSONL 日志与 Markdown 汇总表。

用法（在 Ubuntu ~/piper_env 中运行）：
  # 1) 单轮冒烟 + 保存视角渲染图核查
  ~/piper_env/bin/python eval_benchmark.py --smoke
  # 2) 完整配对消融实验（每工况 15 轮，共 4×4×15 = 240 轮）
  ~/piper_env/bin/python eval_benchmark.py --episodes 15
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
from sim.sim_backend import SimGemini2Sensor, SimRobotBackend, build_active_scene_xml

METHODS = ["B1_SingleView", "B2_FixedHover", "B3_FixedMultiView", "B4_Ours"]
SCENARIOS = ["T1_Random", "T2_SingleOccl", "T3_NoiseCalib", "T4_Clutter"]


def sample_scenario_config(scenario: str, seed: int) -> dict:
    """为同一 (scenario, seed) 生成严格配对的确定性测试工况，确保 B1~B4 面对完全相同的挑战。"""
    rng = np.random.default_rng(seed * 1009 + SCENARIOS.index(scenario) * 97)
    dx = float(rng.uniform(0.24, 0.34))
    dy = float(rng.uniform(-0.10, 0.10))
    yaw_deg = float(rng.uniform(-180.0, 180.0))
    duck_xyz = np.array([dx, dy, 0.002])

    obstacles: list[tuple[np.ndarray, float]] = []
    noise_scale = 1.0
    calib_bias = np.zeros(3, dtype=np.float64)

    # 基座指向鸭子的单位径向向量与切向向量
    rad = np.array([dx, dy]) / max(math.hypot(dx, dy), 1e-6)
    tan = np.array([-rad[1], rad[0]])

    if scenario == "T2_SingleOccl":
        # 在鸭子朝向高位默认视线的正前方/微偏侧 72~88mm 放一块细高遮挡板（高 104mm），
        # 强烈遮挡默认高位视野（40%~80%），但不物理挤死抓点，考验主动换视角与遮挡恢复
        side = float(rng.choice([-1.0, 1.0]))
        d_front = float(rng.uniform(0.072, 0.088))
        d_side = side * float(rng.uniform(0.005, 0.022))
        ox = dx - d_front * rad[0] + d_side * tan[0]
        oy = dy - d_front * rad[1] + d_side * tan[1]
        obstacles.append((np.array([ox, oy, 0.052]), float(rng.uniform(-15.0, 15.0))))

    elif scenario == "T3_NoiseCalib":
        # 增大 Gemini 2 深度噪声，并注入 10~16mm 随机平面外参/下垂残差
        noise_scale = 2.2
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        mag = float(rng.uniform(0.010, 0.016))
        calib_bias = np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0])

    elif scenario == "T4_Clutter":
        # 前侧高遮挡板 + 侧方干扰柱（对默认视角与错误单侧固定视角均构成真实遮挡）
        side = float(rng.choice([-1.0, 1.0]))
        ox1 = dx - 0.078 * rad[0] + side * 0.014 * tan[0]
        oy1 = dy - 0.078 * rad[1] + side * 0.014 * tan[1]
        obstacles.append((np.array([ox1, oy1, 0.052]), float(rng.uniform(-15.0, 15.0))))
        ox2 = dx - 0.015 * rad[0] - side * 0.090 * tan[0]
        oy2 = dy - 0.015 * rad[1] - side * 0.090 * tan[1]
        obstacles.append((np.array([ox2, oy2, 0.045]), float(rng.uniform(-30.0, 30.0))))

    return {
        "duck_xyz": duck_xyz,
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
    cv2.putText(vis, f"{prefix} | {tag}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(str(out_dir / f"{prefix}_{tag}.png"), vis)


def summarize_markdown(records: list[dict], out_md: Path) -> str:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        grouped[(r["scenario"], r["method"])].append(r)

    lines = [
        "# Step 2 MuJoCo 四组基线消融实验汇总",
        "",
        f"总评测轮数：**{len(records)}** 轮（配对随机种子，OSMesa 对齐实机 Gemini 2 + `<100mm` 盲区模拟）。",
        "",
        "## 1. 各工况抓取成功率对比 (%)",
        "",
        "| 工况 | B1_SingleView | B2_FixedHover (原方案) | B3_FixedMultiView | **B4_Ours (主动视角+门控)** |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    overall_by_m: dict[str, list[dict]] = defaultdict(list)
    for sc in SCENARIOS:
        row = [sc]
        for m in METHODS:
            rs = grouped[(sc, m)]
            overall_by_m[m].extend(rs)
            if not rs:
                row.append("-")
            else:
                sr = 100.0 * sum(1 for x in rs if x["success"]) / len(rs)
                cell = f"**{sr:.1f}%**" if m == "B4_Ours" else f"{sr:.1f}%"
                row.append(cell)
        lines.append("| " + " | ".join(row) + " |")

    # 总计行
    tot_row = ["**全工况总计**"]
    for m in METHODS:
        rs = overall_by_m[m]
        sr = 100.0 * sum(1 for x in rs if x["success"]) / max(len(rs), 1)
        tot_row.append(f"**{sr:.1f}%**")
    lines.append("| " + " | ".join(tot_row) + " |")

    lines += [
        "",
        "## 2. 综合精度、效率与恢复统计（全工况均值）",
        "",
        "| 方法 | 总成功率 | 平均 XY 定位误差 (mm) | 平均偏航误差 (°) | 平均观测次数 | 遮挡恢复次数 | 平均耗时 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in METHODS:
        rs = overall_by_m[m]
        if not rs:
            continue
        sr = 100.0 * sum(1 for x in rs if x["success"]) / len(rs)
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
        "## 3. 失败归因分布（按方法统计）",
        "",
        "| 方法 | 归因分布 (`failure_mode: 次数`) |",
        "| :--- | :--- |",
    ]
    for m in METHODS:
        rs = overall_by_m[m]
        cnt = Counter(x["failure_mode"] for x in rs)
        desc = ", ".join(f"`{k}`: {v}" for k, v in cnt.most_common())
        lines.append(f"| {m} | {desc} |")

    md = "\n".join(lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="单轮冒烟测试（每个工况各跑 1 轮并保存关键帧图像）")
    ap.add_argument("--episodes", type=int, default=12, help="每工况每个基线的评测轮数")
    ap.add_argument("--scenarios", nargs="*", default=SCENARIOS)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "step2_eval"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 定位原模型目录并派生对齐场景 XML
    src_robots = Path.home() / "piper_mujoco" / "sim_uou" / "robots" / "piper"
    scene_xml = build_active_scene_xml(src_robots, ROOT / "sim" / "duck_active_scene.xml")
    print(f"已生成对齐实机场景: {scene_xml}")

    backend = SimRobotBackend(scene_xml)
    sensor = SimGemini2Sensor(backend.model, backend.data)

    n_ep = 1 if args.smoke else int(args.episodes)
    records: list[dict] = []
    jsonl_path = out_dir / ("smoke_results.jsonl" if args.smoke else "benchmark_results.jsonl")

    try:
        with jsonl_path.open("w", encoding="utf-8") as jf:
            for sc in args.scenarios:
                for ep in range(n_ep):
                    seed = 100 + ep
                    cfg = sample_scenario_config(sc, seed)
                    for m in args.methods:
                        backend.reset_scene(cfg["duck_xyz"], cfg["yaw_deg"], cfg["obstacles"])
                        sensor.reset_rng(
                            seed * 31 + METHODS.index(m),
                            noise_scale=cfg["noise_scale"],
                            calib_pos_bias_m=cfg["calib_bias"],
                        )
                        gt_pos, gt_yaw = backend.duck_gt_pose()

                        hook = None
                        if args.smoke and m in ("B2_FixedHover", "B4_Ours"):
                            hook = lambda tag, fr, _sc=sc, _m=m: save_debug_frame(
                                out_dir / "smoke_frames", f"{_sc}_{_m}", tag, fr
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
                            f"[{sc:13s} ep={ep+1:02d}/{n_ep:02d} {m:17s}] "
                            f"ok={int(res.success)} mode={res.failure_mode:15s} "
                            f"xy_err={res.pos_err_mm:5.1f}mm yaw_err={res.yaw_err_deg:4.1f}° "
                            f"views={res.n_views} rec={res.n_recoveries} t={res.cycle_time_s:4.1f}s",
                            flush=True,
                        )
    finally:
        sensor.close()

    md_path = out_dir / ("smoke_summary.md" if args.smoke else "benchmark_summary.md")
    md = summarize_markdown(records, md_path)
    print("\n" + md)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""论文级 N=30 大样本配对消融评测（严格 Common Random Numbers 配对）。

四大核心工况（覆盖 RA-L / ICRA 审稿人全部关注点）：
  - S1 (SmallErr_Efficiency)   : 准外参 (1.5mm / 0.4°)，对比 V1_NBV / TsaiLenz_AXB / V2_Ours
  - S2 (LargeErr_SelfCalib)    : 大外参 (18mm / 6.0°)，对比 B1_SingleView / V1_NBV / TsaiLenz_AXB / V2_LinearNoExcite / V2_Ours
  - S3 (Occluded_LargeErr)     : 近场遮挡障碍物 + 大外参 (15mm / 5.0°)，对比 V1_NBV / TsaiLenz_AXB / V2_Ours
  - S4 (GlareNoDepth_LargeErr) : 100% 深度全盲强反光 + 大外参 (15mm / 5.0°)，对比 TsaiLenz_AXB / V2_NoRSE / V2_Ours
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.approach_planner import run_approach_calib_policy
from core.fsm import run_policy
from core.online_calib import OnlineHandEyeCalibrator, so3_exp
from core.rse_servo import HoverRSECalibration
from core.tsai_lenz_baseline import run_tsai_lenz_baseline
from sim.eval_online_calib import (
    TrackedSimBackend,
    build_textured_table_scene,
    sample_extrinsic_error,
    sample_target_pose,
)
from sim.sim_backend import (
    REAL_GEMINI2_K,
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SIM_MUJOCO_K,
    SimGemini2Sensor,
)

SCENARIO_SPECS: dict[str, dict[str, Any]] = {
    "S1_SmallErr": {
        "trans_mm": 1.5,
        "rot_deg": 0.4,
        "occluded": False,
        "force_rgb_only": False,
        "methods": ["V1_NBV", "TsaiLenz_AXB", "V2_AlwaysRSE", "V2_NoGates_BA", "V2_Ours"],
    },
    "S2_LargeErr": {
        "trans_mm": 18.0,
        "rot_deg": 6.0,
        "occluded": False,
        "force_rgb_only": False,
        "methods": [
            "B1_SingleView",
            "V1_NBV",
            "TsaiLenz_AXB",
            "V2_LinearNoExcite",
            "V2_NoRSE",
            "V2_AlwaysRSE",
            "V2_NoGates_BA",
            "V2_Ours",
        ],
    },
    "S3_OcclLargeErr": {
        "trans_mm": 15.0,
        "rot_deg": 5.0,
        "occluded": True,
        "force_rgb_only": False,
        "methods": ["V1_NBV", "TsaiLenz_AXB", "V2_NoRSE", "V2_AlwaysRSE", "V2_NoGates_BA", "V2_Ours"],
    },
    "S4_GlareLargeErr": {
        "trans_mm": 15.0,
        "rot_deg": 5.0,
        "occluded": False,
        "force_rgb_only": True,
        "methods": ["V1_NBV", "TsaiLenz_AXB", "V2_NoRSE", "V2_AlwaysRSE", "V2_NoGates_BA", "V2_Ours"],
    },
}


def build_obstacles_for_target(duck_xyz: np.ndarray, rng: np.random.Generator) -> list[tuple[np.ndarray, float]]:
    """在目标靠近机械臂一侧放置近场遮挡块（遮挡初始高位视线但不锁死侧向抓点）。"""
    side = 1.0 if rng.random() > 0.5 else -1.0
    dx = -0.068
    dy = side * float(rng.uniform(0.015, 0.042))
    ox = float(np.clip(duck_xyz[0] + dx, 0.16, 0.32))
    oy = float(np.clip(duck_xyz[1] + dy, -0.14, 0.14))
    oyaw = float(rng.uniform(-25.0, 25.0))
    return [(np.array([ox, oy, 0.052], dtype=np.float64), oyaw)]


def run_worker(
    scenario_name: str,
    seed_start: int,
    seed_end: int,
    out_dir: Path,
    robots_dir: Path,
    only_methods: set[str] | None = None,
) -> None:
    spec = SCENARIO_SPECS[scenario_name]
    xml_path = build_textured_table_scene(robots_dir, out_dir / f"scene_{scenario_name}_{seed_start}.xml")
    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)

    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    rse_calib_sim = HoverRSECalibration.from_handeye(gt_R, gt_t, SIM_MUJOCO_K, hover_z_m=0.080)
    rse_calib_sim.uv_ref = rse_calib_sim.uv_ref + np.array([0.8, -0.9], dtype=np.float64)
    rse_calib_sim.calibrated_measured = True

    part_path = out_dir / f"part_{scenario_name}_{seed_start}_{seed_end}.jsonl"
    sc_hash = sum(ord(c) for c in scenario_name) * 101

    with part_path.open("w", encoding="utf-8") as fout:
        for seed in range(seed_start, seed_end):
            rng = np.random.default_rng(202600 + sc_hash + seed * 97)
            duck_xyz, yaw_deg = sample_target_pose(rng)
            R_est, t_est = sample_extrinsic_error(rng, trans_mm=spec["trans_mm"], rot_deg=spec["rot_deg"])
            obstacles = build_obstacles_for_target(duck_xyz, rng) if spec["occluded"] else []

            for method in spec["methods"]:
                if only_methods and method not in only_methods:
                    continue
                backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=obstacles)
                backend.R_cam2flange = R_est.copy()
                backend.t_cam2flange = t_est.copy()
                backend.reset_travel_metrics()
                sensor.reset_rng(seed=seed * 31 + 7, noise_scale=1.0, calib_pos_bias_m=None)
                gt_pos, gt_yaw = backend.duck_gt_pose()

                if method in ("B1_SingleView", "V1_NBV"):
                    fsm_m = "B1_SingleView" if method == "B1_SingleView" else "B4_Ours"
                    res = run_policy(
                        method=fsm_m, scenario=scenario_name, seed=seed,
                        backend=backend, sensor=sensor, gt_pos=gt_pos, gt_yaw_deg=gt_yaw,
                    )
                    extra = dict(res.extra)
                    extra["mode_used"] = "v1_nbv" if method == "V1_NBV" else "v1_single"
                    extra["total_joint_l1_deg"] = round(backend.move_l1_deg, 1)
                    extra["calib_rot_before_deg"] = round(spec["rot_deg"], 2)
                    extra["calib_rot_after_deg"] = round(spec["rot_deg"], 2)
                    extra["calib_tr_before_mm"] = round(spec["trans_mm"], 2)
                    extra["calib_tr_after_mm"] = round(spec["trans_mm"], 2)
                elif method == "TsaiLenz_AXB":
                    res = run_tsai_lenz_baseline(
                        scenario=scenario_name, seed=seed, backend=backend, sensor=sensor,
                        R_init=R_est, t_init=t_est, gt_pos=gt_pos, gt_yaw_deg=gt_yaw,
                        gt_R_c2f=gt_R, gt_t_c2f=gt_t, force_rgb_only=bool(spec["force_rgb_only"]),
                    )
                    extra = dict(res.extra)
                else:
                    cal = OnlineHandEyeCalibrator(
                        R_cam2flange_init=R_est,
                        t_cam2flange_init=t_est,
                        table_z_m=backend.table_z_m,
                        enable_gates=(method != "V2_NoGates_BA"),
                    )
                    if method == "V2_LinearNoExcite":
                        pol_m = "V2_LinearNoExcite"
                    elif method == "V2_AlwaysRSE":
                        pol_m = "V2_AlwaysRSE"
                    else:
                        pol_m = "V2_ApproachCalib"
                    use_rse = None if method in ("V2_LinearNoExcite", "V2_NoRSE") else rse_calib_sim
                    res = run_approach_calib_policy(
                        method=pol_m, scenario=scenario_name, seed=seed,
                        backend=backend, sensor=sensor, calibrator=cal,
                        gt_pos=gt_pos, gt_yaw_deg=gt_yaw, gt_R_c2f=gt_R, gt_t_c2f=gt_t,
                        force_rgb_only=bool(spec["force_rgb_only"]),
                        rse_calib=use_rse,
                    )
                    extra = dict(res.extra)

                rec = {
                    "scenario": scenario_name,
                    "method": method,
                    "seed": seed,
                    "success": bool(res.success),
                    "failure_mode": res.failure_mode,
                    "n_views": int(res.n_views),
                    "pos_err_mm": float(res.pos_err_mm),
                    "yaw_err_deg": float(res.yaw_err_deg),
                    "cycle_time_s": float(res.cycle_time_s),
                    **extra,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            if (seed - seed_start + 1) % 5 == 0 or seed == seed_end - 1:
                print(f"[{scenario_name}] 完成进度 {seed - seed_start + 1}/{seed_end - seed_start} (seed={seed})", flush=True)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def write_summary(records: list[dict[str, Any]], out_dir: Path) -> None:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(r["scenario"], r["method"])].append(r)

    n_per_grp = max((len(v) for v in grouped.values()), default=0)
    md_lines = [
        f"# 论文级大样本配对消融评测汇总（N={n_per_grp} / 组）",
        "",
        "| 工况 | 方法 | 成功率 (95% Wilson CI) | 平均视角数 | 定位 XY 误差 (mm) | 外参旋转误差 前→后 (°) | 外参平移误差 前→后 (mm) | 关节行程 L1 (°) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    latex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Quantitative Comparison Across Extrinsic Drift, Occlusion, and Depth-Failure Scenarios ($N={n_per_grp}$ Paired Trials).}}",
        r"\label{tab:main_ablation}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Scenario & Method & Success (\%) & Views & XY Err (mm) & Rot Err ($^\circ$) & Joint L1 ($^\circ$) \\",
        r"\midrule",
    ]

    for sc_name, spec in SCENARIO_SPECS.items():
        for m_name in spec["methods"]:
            rows = grouped.get((sc_name, m_name), [])
            if not rows:
                continue
            n = len(rows)
            k = sum(1 for r in rows if r["success"])
            sr = 100.0 * k / n
            lo, hi = wilson_ci(k, n)
            views = float(np.mean([r["n_views"] for r in rows]))
            xys = [r["pos_err_mm"] for r in rows if r["pos_err_mm"] >= 0]
            xy_mean = float(np.mean(xys)) if xys else -1.0
            rb = float(np.mean([r.get("calib_rot_before_deg", -1) for r in rows]))
            ra = float(np.mean([r.get("calib_rot_after_deg", -1) for r in rows]))
            tb = float(np.mean([r.get("calib_tr_before_mm", -1) for r in rows]))
            ta = float(np.mean([r.get("calib_tr_after_mm", -1) for r in rows]))
            l1 = float(np.mean([r.get("total_joint_l1_deg", 0.0) for r in rows]))

            md_lines.append(
                f"| `{sc_name}` | `{m_name}` | **{k}/{n} ({sr:.1f}%)** [{lo:.1f}, {hi:.1f}] | "
                f"{views:.2f} | {xy_mean:.1f} | {rb:.2f} → {ra:.2f} | {tb:.1f} → {ta:.1f} | {l1:.0f} |"
            )
            latex_lines.append(
                f"{sc_name.replace('_', ' ')} & {m_name.replace('_', ' ')} & "
                f"{sr:.1f} & {views:.2f} & {xy_mean:.1f} & {ra:.2f} & {l1:.0f} \\\\"
            )
        latex_lines.append(r"\midrule")

    if latex_lines[-1] == r"\midrule":
        latex_lines[-1] = r"\bottomrule"
    latex_lines.extend([r"\end{tabular}%", r"}", r"\end{table}"])

    (out_dir / "paper_eval_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "paper_table.tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


def main() -> None:
    ap = argparse.ArgumentParser(description="论文级 N=30 大样本配对消融评测")
    ap.add_argument("--n-seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--robots-dir", default=str(Path.home() / "piper_mujoco" / "sim_uou" / "robots" / "piper"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "paper_eval_n30"))
    ap.add_argument("--worker-scenario", default="")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=0)
    ap.add_argument("--only-methods", default="", help="逗号分隔，仅运行指定方法（用于增量补跑）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    robots_dir = Path(args.robots_dir)
    only_methods = {m.strip() for m in args.only_methods.split(",") if m.strip()} or None

    if args.worker_scenario:
        run_worker(args.worker_scenario, args.seed_start, args.seed_end, out_dir, robots_dir, only_methods=only_methods)
        return

    t0 = time.perf_counter()
    jobs: list[tuple[str, int, int]] = []
    half = max(1, args.n_seeds // 2)
    for sc in SCENARIO_SPECS.keys():
        if args.n_seeds <= 10:
            jobs.append((sc, 0, args.n_seeds))
        else:
            jobs.append((sc, 0, half))
            jobs.append((sc, half, args.n_seeds))

    def _launch(job: tuple[str, int, int]) -> None:
        sc, s0, s1 = job
        cmd = [
            sys.executable, __file__,
            "--worker-scenario", sc,
            "--seed-start", str(s0),
            "--seed-end", str(s1),
            "--robots-dir", str(robots_dir),
            "--out-dir", str(out_dir),
        ]
        subprocess.run(cmd, check=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(_launch, jobs))

    all_records: list[dict[str, Any]] = []
    for p in sorted(out_dir.glob("part_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_records.append(json.loads(line))

    merged_path = out_dir / "paper_eval_all.jsonl"
    with merged_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_summary(all_records, out_dir)
    print(f"\n总耗时: {time.perf_counter() - t0:.1f}s | 共 {len(all_records)} 条评测记录 -> {merged_path}")


if __name__ == "__main__":
    main()

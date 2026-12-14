#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""关键阈值敏感性分析小测试（本地 MuJoCo，CRN 严格配对）。

测试两组审稿人最关注的核心阈值：
  1. 三档分支阈值 (Tier-1, Tier-2) in {(3.0, 7.0), (4.5, 10.0) [默认], (6.0, 13.0)} px（±33% 变动）
     在 S1_SmallErr（效率）与 S2_LargeErr（大漂移成功率）各 N=10 配对种子（共 60 局）。
  2. RSE 阻尼增益 gamma in {0.65, 0.85 [默认], 1.05}（±24% 变动）
     在 Delta_phi in {0°, 6°, 15°, 30°}（每角 5 方向，共 60 条闭环轨迹）的收敛步数与终值精度。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.approach_planner import run_approach_calib_policy
from core.kinematics import TOOL_GRIP_M, build_vertical_flange_R
from core.online_calib import OnlineHandEyeCalibrator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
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
    SimGemini2Sensor,
)


def main() -> None:
    t0 = time.perf_counter()
    robots_dir = Path(r"D:\杂七杂八\奥校研究院机械臂urdf\piper_mujoco\piper_rl\robots\piper")
    out_dir = ROOT / "results" / "paper_eval_n20"
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = build_textured_table_scene(robots_dir, out_dir / "scene_sensitivity.xml")

    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)

    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    rse_calib_sim = HoverRSECalibration.from_handeye(gt_R, gt_t, REAL_GEMINI2_K, hover_z_m=0.080)
    rse_calib_sim.uv_ref = rse_calib_sim.uv_ref + np.array([0.8, -0.9], dtype=np.float64)
    rse_calib_sim.calibrated_measured = True

    # ==================== Part 1: 分支阈值敏感性 (±33%) ====================
    tier_configs = [
        ("Tight (3.0 / 7.0 px)",   3.0, 7.0),
        ("Nominal (4.5 / 10.0 px)", 4.5, 10.0),
        ("Loose (6.0 / 13.0 px)",  6.0, 13.0),
    ]
    scenarios = [
        ("S1_SmallErr", 1.5, 0.4),
        ("S2_LargeErr", 18.0, 6.0),
    ]
    n_seeds = 10
    tier_results: dict[str, dict[str, Any]] = {}

    print("=== Part 1: Branching Threshold Sensitivity (N=10 CRN Paired Seeds) ===", flush=True)
    for sc_name, tr_mm, rot_deg in scenarios:
        sc_hash = sum(ord(c) for c in sc_name) * 101
        tier_results[sc_name] = {}
        for cfg_label, t1_px, t2_px in tier_configs:
            recs = []
            for seed in range(n_seeds):
                rng = np.random.default_rng(202600 + sc_hash + seed * 97)
                duck_xyz, yaw_deg = sample_target_pose(rng)
                R_est, t_est = sample_extrinsic_error(rng, trans_mm=tr_mm, rot_deg=rot_deg)

                backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
                backend.R_cam2flange = R_est.copy()
                backend.t_cam2flange = t_est.copy()
                backend.reset_travel_metrics()
                sensor.reset_rng(seed=seed * 31 + 7, noise_scale=1.0, calib_pos_bias_m=None)
                gt_pos, gt_yaw = backend.duck_gt_pose()

                cal = OnlineHandEyeCalibrator(
                    R_cam2flange_init=R_est,
                    t_cam2flange_init=t_est,
                    table_z_m=backend.table_z_m,
                    enable_gates=True,
                )
                res = run_approach_calib_policy(
                    method="V2_ApproachCalib",
                    scenario=sc_name,
                    seed=seed,
                    backend=backend,
                    sensor=sensor,
                    calibrator=cal,
                    gt_pos=gt_pos,
                    gt_yaw_deg=gt_yaw,
                    gt_R_c2f=gt_R,
                    gt_t_c2f=gt_t,
                    cons_px_thresh=t1_px,
                    large_px_thresh=t2_px,
                    rse_calib=rse_calib_sim,
                )
                recs.append({
                    "seed": seed,
                    "success": bool(res.success),
                    "n_views": int(res.n_views),
                    "pos_err_mm": float(res.pos_err_mm),
                    "l1_deg": float(res.extra.get("total_joint_l1_deg", 0.0)),
                    "mode_used": str(res.extra.get("mode_used", "")),
                })

            sr = 100.0 * sum(r["success"] for r in recs) / len(recs)
            vw = float(np.mean([r["n_views"] for r in recs]))
            xy = float(np.mean([r["pos_err_mm"] for r in recs if r["pos_err_mm"] >= 0]))
            l1 = float(np.mean([r["l1_deg"] for r in recs]))
            tier_results[sc_name][cfg_label] = {
                "t1_px": t1_px,
                "t2_px": t2_px,
                "success_pct": round(sr, 1),
                "n_ok": int(sum(r["success"] for r in recs)),
                "n_total": len(recs),
                "views": round(vw, 2),
                "xy_mm": round(xy, 1),
                "l1_deg": round(l1, 0),
                "modes": [r["mode_used"] for r in recs],
            }
            print(
                f"  {sc_name:11s} | {cfg_label:24s} | SR={sr:5.1f}% ({sum(r['success'] for r in recs)}/{len(recs)}) | "
                f"views={vw:.2f} | XY={xy:4.1f}mm | L1={l1:4.0f}°",
                flush=True,
            )

    # ==================== Part 2: RSE 增益敏感性 (±24%) ====================
    print("\n=== Part 2: RSE Gain Sensitivity (gamma in {0.65, 0.85, 1.05}) ===", flush=True)
    base_calib = HoverRSECalibration.from_handeye(gt_R, gt_t, REAL_GEMINI2_K, hover_z_m=0.080)
    duck_xyz = np.array([0.285, 0.005, 0.002], dtype=np.float64)
    hover_z_grip = backend.table_z_m + 0.030 + base_calib.hover_z_m
    R_vert = build_vertical_flange_R(0.0)

    # 标定平衡指令点
    backend.reset_scene(duck_xyz, yaw_deg=0.0, obstacles=[])
    gt_pos0, _ = backend.duck_gt_pose()
    eq_cmd_xy = gt_pos0[:2].copy()
    eq_tcp_xy = gt_pos0[:2].copy()
    cal_rse = SelfRefRSEEstimator(base_calib, pos_tol_mm=0.0, px_tol=0.0, gain=0.85, max_step_m=0.045, max_search_radius_px=340.0)
    for _ in range(6):
        q0 = backend.reachable_q(np.array([eq_cmd_xy[0], eq_cmd_xy[1], hover_z_grip + TOOL_GRIP_M]), R_vert, q_seed=backend.joints_deg(), j5_cap=75.0)
        backend.movej(q0, T=0.85)
        q_now0 = backend.joints_deg()
        T_f0 = backend.fk_flange_pose(q_now0)
        eq_tcp_xy = (T_f0[:3, 3] + T_f0[:3, :3] @ np.array([0.0, 0.0, TOOL_GRIP_M]))[:2]
        fr0 = sensor.capture(q_now0, backend.fk_camera(q_now0))
        s0 = cal_rse.compute_step(fr0.bgr, T_f0[:3, :3])
        if s0.valid:
            eq_cmd_xy = eq_cmd_xy + s0.delta_base_xy_m
    eq_offset_local = eq_tcp_xy - gt_pos0[:2]

    gammas = [0.65, 0.85, 1.05]
    dphis = [0.0, 6.0, 15.0, 30.0]
    dirs = [0.0, 72.0, 144.0, 216.0, 288.0]
    rse_results: dict[str, Any] = {}

    for g in gammas:
        errs_k3, errs_k4, conv_flags = [], [], []
        for dphi in dphis:
            rad = math.radians(dphi)
            Rz_err = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float64)
            calib_err = HoverRSECalibration(
                hover_z_m=base_calib.hover_z_m,
                uv_ref=base_calib.uv_ref.copy(),
                J_flange_px_per_m=base_calib.J_flange_px_per_m @ Rz_err.T,
                calibrated_measured=True,
                source=f"g{g}_phi{dphi}",
            )
            rse = SelfRefRSEEstimator(calib_err, pos_tol_mm=0.0, px_tol=0.0, gain=g, max_step_m=0.045, max_search_radius_px=340.0)
            for idx, th_deg in enumerate(dirs):
                backend.reset_scene(duck_xyz, yaw_deg=0.0, obstacles=[])
                sensor.reset_rng(seed=2000 + int(g * 100) + int(dphi) * 10 + idx, noise_scale=1.0)
                gt_p, _ = backend.duck_gt_pose()
                target_eq = gt_p[:2] + eq_offset_local
                th = math.radians(th_deg)
                hxy = eq_cmd_xy + 0.022 * np.array([math.cos(th), math.sin(th)], dtype=np.float64)
                curve = []
                for k in range(5):
                    q_h = backend.reachable_q(np.array([hxy[0], hxy[1], hover_z_grip + TOOL_GRIP_M]), R_vert, q_seed=backend.joints_deg(), j5_cap=75.0)
                    backend.movej(q_h, T=0.80)
                    qn = backend.joints_deg()
                    Tf = backend.fk_flange_pose(qn)
                    tcp = (Tf[:3, 3] + Tf[:3, :3] @ np.array([0.0, 0.0, TOOL_GRIP_M]))[:2]
                    curve.append(float(np.linalg.norm(tcp - target_eq) * 1000.0))
                    if k == 4:
                        break
                    fr = sensor.capture(qn, backend.fk_camera(qn))
                    sr = rse.compute_step(fr.bgr, Tf[:3, :3])
                    if sr.valid:
                        hxy = hxy + sr.delta_base_xy_m
                errs_k3.append(curve[3])
                errs_k4.append(curve[4])
                conv_flags.append(min(curve[1:]) < 2.5)
        rse_results[f"{g:.2f}"] = {
            "gamma": g,
            "mean_err_k3_mm": round(float(np.mean(errs_k3)), 2),
            "mean_err_k4_mm": round(float(np.mean(errs_k4)), 2),
            "conv_rate_pct": round(100.0 * sum(conv_flags) / len(conv_flags), 1),
            "n_trajs": len(conv_flags),
        }
        print(
            f"  gamma={g:.2f} | conv(<2.5mm)={rse_results[f'{g:.2f}']['conv_rate_pct']:5.1f}% ({sum(conv_flags)}/{len(conv_flags)}) | "
            f"mean_k3={np.mean(errs_k3):.2f}mm | mean_k4={np.mean(errs_k4):.2f}mm",
            flush=True,
        )

    payload = {"tier_sensitivity": tier_results, "rse_gain_sensitivity": rse_results, "elapsed_s": round(time.perf_counter() - t0, 1)}
    json_path = out_dir / "sensitivity_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 写出精简 Markdown 存档供补充材料 / Rebuttal 使用
    md = [
        "# 关键阈值敏感性分析汇总（MuJoCo CRN 配对）",
        "",
        "## 1. 三档分支阈值敏感性（±33%，每组 N=10 配对种子）",
        "",
        "| 工况 | 分支阈值 (Tier-1 / Tier-2) | 成功率 | 平均视角数 | 定位 XY 误差 (mm) | 关节行程 L1 (°) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for sc_name in ["S1_SmallErr", "S2_LargeErr"]:
        for cfg_label, v in tier_results[sc_name].items():
            md.append(f"| `{sc_name}` | {cfg_label} | {v['n_ok']}/{v['n_total']} ({v['success_pct']:.1f}%) | {v['views']:.2f} | {v['xy_mm']:.1f} | {v['l1_deg']:.0f} |")
    md.extend([
        "",
        "## 2. RSE 阻尼增益敏感性（±24%，Δφ ∈ {0°, 6°, 15°, 30°}，各 20 条轨迹）",
        "",
        "| 阻尼增益 γ | 4 步内收敛率 (<2.5 mm) | 第 3 步均值真值误差 (mm) | 第 4 步均值真值误差 (mm) |",
        "| :---: | :---: | :---: | :---: |",
    ])
    for gk, v in rse_results.items():
        md.append(f"| `{gk}` | {v['conv_rate_pct']:.1f}% ({v['n_trajs']} 条) | {v['mean_err_k3_mm']:.2f} | {v['mean_err_k4_mm']:.2f} |")

    md_path = out_dir / "sensitivity_summary.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nDone in {time.perf_counter()-t0:.1f}s -> {md_path}")


if __name__ == "__main__":
    main()

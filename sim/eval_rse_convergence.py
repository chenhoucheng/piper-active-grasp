#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MuJoCo 仿真验证：Level-3 纯 RGB Hover RSE 理论收缩模型 vs. 真实闭环误差曲线。

验证 Eq. (6)-(7)：
  e_{k+1} = (I - gamma * eta * R_z(Delta_phi)) e_k
  kappa(gamma, eta, Delta_phi) = sqrt(1 - 2*gamma*eta*cos(Delta_phi) + gamma^2*eta^2)

扫描未建模面内旋转偏差 Delta_phi in {0, 6, 15, 30, 60, 90, 110} deg，
每个角度 5 个对称初始 XY 偏移方向（初始偏差 ~22 mm），共 35 条真实 MuJoCo RGB 闭环轨迹，
每步记录真实 MuJoCo 地面真值平面误差 ||p_tcp,xy - p_obj,xy*||_2 与理论预测曲线。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.kinematics import TOOL_GRIP_M, build_vertical_flange_R
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from sim.eval_online_calib import TrackedSimBackend, build_textured_table_scene
from sim.sim_backend import (
    REAL_GEMINI2_K,
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SIM_MUJOCO_K,
    SimGemini2Sensor,
)


def theoretical_kappa(gamma: float, eta: float, dphi_deg: float) -> float:
    rad = math.radians(dphi_deg)
    return math.sqrt(max(0.0, 1.0 - 2.0 * gamma * eta * math.cos(rad) + (gamma * eta) ** 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots-dir", default=r"D:\杂七杂八\奥校研究院机械臂urdf\piper_mujoco\piper_rl\robots\piper")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "paper_eval_n20"))
    args = ap.parse_args()
    robots_dir = Path(args.robots_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    xml_path = build_textured_table_scene(robots_dir, out_dir / "scene_rse_conv.xml")
    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=42)

    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    base_calib = HoverRSECalibration.from_handeye(gt_R, gt_t, SIM_MUJOCO_K, hover_z_m=0.080)

    gamma = 0.85
    n_steps = 6
    init_radius_m = 0.022
    angles_deg = [0.0, 6.0, 15.0, 30.0, 60.0, 90.0, 110.0]
    init_dirs_deg = [0.0, 72.0, 144.0, 216.0, 288.0]

    duck_xyz = np.array([0.285, 0.005, 0.002], dtype=np.float64)
    hover_z_grip = backend.table_z_m + 0.030 + base_calib.hover_z_m
    R_vert = build_vertical_flange_R(0.0)

    # 标定 MuJoCo 相机在悬停位对小黄鸭 2D 质心的精确平衡点（用当前 FK tcp_xy 闭环更新消除 PD 重力下垂偏差）
    backend.reset_scene(duck_xyz, yaw_deg=0.0, obstacles=[])
    gt_pos0, _ = backend.duck_gt_pose()
    eq_cmd_xy = gt_pos0[:2].copy()
    eq_tcp_xy = gt_pos0[:2].copy()
    cal_rse = SelfRefRSEEstimator(base_calib, pos_tol_mm=0.0, px_tol=0.0, gain=0.85, max_step_m=0.045, max_search_radius_px=340.0)
    for _ in range(6):
        flange_xyz0 = np.array([eq_cmd_xy[0], eq_cmd_xy[1], hover_z_grip + TOOL_GRIP_M], dtype=np.float64)
        q0 = backend.reachable_q(flange_xyz0, R_vert, q_seed=backend.joints_deg(), j5_cap=75.0)
        backend.movej(q0, T=0.85)
        q_now0 = backend.joints_deg()
        T_f0 = backend.fk_flange_pose(q_now0)
        eq_tcp_xy = (T_f0[:3, 3] + T_f0[:3, :3] @ np.array([0.0, 0.0, TOOL_GRIP_M]))[:2]
        fr0 = sensor.capture(q_now0, backend.fk_camera(q_now0))
        step0 = cal_rse.compute_step(fr0.bgr, T_f0[:3, :3])
        if step0.valid:
            eq_cmd_xy = eq_cmd_xy + step0.delta_base_xy_m
    eq_offset_local = eq_tcp_xy - gt_pos0[:2]
    print(f"Equilibrium RGB-centroid offset from duck origin: {np.round(eq_offset_local * 1000.0, 2).tolist()} mm")

    results: dict[str, dict] = {}
    for dphi in angles_deg:
        rad = math.radians(dphi)
        Rz_err = np.array(
            [[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]],
            dtype=np.float64,
        )
        # 模拟未建模面内旋转偏差 Δφ：标称悬停雅可比 J_nom = J_true @ R_z(-Δφ)
        # => J_nom^{-1} J_true = R_z(+Δφ)
        J_mismatched = base_calib.J_flange_px_per_m @ Rz_err.T
        calib_err = HoverRSECalibration(
            hover_z_m=base_calib.hover_z_m,
            uv_ref=base_calib.uv_ref.copy(),
            J_flange_px_per_m=J_mismatched,
            calibrated_measured=True,
            source=f"mismatched_{dphi:.0f}deg",
        )
        rse = SelfRefRSEEstimator(
            rse_calib=calib_err,
            pos_tol_mm=0.0,  # 不提前早停，完整记录 6 步收敛/发散曲线
            px_tol=0.0,
            gain=gamma,
            max_step_m=0.045,
            max_search_radius_px=340.0,
        )

        trajs_gt_mm: list[list[float]] = []
        trajs_rse_mm: list[list[float]] = []
        for idx, th_deg in enumerate(init_dirs_deg):
            backend.reset_scene(duck_xyz, yaw_deg=0.0, obstacles=[])
            sensor.reset_rng(seed=1000 + int(dphi) * 10 + idx, noise_scale=1.0)
            gt_pos, _ = backend.duck_gt_pose()
            target_eq_xy = gt_pos[:2] + eq_offset_local

            th = math.radians(th_deg)
            # 初始指令基于平衡点指令 eq_cmd_xy 偏移，消除静态重力下垂偏移，真实测量闭环相对收敛动态
            hover_xy = eq_cmd_xy + init_radius_m * np.array([math.cos(th), math.sin(th)], dtype=np.float64)

            gt_curve = []
            rse_curve = []
            for k in range(n_steps + 1):
                hover_xy_clamped = np.array(
                    [np.clip(hover_xy[0], 0.16, 0.42), np.clip(hover_xy[1], -0.18, 0.18)],
                    dtype=np.float64,
                )
                flange_xyz = np.array(
                    [hover_xy_clamped[0], hover_xy_clamped[1], hover_z_grip + TOOL_GRIP_M],
                    dtype=np.float64,
                )
                q_hov = backend.reachable_q(flange_xyz, R_vert, q_seed=backend.joints_deg(), j5_cap=75.0)
                if q_hov is None:
                    gt_err = float(np.linalg.norm(hover_xy - eq_cmd_xy) * 1000.0)
                    gt_curve.append(round(min(gt_err, 95.0), 3))
                    rse_curve.append(float("nan"))
                    continue

                backend.movej(q_hov, T=0.85)
                q_now = backend.joints_deg()
                T_f = backend.fk_flange_pose(q_now)
                tcp_xyz = T_f[:3, 3] + T_f[:3, :3] @ np.array([0.0, 0.0, TOOL_GRIP_M])
                gt_err = float(np.linalg.norm(tcp_xyz[:2] - target_eq_xy) * 1000.0)
                gt_curve.append(round(gt_err, 3))

                if k == n_steps:
                    break

                fr = sensor.capture(q_now, backend.fk_camera(q_now))
                step_res = rse.compute_step(fr.bgr, T_f[:3, :3])
                if not step_res.valid:
                    rse_curve.append(float("nan"))
                    if step_res.uv_det is not None:
                        duv = step_res.uv_det - calib_err.uv_ref
                        df = calib_err.J_inv_m_per_px @ duv
                        sn = float(np.linalg.norm(df))
                        if sn > 1e-4:
                            df = df * (min(0.035, gamma * sn) / sn)
                            step_b = T_f[:3, :3] @ np.array([df[0], df[1], 0.0])
                            hover_xy = hover_xy + step_b[:2]
                    continue

                rse_curve.append(round(float(step_res.err_mm), 3))
                hover_xy = hover_xy + step_res.delta_base_xy_m

            trajs_gt_mm.append(gt_curve)
            trajs_rse_mm.append(rse_curve)

        arr = np.asarray(trajs_gt_mm, dtype=np.float64)
        mean_gt = np.mean(arr, axis=0)
        std_gt = np.std(arr, axis=0)
        kappa = theoretical_kappa(gamma, 1.0, dphi)
        e0_mean = float(mean_gt[0])
        theory = [round(e0_mean * (kappa ** k), 3) for k in range(n_steps + 1)]

        results[f"{int(dphi)}"] = {
            "dphi_deg": dphi,
            "gamma": gamma,
            "kappa_theory": round(kappa, 4),
            "theory_mm": theory,
            "mean_gt_mm": [round(float(x), 3) for x in mean_gt],
            "std_gt_mm": [round(float(x), 3) for x in std_gt],
            "trajs_gt_mm": trajs_gt_mm,
        }
        print(
            f"dphi={dphi:5.1f} deg | kappa={kappa:.3f} | "
            f"theory={theory[:4]} | sim_gt={[round(float(x), 2) for x in mean_gt[:5]]} -> k6={mean_gt[-1]:.2f} mm"
        )

    out_path = out_dir / "rse_convergence_sim.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

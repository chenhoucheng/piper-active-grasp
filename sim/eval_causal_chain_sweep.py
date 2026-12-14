#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导师核心建议实验 1：0°–170° 端到端盲态路由因果链扫角实验（10 角度 × N=10 = 100 局）。

逐局记录完整可检验因果链：
  1) 两视角静态场景残差 (e_cons_px, e_cons_mm)
  2) 实际盲判选路 (Path A Fast-Track / Path B Hover RSE / Path C Global Recovery -> Path B)
  3) 恢复前后控制器雅可比面内旋转失配 (ctrl_mismatch_before_deg -> ctrl_mismatch_after_deg)
     及对应理论收缩因子 (kappa_before -> kappa_after)
  4) 悬停收敛真值 XY 误差与物理抓取成功率 (hover_gt_err_mm, success)
"""
from __future__ import annotations

import argparse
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

from core.approach_planner import _capture_view_measurement
from core.estimator import BaseFrameFusionEstimator
from core.executor import DiscreteGatedExecutor
from core.fsm import DEFAULT_SCAN_Q_DEG
from core.kinematics import TOOL_GRIP_M, build_vertical_flange_R
from core.online_calib import OnlineHandEyeCalibrator, so3_exp, so3_log_angle_deg
from core.perception import ObsQualityEstimator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from core.types import TargetBelief
from sim.eval_online_calib import TrackedSimBackend, build_textured_table_scene, sample_target_pose
from sim.sim_backend import (
    REAL_GEMINI2_K,
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SimGemini2Sensor,
)


def compute_jacobian_rot_mismatch_deg(J_nom: np.ndarray, J_true: np.ndarray) -> float:
    """计算标称悬停雅可比 J_nom 相对真实雅可比 J_true 的有效面内旋转失配角 Δφ_ctrl (deg)。
    由线性闭环矩阵 M = J_nom^{-1} J_true 的旋转分量（正交极分解）精确提取。
    """
    M = np.linalg.inv(J_nom) @ J_true
    U, _, Vt = np.linalg.svd(M)
    R2 = U @ Vt
    if np.linalg.det(R2) < 0:
        U[:, -1] *= -1.0
        R2 = U @ Vt
    ang = abs(math.degrees(math.atan2(float(R2[1, 0]), float(R2[0, 0]))))
    return ang


def theoretical_kappa(gamma: float, dphi_deg: float, eta: float = 1.0) -> float:
    return math.sqrt(max(0.0, 1.0 - 2.0 * gamma * eta * math.cos(math.radians(dphi_deg)) + (gamma * eta) ** 2))


def sample_ladder_extrinsic(rng: np.random.Generator, rot_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """生成 0°–170° 阶梯外参误差：0° 为标定态 (0.4°/1.5mm)，其余为物理面内拧转/重装 + 轻微离轴 + 偏心。"""
    if rot_deg <= 0.5:
        u_r = rng.normal(size=3); u_r /= max(float(np.linalg.norm(u_r)), 1e-9)
        u_t = rng.normal(size=3); u_t /= max(float(np.linalg.norm(u_t)), 1e-9)
        R_est = REAL_GEMINI2_R_CAM_CV2FLANGE @ so3_exp(u_r * math.radians(0.4))
        t_est = REAL_GEMINI2_T_CAM2FLANGE + u_t * 0.0015
        return R_est, t_est

    sign = 1.0 if rng.random() > 0.5 else -1.0
    tilt_amp = 0.8 if rot_deg <= 15.0 else 2.2
    tilt_x = math.radians(float(rng.uniform(-tilt_amp, tilt_amp)))
    tilt_y = math.radians(float(rng.uniform(-tilt_amp, tilt_amp)))
    rot_z = math.radians(sign * rot_deg)
    R_est = REAL_GEMINI2_R_CAM_CV2FLANGE @ so3_exp(np.array([tilt_x, tilt_y, rot_z], dtype=np.float64))

    tr_mm = 6.0 if rot_deg <= 6.5 else (10.0 if rot_deg <= 15.5 else 18.0)
    u_t = rng.normal(size=3)
    u_t[2] *= 0.35
    u_t /= max(float(np.linalg.norm(u_t)), 1e-9)
    t_est = REAL_GEMINI2_T_CAM2FLANGE + u_t * (tr_mm / 1000.0)
    return R_est, t_est


def run_blind_chain_trial(
    rot_deg: float,
    seed: int,
    backend: TrackedSimBackend,
    sensor: SimGemini2Sensor,
    R_est: np.ndarray,
    t_est: np.ndarray,
    gt_pos: np.ndarray,
) -> dict[str, Any]:
    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    gamma = 0.85

    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)
    calibrator = OnlineHandEyeCalibrator(
        R_cam2flange_init=R_est,
        t_cam2flange_init=t_est,
        table_z_m=backend.table_z_m,
        enable_gates=True,
    )

    # 真实悬停雅可比 vs 标称旧悬停雅可比（反映未恢复前控制器失配 Δφ_ctrl_before）
    rse_true = HoverRSECalibration.from_handeye(gt_R, gt_t, REAL_GEMINI2_K, hover_z_m=0.080)
    R_rel_cam = gt_R.T @ R_est
    inplane_rad = math.atan2(float(R_rel_cam[1, 0]), float(R_rel_cam[0, 0]))
    Rz_stale = np.array(
        [[math.cos(inplane_rad), -math.sin(inplane_rad)], [math.sin(inplane_rad), math.cos(inplane_rad)]],
        dtype=np.float64,
    )
    rse_stale = HoverRSECalibration(
        hover_z_m=rse_true.hover_z_m,
        uv_ref=rse_true.uv_ref.copy(),
        J_flange_px_per_m=rse_true.J_flange_px_per_m @ Rz_stale.T,
        calibrated_measured=True,
        source="stale_nominal",
    )
    ctrl_mismatch_before = compute_jacobian_rot_mismatch_deg(rse_stale.J_flange_px_per_m, rse_true.J_flange_px_per_m)

    # -------------------- Stage 1: 两视角盲态一致性诊断 --------------------
    backend.grip_open(70.0)
    scan_q = DEFAULT_SCAN_Q_DEG.copy()
    q2 = scan_q + np.array([0.0, +4.0, -4.0, 0.0, +8.0, 0.0], dtype=np.float64)

    backend.movej(scan_q, T=0.60, grip_mm=70.0)
    meas1, obs1, f1 = _capture_view_measurement(backend, sensor, perception, calibrator, n_frames=1, tag="v1")
    calibrator.add_measurement(meas1)

    backend.movej(q2, T=0.60, grip_mm=70.0)
    meas2, obs2, f2 = _capture_view_measurement(backend, sensor, perception, calibrator, n_frames=1, tag="v2")
    calibrator.add_measurement(meas2)

    e_cons_px, e_cons_mm, n_inl = calibrator.check_static_consistency(meas1, meas2)
    cov_ok = bool((obs1 is not None and obs1.valid and obs1.depth_coverage >= 0.20) or (obs2 is not None and obs2.valid and obs2.depth_coverage >= 0.20))

    # -------------------- Stage 2: 实际盲判三路径分流 --------------------
    if (e_cons_px >= 0.0) and (e_cons_px < 4.5) and cov_ok and (e_cons_mm < 0.0 or e_cons_mm < 30.0):
        path_selected = "Path_A_FastTrack"
    elif e_cons_px >= 60.0:
        path_selected = "Path_C_GlobalRecovery"
    else:
        path_selected = "Path_B_HoverRSE"

    accepted_global = False
    rse_calib_use = rse_stale

    # -------------------- Stage 3: 路径 C 全局恢复与动态雅可比重投影 --------------------
    if path_selected == "Path_C_GlobalRecovery":
        tri_offsets = [
            np.array([0.0, 0.0, 0.0, +14.0, -9.0, +16.0], dtype=np.float64),
            np.array([0.0, 0.0, 0.0, -14.0, +9.0, -16.0], dtype=np.float64),
            np.array([+9.0, -3.0, +3.0, 0.0, -11.0, +12.0], dtype=np.float64),
        ]
        for idx, dq in enumerate(tri_offsets):
            qc = scan_q + dq
            if backend.path_safe(backend.joints_deg(), qc, allow_target=False):
                backend.movej(qc, T=0.60, grip_mm=70.0)
                mk, _, _ = _capture_view_measurement(backend, sensor, perception, calibrator, n_frames=1, tag=f"vc{idx}")
                if mk is not None:
                    calibrator.add_measurement(mk)
        solve_res = calibrator.solve(optimize_extrinsics=True)
        accepted_global = bool(solve_res.accepted_update)
        backend.R_cam2flange = calibrator.R_cur.copy()
        backend.t_cam2flange = calibrator.t_cur.copy()
        p_init = solve_res.p_obj_base.copy()
        if accepted_global:
            try:
                rse_calib_use = HoverRSECalibration.from_handeye(
                    calibrator.R_cur, calibrator.t_cur, REAL_GEMINI2_K, hover_z_m=0.080
                )
            except ValueError:
                rse_calib_use = rse_stale
    else:
        p_init, _ = calibrator.estimate_target_with_current_extrinsics()

    rot_after_deg = so3_log_angle_deg(calibrator.R_cur, gt_R)
    ctrl_mismatch_after = compute_jacobian_rot_mismatch_deg(rse_calib_use.J_flange_px_per_m, rse_true.J_flange_px_per_m)

    # -------------------- Stage 4: 悬停伺服（Path B / C）与物理抓取 --------------------
    p_init[0] = float(np.clip(p_init[0], 0.19, 0.38))
    p_init[1] = float(np.clip(p_init[1], -0.13, 0.13))
    rse_final_err_mm = -1.0
    rgb_yaw_final = 0.0
    yaw_ok = False

    if path_selected == "Path_A_FastTrack":
        p_grasp = np.array([p_init[0], p_init[1], backend.table_z_m + 0.030], dtype=np.float64)
        # 2-view belief yaw
        if obs2 is not None and obs2.valid:
            f2.T_cam2base = calibrator.fk_camera_est(meas2.T_flange2base)
            o2 = perception.assess_single(f2)
            if o2.valid:
                b = estimator.update(o2, f2)
                if b.yaw_valid:
                    rgb_yaw_final = b.yaw_rad
                    yaw_ok = True
    else:
        rse = SelfRefRSEEstimator(
            rse_calib=rse_calib_use,
            pos_tol_mm=1.8,
            px_tol=5.0,
            gain=gamma,
            max_step_m=0.032,
            max_search_radius_px=300.0,
        )
        hover_xy = p_init[:2].copy()
        hover_z_grip = backend.table_z_m + 0.030 + rse_calib_use.hover_z_m
        R_vert = build_vertical_flange_R(0.0)
        for _ in range(5):
            hover_xy[0] = float(np.clip(hover_xy[0], 0.17, 0.40))
            hover_xy[1] = float(np.clip(hover_xy[1], -0.15, 0.15))
            flange_xyz = np.array([hover_xy[0], hover_xy[1], hover_z_grip + TOOL_GRIP_M], dtype=np.float64)
            q_hov = backend.reachable_q(flange_xyz, R_vert, q_seed=backend.joints_deg(), j5_cap=72.0)
            if q_hov is None:
                break
            backend.movej(q_hov, T=0.75, grip_mm=70.0)
            q_now = backend.joints_deg()
            T_f = backend.fk_flange_pose(q_now)
            fr_rse = sensor.capture(q_now, calibrator.fk_camera_est(T_f))
            sr = rse.compute_step(fr_rse.bgr, T_f[:3, :3])
            if not sr.valid:
                if sr.uv_det is not None:
                    duv = sr.uv_det - rse_calib_use.uv_ref
                    df = rse_calib_use.J_inv_m_per_px @ duv
                    sn = float(np.linalg.norm(df))
                    if sn > 1e-4:
                        df = df * (min(0.028, 0.7 * sn) / sn)
                        sb = T_f[:3, :3] @ np.array([df[0], df[1], 0.0])
                        hover_xy = hover_xy + sb[:2]
                        continue
                break
            rse_final_err_mm = float(sr.err_mm)
            ry, _ = rse.estimate_open_yaw_from_rgb(fr_rse.bgr, T_f[:3, :3], uv_prior=sr.uv_det)
            if ry is not None:
                rgb_yaw_final = float(ry)
                yaw_ok = True
            if sr.converged:
                break
            hover_xy = hover_xy + sr.delta_base_xy_m
        p_grasp = np.array([hover_xy[0], hover_xy[1], backend.table_z_m + 0.030], dtype=np.float64)

    hover_gt_err_mm = float(np.linalg.norm(p_grasp[:2] - gt_pos[:2]) * 1000.0)
    belief = TargetBelief(
        mean_xyz=p_grasp,
        cov_xyz=np.diag([0.004 ** 2, 0.004 ** 2, 0.005 ** 2]),
        n_views=len(calibrator.measurements),
        last_quality=0.9,
        last_occlusion=0.0,
    )
    if yaw_ok:
        belief.yaw_cos2 = math.cos(2.0 * rgb_yaw_final)
        belief.yaw_sin2 = math.sin(2.0 * rgb_yaw_final)
        belief.yaw_valid = True

    executor = DiscreteGatedExecutor(backend, perception, enable_gate_check=False, enable_yaw_align=True)
    ok, raw_mode, _ = executor.execute_grasp(belief, estimator, sensor)
    backend.go_zero()

    return {
        "rot_init_deg": rot_deg,
        "seed": seed,
        "e_cons_px": round(float(e_cons_px), 2),
        "e_cons_mm": round(float(e_cons_mm), 2),
        "path_selected": path_selected,
        "accepted_global": accepted_global,
        "rot_after_deg": round(float(rot_after_deg), 2),
        "ctrl_mismatch_before_deg": round(float(ctrl_mismatch_before), 2),
        "ctrl_mismatch_after_deg": round(float(ctrl_mismatch_after), 2),
        "kappa_before": round(theoretical_kappa(gamma, ctrl_mismatch_before), 3),
        "kappa_after": round(theoretical_kappa(gamma, ctrl_mismatch_after), 3),
        "rse_final_err_mm": round(float(rse_final_err_mm), 2),
        "hover_gt_err_mm": round(float(hover_gt_err_mm), 2),
        "success": bool(ok),
        "failure_mode": "ok" if ok else str(raw_mode),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "results" / "paper_eval_n20" / "causal_chain_sweep.jsonl"))
    args = ap.parse_args()

    robots_dir = Path(r"D:\杂七杂八\奥校研究院机械臂urdf\piper_mujoco\piper_rl\robots\piper")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path = build_textured_table_scene(robots_dir, out_path.parent / f"scene_chain_{args.seed_start}_{args.seed_end}.xml")

    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)

    angles = [0.0, 6.0, 15.0, 30.0, 60.0, 90.0, 110.0, 130.0, 150.0, 170.0]
    t0 = time.perf_counter()
    rows = []
    with out_path.open("w", encoding="utf-8") as fout:
        for rot_deg in angles:
            sub = []
            for seed in range(args.seed_start, args.seed_end):
                rng = np.random.default_rng(202700 + int(rot_deg) * 1000 + seed * 41)
                duck_xyz, yaw_deg = sample_target_pose(rng)
                R_est, t_est = sample_ladder_extrinsic(rng, rot_deg)
                backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
                backend.R_cam2flange = R_est.copy()
                backend.t_cam2flange = t_est.copy()
                backend.reset_travel_metrics()
                sensor.reset_rng(seed=seed * 59 + int(rot_deg), noise_scale=1.0)
                gt_pos, _ = backend.duck_gt_pose()

                rec = run_blind_chain_trial(rot_deg, seed, backend, sensor, R_est, t_est, gt_pos)
                sub.append(rec)
                rows.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

            med_px = float(np.median([r["e_cons_px"] for r in sub]))
            nA = sum(r["path_selected"] == "Path_A_FastTrack" for r in sub)
            nB = sum(r["path_selected"] == "Path_B_HoverRSE" for r in sub)
            nC = sum(r["path_selected"] == "Path_C_GlobalRecovery" for r in sub)
            mb = float(np.median([r["ctrl_mismatch_before_deg"] for r in sub]))
            ma = float(np.median([r["ctrl_mismatch_after_deg"] for r in sub]))
            xy = float(np.median([r["hover_gt_err_mm"] for r in sub]))
            sr = 100.0 * sum(r["success"] for r in sub) / len(sub)
            print(
                f"[rot={rot_deg:5.1f}° | t={time.perf_counter()-t0:5.1f}s] e_px={med_px:6.1f} | "
                f"Route(A/B/C)={nA}/{nB}/{nC} | dphi:{mb:5.1f}°->{ma:4.1f}° | XY={xy:4.1f}mm | SR={sr:5.1f}%",
                flush=True,
            )

    print(f"Done {len(rows)} trials in {time.perf_counter()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()

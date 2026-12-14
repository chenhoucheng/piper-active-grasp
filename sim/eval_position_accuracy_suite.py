#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""高统计效力物理居中精度与紧间隙联合验证套件（支持多进程与 5060 Ti 训练机并行）：

三种评测模式（--mode）：
  1) causal_chain : 0°–170° 端到端盲态因果链审计（10 角度 × N 种子）
     逐局记录：两视角残差 -> 实际选路 -> 旋转/平移恢复精度 -> 控制器失配 Δφ_ctrl ->
     平衡点理论偏移 eq_shift_mm -> 物理末端真值居中误差 tcp_gt_xy_mm -> 抓取成败
  2) joint_duck   : 90°–170° 严重重装 + 100% 目标深度缺失联合压力测试（小黄鸭）
     配对对比：Direct_StaticRSE vs GlobalPM_NoDynJ vs Ours_PathC_DynRSE
  3) tight_sphere : 90°–170° 严重重装 + 100% 目标深度缺失 + 紧间隙对称球体（Ø56 mm，单侧仅 7 mm 余量）
     直接验证“不仅收敛，而且收敛到正确的毫米级抓取位置”，配对消融：
     Direct_StaticRSE vs GlobalPM_NoDynJ vs PathC_Asym3v_DynRSE vs Ours_PathC_Sym4v_DynRSE
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.approach_planner import _capture_view_measurement
from core.estimator import BaseFrameFusionEstimator
from core.executor import DiscreteGatedExecutor
from core.fsm import DEFAULT_SCAN_Q_DEG
from core.kinematics import TOOL_GRIP_M, build_vertical_flange_R
from core.online_calib import (
    OnlineHandEyeCalibrator,
    ViewMeasurement,
    extract_static_orb_features,
    so3_exp,
    so3_log_angle_deg,
)
from core.perception import ObsQualityEstimator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from core.types import RGBDFrame, TargetBelief
from sim.eval_online_calib import TrackedSimBackend, build_textured_table_scene, sample_target_pose
from sim.sim_backend import (
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SIM_MUJOCO_K,
    SimGemini2Sensor,
)


def compute_jacobian_rot_mismatch_deg(J_nom: np.ndarray, J_true: np.ndarray) -> float:
    M = np.linalg.inv(J_nom) @ J_true
    U, _, Vt = np.linalg.svd(M)
    R2 = U @ Vt
    if np.linalg.det(R2) < 0:
        U[:, -1] *= -1.0
        R2 = U @ Vt
    return abs(math.degrees(math.atan2(float(R2[1, 0]), float(R2[0, 0]))))


def theoretical_kappa(gamma: float, dphi_deg: float, eta: float = 1.0) -> float:
    return math.sqrt(max(0.0, 1.0 - 2.0 * gamma * eta * math.cos(math.radians(dphi_deg)) + (gamma * eta) ** 2))


def sample_ladder_extrinsic(rng: np.random.Generator, rot_deg: float) -> tuple[np.ndarray, np.ndarray, float]:
    """生成 0°–170° 阶梯外参误差，返回 (R_est, t_est, tr_init_mm)。"""
    if rot_deg <= 0.5:
        u_r = rng.normal(size=3); u_r /= max(float(np.linalg.norm(u_r)), 1e-9)
        u_t = rng.normal(size=3); u_t /= max(float(np.linalg.norm(u_t)), 1e-9)
        R_est = REAL_GEMINI2_R_CAM_CV2FLANGE @ so3_exp(u_r * math.radians(0.4))
        t_est = REAL_GEMINI2_T_CAM2FLANGE + u_t * 0.0015
        return R_est, t_est, 1.5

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
    return R_est, t_est, tr_mm


def build_tight_sphere_scene(src_robots_dir: Path, out_xml_path: Path, radius_m: float = 0.028) -> Path:
    """基于纹理桌面场景，将目标体替换为对称紧间隙黄色球体（默认 Ø56mm，单侧仅 7mm 夹爪余量）。"""
    base_xml = build_textured_table_scene(src_robots_dir, out_xml_path)
    xml_txt = base_xml.read_text(encoding="utf-8")
    sphere_body = f"""<body name="duck" pos="0.28 0.0 {radius_m:.4f}">
      <freejoint name="duck_free"/>
      <geom name="duck_body_geom" type="sphere" pos="0 0 0"
            size="{radius_m:.4f}" mass="0.032" rgba="0.98 0.85 0.12 1"
            friction="1.6 0.02 0.01" condim="4"/>
    </body>"""
    xml_new = re.sub(r'<body name="duck"[^>]*>.*?</body>', sphere_body, xml_txt, count=1, flags=re.S)
    assert 'type="sphere"' in xml_new and f'size="{radius_m:.4f}"' in xml_new, "Sphere replacement failed!"
    out_xml_path.write_text(xml_new, encoding="utf-8")
    return out_xml_path


def mask_out_target_depth(frame: RGBDFrame) -> RGBDFrame:
    """保留静态背景深度，但将目标前景掩码内深度 100% 置为 NaN（模拟透明/镜面目标深度彻底缺失）。"""
    mask = ObsQualityEstimator.yellow_mask(frame.bgr)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_dil = cv2.dilate(mask, k, iterations=1)
    d_mod = frame.depth_m.copy()
    d_mod[mask_dil > 0] = np.nan
    return RGBDFrame(bgr=frame.bgr, depth_m=d_mod, K=frame.K, T_cam2base=frame.T_cam2base, q_deg=frame.q_deg, timestamp=frame.timestamp)


def capture_target_nan_measurement(backend, sensor, perception, calibrator, tag: str):
    q_now = backend.joints_deg()
    T_flange = backend.fk_flange_pose(q_now)
    T_cam = calibrator.fk_camera_est(T_flange)
    fr = mask_out_target_depth(sensor.capture(q_now, T_cam))
    obs = perception.assess_single(fr)
    gray = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2GRAY)
    kp_uv, kp_desc, kp_p3d = extract_static_orb_features(fr.bgr, fr.depth_m, fr.K, max_features=350)
    hsv = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array([14, 70, 50], dtype=np.uint8), np.array([42, 255, 255], dtype=np.uint8))
    ys, xs = np.where(m > 0)
    uv_obs = np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64) if len(xs) > 40 else np.array([320.0, 240.0])
    meas = ViewMeasurement(
        T_flange2base=T_flange,
        K=fr.K,
        uv_obs=uv_obs,
        p_cam_obs=None,
        depth_valid=False,
        quality=0.2,
        tag=tag,
        gray=gray,
        depth_map=fr.depth_m,
        kp_uv=kp_uv,
        kp_desc=kp_desc,
        kp_p3d_cam=kp_p3d,
    )
    return meas, obs, fr


# 对称 4 姿态原地三轴微旋（对齐真机 approach_planner.py 成对正交激励）
SYM4_OFFSETS = [
    np.array([0.0, 0.0, 0.0, +14.0, -9.0, +16.0], dtype=np.float64),
    np.array([0.0, 0.0, 0.0, -14.0, +9.0, -16.0], dtype=np.float64),
    np.array([+9.0, -3.0, +3.0, 0.0, -11.0, +12.0], dtype=np.float64),
    np.array([-9.0, +3.0, -3.0, 0.0, +10.0, -14.0], dtype=np.float64),
]
ASYM3_OFFSETS = SYM4_OFFSETS[:3]


def run_hover_rse_loop(
    backend: TrackedSimBackend,
    sensor: SimGemini2Sensor,
    calibrator: OnlineHandEyeCalibrator,
    rse_calib_use: HoverRSECalibration,
    p_init: np.ndarray,
    gt_pos: np.ndarray,
    target_nan: bool,
    gamma: float = 0.85,
    grasp_z_m: float = 0.030,
) -> tuple[np.ndarray, float, float, float, bool]:
    """执行零目标深度纯 RGB 悬停 RSE，并返回真实物理末端居中误差 tcp_gt_xy_mm。"""
    p_init = p_init.copy()
    p_init[0] = float(np.clip(p_init[0], 0.19, 0.38))
    p_init[1] = float(np.clip(p_init[1], -0.13, 0.13))
    rse = SelfRefRSEEstimator(
        rse_calib=rse_calib_use,
        pos_tol_mm=1.8,
        px_tol=5.0,
        gain=gamma,
        max_step_m=0.032,
        max_search_radius_px=300.0,
    )
    hover_xy = p_init[:2].copy()
    hover_z_grip = backend.table_z_m + grasp_z_m + rse_calib_use.hover_z_m
    R_vert = build_vertical_flange_R(0.0)
    rse_final_err_mm = -1.0
    rgb_yaw_final = 0.0
    yaw_ok = False
    tcp_gt_xy_mm = float(np.linalg.norm(hover_xy - gt_pos[:2]) * 1000.0)
    last_T_f = None

    for _ in range(5):
        hover_xy[0] = float(np.clip(hover_xy[0], 0.17, 0.40))
        hover_xy[1] = float(np.clip(hover_xy[1], -0.15, 0.15))
        flange_xyz = np.array([hover_xy[0], hover_xy[1], hover_z_grip + TOOL_GRIP_M], dtype=np.float64)
        q_hov = backend.reachable_q(flange_xyz, R_vert, q_seed=backend.joints_deg(), j5_cap=72.0)
        if q_hov is None:
            break
        backend.movej(q_hov, T=0.72, grip_mm=70.0)
        q_now = backend.joints_deg()
        T_f = backend.fk_flange_pose(q_now)
        last_T_f = T_f
        tcp_gt_xy_mm = float(np.linalg.norm(T_f[:2, 3] - gt_pos[:2]) * 1000.0)
        fr_raw = sensor.capture(q_now, calibrator.fk_camera_est(T_f))
        fr_rse = mask_out_target_depth(fr_raw) if target_nan else fr_raw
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

    # 若最后一步更新了 hover_xy，再执行一次短程收敛到达最终悬停位，精确测量真实物理末端位置
    flange_final = np.array([float(np.clip(hover_xy[0], 0.17, 0.40)), float(np.clip(hover_xy[1], -0.15, 0.15)), hover_z_grip + TOOL_GRIP_M])
    q_fin = backend.reachable_q(flange_final, R_vert, q_seed=backend.joints_deg(), j5_cap=72.0)
    if q_fin is not None and last_T_f is not None and float(np.linalg.norm(flange_final[:2] - last_T_f[:2, 3])) > 0.002:
        backend.movej(q_fin, T=0.55, grip_mm=70.0)
        T_f = backend.fk_flange_pose(backend.joints_deg())
        tcp_gt_xy_mm = float(np.linalg.norm(T_f[:2, 3] - gt_pos[:2]) * 1000.0)

    p_grasp = np.array([hover_xy[0], hover_xy[1], backend.table_z_m + grasp_z_m], dtype=np.float64)
    return p_grasp, rse_final_err_mm, tcp_gt_xy_mm, rgb_yaw_final, yaw_ok


def run_trial_core(
    mode: str,
    method: str,
    rot_deg: float,
    seed: int,
    backend: TrackedSimBackend,
    sensor: SimGemini2Sensor,
    R_est: np.ndarray,
    t_est: np.ndarray,
    tr_init_mm: float,
    gt_pos: np.ndarray,
    target_nan: bool,
    grasp_z_m: float = 0.030,
) -> dict[str, Any]:
    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    K = SIM_MUJOCO_K.copy()
    gamma = 0.85

    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)
    calibrator = OnlineHandEyeCalibrator(R_est, t_est, table_z_m=backend.table_z_m, enable_gates=True)

    rse_true = HoverRSECalibration.from_handeye(gt_R, gt_t, K, hover_z_m=0.080)
    R_rel_cam = gt_R.T @ R_est
    inplane_rad = math.atan2(float(R_rel_cam[1, 0]), float(R_rel_cam[0, 0]))
    Rz_stale = np.array([[math.cos(inplane_rad), -math.sin(inplane_rad)], [math.sin(inplane_rad), math.cos(inplane_rad)]])
    rse_stale = HoverRSECalibration(
        hover_z_m=0.080, uv_ref=rse_true.uv_ref.copy(),
        J_flange_px_per_m=rse_true.J_flange_px_per_m @ Rz_stale.T,
        calibrated_measured=True, source="stale_nominal",
    )
    ctrl_mismatch_before = compute_jacobian_rot_mismatch_deg(rse_stale.J_flange_px_per_m, rse_true.J_flange_px_per_m)

    backend.grip_open(70.0)
    scan_q = DEFAULT_SCAN_Q_DEG.copy()
    q2 = scan_q + np.array([0.0, +4.0, -4.0, 0.0, +8.0, 0.0], dtype=np.float64)

    backend.movej(scan_q, T=0.55, grip_mm=70.0)
    if target_nan:
        m1, obs1, f1 = capture_target_nan_measurement(backend, sensor, perception, calibrator, "v1")
    else:
        m1, obs1, f1 = _capture_view_measurement(backend, sensor, perception, calibrator, n_frames=1, tag="v1")
    calibrator.add_measurement(m1)

    backend.movej(q2, T=0.55, grip_mm=70.0)
    if target_nan:
        m2, obs2, f2 = capture_target_nan_measurement(backend, sensor, perception, calibrator, "v2")
    else:
        m2, obs2, f2 = _capture_view_measurement(backend, sensor, perception, calibrator, n_frames=1, tag="v2")
    calibrator.add_measurement(m2)

    e_cons_px, e_cons_mm, _ = calibrator.check_static_consistency(m1, m2)
    cov_ok = bool((obs1 is not None and obs1.valid and obs1.depth_coverage >= 0.20) or (obs2 is not None and obs2.valid and obs2.depth_coverage >= 0.20))

    # 决定执行路径
    if mode == "causal_chain":
        if (e_cons_px >= 0.0) and (e_cons_px < 4.5) and cov_ok and (e_cons_mm < 0.0 or e_cons_mm < 30.0):
            path_selected = "Path_A_FastTrack"
        elif e_cons_px >= 60.0:
            path_selected = "Path_C_GlobalRecovery"
        else:
            path_selected = "Path_B_HoverRSE"
        do_path_c = (path_selected == "Path_C_GlobalRecovery")
        do_dyn_j = do_path_c
        exc_offsets = SYM4_OFFSETS
    else:
        path_selected = method
        do_path_c = method in ("GlobalPM_NoDynJ", "Ours_PathC_DynRSE", "PathC_Asym3v_DynRSE", "Ours_PathC_Sym4v_DynRSE")
        do_dyn_j = method in ("Ours_PathC_DynRSE", "PathC_Asym3v_DynRSE", "Ours_PathC_Sym4v_DynRSE")
        exc_offsets = ASYM3_OFFSETS if method == "PathC_Asym3v_DynRSE" else SYM4_OFFSETS

    accepted_global = False
    rse_calib_use = rse_stale

    if do_path_c:
        for idx, dq in enumerate(exc_offsets):
            qc = scan_q + dq
            if backend.path_safe(backend.joints_deg(), qc, allow_target=False):
                backend.movej(qc, T=0.55, grip_mm=70.0)
                if target_nan:
                    mk, _, _ = capture_target_nan_measurement(backend, sensor, perception, calibrator, f"vc{idx}")
                else:
                    mk, _, _ = _capture_view_measurement(backend, sensor, perception, calibrator, n_frames=1, tag=f"vc{idx}")
                if mk is not None:
                    calibrator.add_measurement(mk)
        solve_res = calibrator.solve(optimize_extrinsics=True)
        accepted_global = bool(solve_res.accepted_update)
        backend.R_cam2flange = calibrator.R_cur.copy()
        backend.t_cam2flange = calibrator.t_cur.copy()
        p_init = solve_res.p_obj_base.copy()
        if do_dyn_j and accepted_global:
            try:
                rse_calib_use = HoverRSECalibration.from_handeye(calibrator.R_cur, calibrator.t_cur, K, hover_z_m=0.080)
            except ValueError:
                rse_calib_use = rse_stale
    else:
        p_init, _ = calibrator.estimate_target_with_current_extrinsics()

    rot_after_deg = so3_log_angle_deg(calibrator.R_cur, gt_R)
    trans_after_mm = float(np.linalg.norm(calibrator.t_cur - gt_t) * 1000.0)
    ctrl_mismatch_after = compute_jacobian_rot_mismatch_deg(rse_calib_use.J_flange_px_per_m, rse_true.J_flange_px_per_m)

    # 理论平衡点偏移（分解总偏移 vs 纯旋转分量）
    eq_shift_mm = float(np.linalg.norm(rse_true.J_inv_m_per_px @ (rse_calib_use.uv_ref - rse_true.uv_ref)) * 1000.0)
    try:
        rse_rot_only = HoverRSECalibration.from_handeye(calibrator.R_cur, gt_t, K, hover_z_m=0.080)
        eq_shift_rot_only_mm = float(np.linalg.norm(rse_true.J_inv_m_per_px @ (rse_rot_only.uv_ref - rse_true.uv_ref)) * 1000.0)
    except ValueError:
        eq_shift_rot_only_mm = -1.0

    rse_final_err_mm = -1.0
    rgb_yaw_final = 0.0
    yaw_ok = False
    if path_selected == "Path_A_FastTrack":
        p_grasp = np.array([float(np.clip(p_init[0], 0.19, 0.38)), float(np.clip(p_init[1], -0.13, 0.13)), backend.table_z_m + grasp_z_m])
        tcp_gt_xy_mm = float(np.linalg.norm(p_grasp[:2] - gt_pos[:2]) * 1000.0)
        if obs2 is not None and obs2.valid:
            f2.T_cam2base = calibrator.fk_camera_est(m2.T_flange2base)
            o2 = perception.assess_single(f2)
            if o2.valid:
                b = estimator.update(o2, f2)
                if b.yaw_valid:
                    rgb_yaw_final = b.yaw_rad
                    yaw_ok = True
    else:
        p_grasp, rse_final_err_mm, tcp_gt_xy_mm, rgb_yaw_final, yaw_ok = run_hover_rse_loop(
            backend, sensor, calibrator, rse_calib_use, p_init, gt_pos,
            target_nan=target_nan, gamma=gamma, grasp_z_m=grasp_z_m,
        )

    belief = TargetBelief(
        mean_xyz=p_grasp, cov_xyz=np.diag([0.004 ** 2, 0.004 ** 2, 0.005 ** 2]),
        n_views=len(calibrator.measurements), last_quality=0.9, last_occlusion=0.0,
    )
    if yaw_ok and mode != "tight_sphere":
        belief.yaw_cos2 = math.cos(2.0 * rgb_yaw_final)
        belief.yaw_sin2 = math.sin(2.0 * rgb_yaw_final)
        belief.yaw_valid = True

    executor = DiscreteGatedExecutor(backend, perception, enable_gate_check=False, enable_yaw_align=(mode != "tight_sphere"))
    ok, raw_mode, _ = executor.execute_grasp(belief, estimator, sensor)
    backend.go_zero()
    return {
        "mode": mode,
        "method": method,
        "rot_init_deg": float(rot_deg),
        "trans_init_mm": round(float(tr_init_mm), 2),
        "seed": int(seed),
        "e_cons_px": round(float(e_cons_px), 2),
        "e_cons_mm": round(float(e_cons_mm), 2),
        "path_selected": path_selected,
        "accepted_global": accepted_global,
        "rot_after_deg": round(float(rot_after_deg), 2),
        "trans_after_mm": round(float(trans_after_mm), 2),
        "ctrl_mismatch_before_deg": round(float(ctrl_mismatch_before), 2),
        "ctrl_mismatch_after_deg": round(float(ctrl_mismatch_after), 2),
        "kappa_before": round(theoretical_kappa(gamma, ctrl_mismatch_before), 3),
        "kappa_after": round(theoretical_kappa(gamma, ctrl_mismatch_after), 3),
        "eq_shift_mm": round(float(eq_shift_mm), 2),
        "eq_shift_rot_only_mm": round(float(eq_shift_rot_only_mm), 2),
        "rse_final_err_mm": round(float(rse_final_err_mm), 2),
        "tcp_gt_xy_mm": round(float(tcp_gt_xy_mm), 2),
        "success": bool(ok),
        "failure_mode": "ok" if ok else str(raw_mode),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["causal_chain", "joint_duck", "tight_sphere"], required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=10)
    ap.add_argument("--robots-dir", default=r"D:\杂七杂八\奥校研究院机械臂urdf\piper_mujoco\piper_rl\robots\piper")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    robots_dir = Path(args.robots_dir)

    if args.mode == "tight_sphere":
        xml_path = build_tight_sphere_scene(robots_dir, out_path.parent / f"scene_sphere_{args.seed_start}_{args.seed_end}.xml", radius_m=0.028)
        angles = [90.0, 110.0, 130.0, 150.0, 170.0]
        methods = ["Direct_StaticRSE", "GlobalPM_NoDynJ", "PathC_Asym3v_DynRSE", "Ours_PathC_Sym4v_DynRSE"]
        target_nan = True
        grasp_z_m = 0.028
    elif args.mode == "joint_duck":
        xml_path = build_textured_table_scene(robots_dir, out_path.parent / f"scene_jduck_{args.seed_start}_{args.seed_end}.xml")
        angles = [90.0, 110.0, 130.0, 150.0, 170.0]
        methods = ["Direct_StaticRSE", "GlobalPM_NoDynJ", "Ours_PathC_DynRSE"]
        target_nan = True
        grasp_z_m = 0.030
    else:
        xml_path = build_textured_table_scene(robots_dir, out_path.parent / f"scene_chain2_{args.seed_start}_{args.seed_end}.xml")
        angles = [0.0, 6.0, 15.0, 30.0, 60.0, 90.0, 110.0, 130.0, 150.0, 170.0]
        methods = ["Ours_Blind"]
        target_nan = False
        grasp_z_m = 0.030

    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)
    sensor.K = SIM_MUJOCO_K.copy()

    t0 = time.perf_counter()
    n_total = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for rot_deg in angles:
            for seed in range(args.seed_start, args.seed_end):
                rng = np.random.default_rng(302700 + int(rot_deg) * 1000 + seed * 43)
                obj_xyz, yaw_deg = sample_target_pose(rng)
                if args.mode == "tight_sphere":
                    obj_xyz = np.array([obj_xyz[0], obj_xyz[1], 0.028], dtype=np.float64)
                R_est, t_est, tr_init_mm = sample_ladder_extrinsic(rng, rot_deg)

                for m in methods:
                    backend.reset_scene(obj_xyz, yaw_deg=yaw_deg, obstacles=[])
                    backend.R_cam2flange = R_est.copy()
                    backend.t_cam2flange = t_est.copy()
                    backend.reset_travel_metrics()
                    sensor.reset_rng(seed=seed * 59 + int(rot_deg), noise_scale=1.0)
                    gt_pos, _ = backend.duck_gt_pose()

                    rec = run_trial_core(
                        mode=args.mode, method=m, rot_deg=rot_deg, seed=seed,
                        backend=backend, sensor=sensor, R_est=R_est, t_est=t_est,
                        tr_init_mm=tr_init_mm, gt_pos=gt_pos,
                        target_nan=target_nan, grasp_z_m=grasp_z_m,
                    )
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_total += 1
            print(f"[{args.mode} s={args.seed_start}..{args.seed_end} | rot={rot_deg:5.1f}° | t={time.perf_counter()-t0:5.1f}s] total={n_total}", flush=True)


if __name__ == "__main__":
    main()

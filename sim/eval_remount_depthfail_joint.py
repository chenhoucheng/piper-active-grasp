#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导师核心建议实验 2：严重物理重装 (90°–170°) + 100% 目标深度全盲联合压测（150 局 CRN 配对）。

核心物理场景：
  - 目标物体深度 100% 为 NaN（模拟透明玻璃球 / 强反光目标，无法从目标自身深度做三维定位）；
  - 静态桌面背景深度保持有效（真实桌面场景）；
  - 相机发生 90° / 110° / 130° / 150° / 170° 严重物理重装 + 18 mm 偏心。

严格 CRN 配对对比三种策略（5 角度 × N=10 种子 × 3 方法 = 150 局）：
  1. Direct_StaticRSE    : 检测到目标深度失效后直接跳入纯 RGB RSE（不做全局外参恢复）-> 必然发散！
  2. GlobalPM_NoDynJ     : 先用背景深度经 Path C 恢复外参，但不重投影 (u_ref, J_hover) -> 仍必然发散！
  3. Ours_PathC_DynRSE   : 先用背景深度经 Path C 恢复外参，再解析重投影 (u_ref, J_hover) 重置 Δφ≈0°，
                           使完全无目标深度的纯 RGB Hover RSE 重新恢复收敛并成功抓取！
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.estimator import BaseFrameFusionEstimator
from core.executor import DiscreteGatedExecutor
from core.fsm import DEFAULT_SCAN_Q_DEG
from core.kinematics import TOOL_GRIP_M, build_vertical_flange_R
from core.online_calib import (
    OnlineHandEyeCalibrator,
    ViewMeasurement,
    extract_static_orb_features,
    so3_log_angle_deg,
)
from core.perception import ObsQualityEstimator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from core.types import RGBDFrame, TargetBelief
from sim.eval_causal_chain_sweep import compute_jacobian_rot_mismatch_deg, sample_ladder_extrinsic
from sim.eval_online_calib import TrackedSimBackend, build_textured_table_scene, sample_target_pose
from sim.sim_backend import (
    REAL_GEMINI2_K,
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SimGemini2Sensor,
)


def mask_out_target_depth(fr: RGBDFrame) -> RGBDFrame:
    """将目标黄色掩码（膨胀 7px）内的深度 100% 置为 NaN，仅保留静态背景深度（模拟透明物体置于实体桌面）。"""
    hsv = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([14, 70, 50], dtype=np.uint8), np.array([42, 255, 255], dtype=np.uint8))
    mask = cv2.dilate(mask, np.ones((15, 15), dtype=np.uint8), iterations=1)
    depth_masked = fr.depth_m.copy()
    depth_masked[mask > 0] = np.nan
    return RGBDFrame(
        bgr=fr.bgr,
        depth_m=depth_masked,
        K=fr.K,
        q_deg=fr.q_deg,
        T_cam2base=fr.T_cam2base,
        timestamp=fr.timestamp,
    )


def capture_target_nan_measurement(
    backend: TrackedSimBackend,
    sensor: SimGemini2Sensor,
    perception: ObsQualityEstimator,
    calibrator: OnlineHandEyeCalibrator,
    tag: str,
) -> tuple[ViewMeasurement, Any, RGBDFrame]:
    q_now = backend.joints_deg()
    T_f = backend.fk_flange_pose(q_now)
    T_cam_est = calibrator.fk_camera_est(T_f)
    fr_raw = sensor.capture(q_now, T_cam_est)
    fr = mask_out_target_depth(fr_raw)  # 目标深度 100% NaN，背景深度保留
    obs = perception.assess_single(fr)
    gray = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2GRAY)
    kp_uv, kp_desc, kp_p3d = extract_static_orb_features(fr.bgr, fr.depth_m, fr.K, max_features=350)
    uv_obs = obs.uv_center if (obs.valid and hasattr(obs, "uv_center") and obs.uv_center is not None) else None
    if uv_obs is None:
        # 从 RGB 掩码直接提取纯 RGB 质心（无目标深度）
        hsv = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, np.array([14, 70, 50], dtype=np.uint8), np.array([42, 255, 255], dtype=np.uint8))
        ys, xs = np.where(m > 0)
        uv_obs = np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64) if len(xs) > 40 else np.array([320.0, 240.0])
    meas = ViewMeasurement(
        T_flange2base=T_f,
        K=fr.K,
        uv_obs=uv_obs,
        p_cam_obs=None,       # 目标深度 100% 缺失！
        depth_valid=False,    # 显式标记目标深度完全无效！
        quality=0.2,
        tag=tag,
        gray=gray,
        depth_map=fr.depth_m, # 仅背景具有有效深度
        kp_uv=kp_uv,
        kp_desc=kp_desc,
        kp_p3d_cam=kp_p3d,
    )
    return meas, obs, fr


def run_joint_trial(
    method: str,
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

    backend.grip_open(70.0)
    scan_q = DEFAULT_SCAN_Q_DEG.copy()
    q2 = scan_q + np.array([0.0, +4.0, -4.0, 0.0, +8.0, 0.0], dtype=np.float64)

    backend.movej(scan_q, T=0.60, grip_mm=70.0)
    meas1, _, _ = capture_target_nan_measurement(backend, sensor, perception, calibrator, "v1")
    calibrator.add_measurement(meas1)

    backend.movej(q2, T=0.60, grip_mm=70.0)
    meas2, _, _ = capture_target_nan_measurement(backend, sensor, perception, calibrator, "v2")
    calibrator.add_measurement(meas2)

    e_cons_px, e_cons_mm, _ = calibrator.check_static_consistency(meas1, meas2)

    accepted_global = False
    rse_calib_use = rse_stale

    if method in ("GlobalPM_NoDynJ", "Ours_PathC_DynRSE"):
        tri_offsets = [
            np.array([0.0, 0.0, 0.0, +14.0, -9.0, +16.0], dtype=np.float64),
            np.array([0.0, 0.0, 0.0, -14.0, +9.0, -16.0], dtype=np.float64),
            np.array([+9.0, -3.0, +3.0, 0.0, -11.0, +12.0], dtype=np.float64),
        ]
        for idx, dq in enumerate(tri_offsets):
            qc = scan_q + dq
            if backend.path_safe(backend.joints_deg(), qc, allow_target=False):
                backend.movej(qc, T=0.60, grip_mm=70.0)
                mk, _, _ = capture_target_nan_measurement(backend, sensor, perception, calibrator, f"vc{idx}")
                calibrator.add_measurement(mk)
        solve_res = calibrator.solve(optimize_extrinsics=True)
        accepted_global = bool(solve_res.accepted_update)
        backend.R_cam2flange = calibrator.R_cur.copy()
        backend.t_cam2flange = calibrator.t_cur.copy()
        # 目标 100% 无深度，仅由恢复后的外参对纯 RGB 射线反投影至桌面平面得到悬停初值！
        p_init = solve_res.p_obj_base.copy()
        if method == "Ours_PathC_DynRSE" and accepted_global:
            try:
                rse_calib_use = HoverRSECalibration.from_handeye(
                    calibrator.R_cur, calibrator.t_cur, REAL_GEMINI2_K, hover_z_m=0.080
                )
            except ValueError:
                rse_calib_use = rse_stale
    else:
        # Direct_StaticRSE: 直接用未恢复的旧外参纯 RGB 射线反投影至桌面，进入静态 RSE
        p_init, _ = calibrator.estimate_target_with_current_extrinsics()

    rot_after_deg = so3_log_angle_deg(calibrator.R_cur, gt_R)
    ctrl_mismatch_after = compute_jacobian_rot_mismatch_deg(rse_calib_use.J_flange_px_per_m, rse_true.J_flange_px_per_m)

    # 零目标深度纯 RGB Hover RSE 闭环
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
    hover_z_grip = backend.table_z_m + 0.030 + rse_calib_use.hover_z_m
    R_vert = build_vertical_flange_R(0.0)
    rse_final_err_mm = -1.0
    rgb_yaw_final = 0.0
    yaw_ok = False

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
        fr_rse = mask_out_target_depth(sensor.capture(q_now, calibrator.fk_camera_est(T_f)))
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
        "method": method,
        "seed": seed,
        "target_depth_cov": 0.0,
        "e_cons_px": round(float(e_cons_px), 2),
        "accepted_global": accepted_global,
        "rot_after_deg": round(float(rot_after_deg), 2),
        "ctrl_mismatch_before_deg": round(float(ctrl_mismatch_before), 2),
        "ctrl_mismatch_after_deg": round(float(ctrl_mismatch_after), 2),
        "rse_final_err_mm": round(float(rse_final_err_mm), 2),
        "hover_gt_err_mm": round(float(hover_gt_err_mm), 2),
        "success": bool(ok),
        "failure_mode": "ok" if ok else str(raw_mode),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "results" / "paper_eval_n20" / "remount_depthfail_joint.jsonl"))
    args = ap.parse_args()

    robots_dir = Path(r"D:\杂七杂八\奥校研究院机械臂urdf\piper_mujoco\piper_rl\robots\piper")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path = build_textured_table_scene(robots_dir, out_path.parent / f"scene_joint_{args.seed_start}_{args.seed_end}.xml")

    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)

    angles = [90.0, 110.0, 130.0, 150.0, 170.0]
    methods = ["Direct_StaticRSE", "GlobalPM_NoDynJ", "Ours_PathC_DynRSE"]
    t0 = time.perf_counter()
    rows = []
    with out_path.open("w", encoding="utf-8") as fout:
        for rot_deg in angles:
            sub = []
            for seed in range(args.seed_start, args.seed_end):
                rng = np.random.default_rng(202800 + int(rot_deg) * 1000 + seed * 43)
                duck_xyz, yaw_deg = sample_target_pose(rng)
                R_est, t_est = sample_ladder_extrinsic(rng, rot_deg)
                for m in methods:
                    backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
                    backend.R_cam2flange = R_est.copy()
                    backend.t_cam2flange = t_est.copy()
                    backend.reset_travel_metrics()
                    sensor.reset_rng(seed=seed * 61 + int(rot_deg), noise_scale=1.0)
                    gt_pos, _ = backend.duck_gt_pose()

                    rec = run_joint_trial(m, rot_deg, seed, backend, sensor, R_est, t_est, gt_pos)
                    sub.append(rec)
                    rows.append(rec)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()

            parts = []
            for m in methods:
                ms = [r for r in sub if r["method"] == m]
                sr = 100.0 * sum(r["success"] for r in ms) / len(ms)
                ma = float(np.median([r["ctrl_mismatch_after_deg"] for r in ms]))
                parts.append(f"{m}={sr:5.1f}%(dphi={ma:4.1f}°)")
            print(f"[TargetNaN+rot={rot_deg:5.1f}° | t={time.perf_counter()-t0:5.1f}s] " + " | ".join(parts), flush=True)

    print(f"Done {len(rows)} trials in {time.perf_counter()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()

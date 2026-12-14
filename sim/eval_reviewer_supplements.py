#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三项审稿人补充轻量化验证脚本（100% 同源 SIM_MUJOCO_K 与 CRN 配对）：
  1) --task mid_boundary : 在 38° (~50 px) 与 52° (~68 px) 补点配对 Direct_PathB vs PathC_to_B (K_max=4)
  2) --task sn_ablation  : 紧间隙 Ø56 mm 球体 (90°-170° + 目标 100% NaN) 配对消融 With_SN vs Without_SN，
                           额外记录沿相机光轴方向的平移漂移 |r_cz^T dt| 与横向平移误差
  3) --task dlt_diag     : 纯 3 帧观测诊断 (0°-130°)，对比同一静态 ROI 下的：
                           (a) S_3D 跨帧反投影误差 e_3D_px
                           (b) 两帧自拟合 DLT 重投影误差 e_dlt_2v_px
                           (c) 独立第 3 帧留出 DLT 重投影误差 e_dlt_holdout_px
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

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
    CalibSolveResult,
    OnlineHandEyeCalibrator,
    _solve_lm_box,
    invert_T,
    match_pair_hybrid,
    project_point,
    so3_exp,
    so3_log_angle_deg,
    triangulate_point_dlt,
)
from core.perception import ObsQualityEstimator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from core.types import TargetBelief
from sim.eval_online_calib import TrackedSimBackend, build_textured_table_scene, sample_target_pose
from sim.eval_position_accuracy_suite import (
    SYM4_OFFSETS,
    build_tight_sphere_scene,
    capture_target_nan_measurement,
    compute_jacobian_rot_mismatch_deg,
    run_hover_rse_loop,
    sample_ladder_extrinsic,
)
from sim.sim_backend import (
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SIM_MUJOCO_K,
    SimGemini2Sensor,
)


class NoSNCalibrator(OnlineHandEyeCalibrator):
    """与 OnlineHandEyeCalibrator 100% 相同，仅关闭 Path C 精修中的 S(N) = sqrt(max(N/18, 1)) 平移先验缩放。"""

    def _solve_catastrophic_large_angle(self, rms_before: float, d3_before: float) -> CalibSolveResult | None:
        coarse = self._solve_global_axxb_coarse()
        if coarse is None:
            return None
        R_coarse, t_coarse, n_pairs = coarse
        R_init_bak = self.R_init.copy()
        t_init_bak = self.t_init.copy()
        dt_c = t_coarse - t_init_bak
        if float(np.linalg.norm(dt_c)) > 0.032:
            t_start = t_init_bak + dt_c * (0.032 / float(np.linalg.norm(dt_c)))
        else:
            t_start = t_coarse.copy()
        self.R_init = R_coarse.copy()
        self.t_init = t_init_bak.copy()
        try:
            max_rot_ref = math.radians(25.0)
            max_tr_ref = 0.035
            lb = np.array([-max_rot_ref] * 3 + [-max_tr_ref] * 3, dtype=np.float64)
            ub = np.array([+max_rot_ref] * 3 + [+max_tr_ref] * 3, dtype=np.float64)
            x0_ref = np.clip(np.concatenate([np.zeros(3), t_start - t_init_bak]), lb + 1e-5, ub - 1e-5)
            # 消融点：关闭 S(N) 缩放，令 tr_prior_scale = 1.0（保留相同基础先验 sigma_t = 22 mm）
            L_weak = np.diag([1.0 / math.radians(30.0)] * 3 + [1.0 / 0.022] * 3)
            d_xi_ref, jac_xi, _ = _solve_lm_box(
                lambda x: self._profiled_extrinsic_residuals(x, L_weak),
                x0=x0_ref,
                lb=lb,
                ub=ub,
                huber_delta=2.5,
                max_iter=60,
            )
            rms_after, d3_after = self._eval_track_errors(d_xi_ref)
            R_cand = R_coarse @ so3_exp(d_xi_ref[:3])
            t_cand = t_init_bak + d_xi_ref[3:6]
        finally:
            self.R_init = R_init_bak
            self.t_init = t_init_bak

        d_rot_total = so3_log_angle_deg(R_init_bak, R_cand)
        d_tr_total_mm = float(np.linalg.norm(t_cand - t_init_bak) * 1000.0)
        max_rot_span = max(
            (so3_log_angle_deg(self.measurements[i].T_flange2base[:3, :3], self.measurements[j].T_flange2base[:3, :3])
             for i in range(len(self.measurements)) for j in range(i + 1, len(self.measurements))),
            default=0.0,
        )
        accepted = (
            max_rot_span >= 10.0
            and rms_after < 10.0
            and (d3_after < 0.0 or d3_after < 28.0)
            and rms_after <= 0.25 * rms_before
            and d_rot_total <= 178.0
            and d_tr_total_mm <= 42.0
        )
        if not accepted:
            return None
        self.R_cur = R_cand.copy()
        self.t_cur = t_cand.copy()
        H_xi_post = jac_xi.T @ jac_xi + 1e-6 * np.eye(6, dtype=np.float64)
        H_xi_post = 0.5 * (H_xi_post + H_xi_post.T)
        p_obj, xy_std = self.estimate_target_with_current_extrinsics()
        self.last_p_obj = p_obj
        return CalibSolveResult(
            R_cam2flange=R_cand.copy(),
            t_cam2flange=t_cand.copy(),
            p_obj_base=p_obj,
            reproj_rms_px=rms_after,
            pos3d_rms_mm=d3_after,
            delta_rot_deg=d_rot_total,
            delta_trans_mm=d_tr_total_mm,
            info_H_xi=H_xi_post,
            obj_xy_std_m=xy_std,
            n_static_tracks=len(self.tracks),
            converged=True,
            accepted_update=True,
            reject_reason=f"no_sn_global_recovery(pairs={n_pairs})",
        )


def run_mid_boundary(robots_dir: Path, out_dir: Path, seed_start: int, seed_end: int) -> list[dict]:
    """补测 1：38° (~50 px) 与 52° (~68 px) 配对边界测试（与 Micro-B 100% 同源）。"""
    xml_path = build_textured_table_scene(robots_dir, out_dir / f"scene_midb_{seed_start}_{seed_end}.xml")
    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)
    sensor.K = SIM_MUJOCO_K.copy()
    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    K = SIM_MUJOCO_K.copy()
    rse_true = HoverRSECalibration.from_handeye(gt_R, gt_t, K, hover_z_m=0.080)
    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)
    R_vert = build_vertical_flange_R(0.0)
    hover_z_grip = backend.table_z_m + 0.030 + 0.080

    rows = []
    for rot_deg in (38.0, 52.0):
        for seed in range(seed_start, seed_end):
            rng = np.random.default_rng(302700 + int(rot_deg) * 1000 + seed * 43)
            duck_xyz, yaw_deg = sample_target_pose(rng)
            R_est, t_est, _ = sample_ladder_extrinsic(rng, rot_deg)
            R_rel_cam = gt_R.T @ R_est
            inplane_rad = math.atan2(float(R_rel_cam[1, 0]), float(R_rel_cam[0, 0]))
            Rz_stale = np.array([[math.cos(inplane_rad), -math.sin(inplane_rad)], [math.sin(inplane_rad), math.cos(inplane_rad)]])
            rse_stale = HoverRSECalibration(
                hover_z_m=0.080, uv_ref=rse_true.uv_ref.copy(),
                J_flange_px_per_m=rse_true.J_flange_px_per_m @ Rz_stale.T,
                calibrated_measured=True, source="stale",
            )

            for policy in ("Direct_PathB", "PathC_to_B"):
                backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
                backend.R_cam2flange = R_est.copy(); backend.t_cam2flange = t_est.copy()
                backend.reset_travel_metrics()
                sensor.reset_rng(seed=seed * 59 + int(rot_deg), noise_scale=1.0)
                gt_pos, _ = backend.duck_gt_pose()
                cal = OnlineHandEyeCalibrator(R_est, t_est, table_z_m=backend.table_z_m, enable_gates=True)
                scan_q = DEFAULT_SCAN_Q_DEG.copy()
                q2 = scan_q + np.array([0.0, 4.0, -4.0, 0.0, 8.0, 0.0])

                backend.movej(scan_q, T=0.50, grip_mm=70.0)
                m1, _, _ = _capture_view_measurement(backend, sensor, perception, cal, n_frames=1, tag="v1")
                cal.add_measurement(m1)
                backend.movej(q2, T=0.50, grip_mm=70.0)
                m2, _, _ = _capture_view_measurement(backend, sensor, perception, cal, n_frames=1, tag="v2")
                cal.add_measurement(m2)
                e_px, _, _ = cal.check_static_consistency(m1, m2)

                accepted = False
                rse_use = rse_stale
                if policy == "PathC_to_B":
                    for idx, dq in enumerate(SYM4_OFFSETS):
                        qc = scan_q + dq
                        if backend.path_safe(backend.joints_deg(), qc, allow_target=False):
                            backend.movej(qc, T=0.50, grip_mm=70.0)
                            mk, _, _ = _capture_view_measurement(backend, sensor, perception, cal, n_frames=1, tag=f"vc{idx}")
                            if mk is not None:
                                cal.add_measurement(mk)
                    rms_b, d3_b = cal._eval_track_errors(cal._current_d_xi())
                    cat = cal._solve_catastrophic_large_angle(rms_b, d3_b)
                    if cat is not None and cat.accepted_update:
                        accepted = True
                        backend.R_cam2flange = cal.R_cur.copy(); backend.t_cam2flange = cal.t_cur.copy()
                        p_init = cat.p_obj_base.copy()
                        try:
                            rse_use = HoverRSECalibration.from_handeye(cal.R_cur, cal.t_cur, K, hover_z_m=0.080)
                        except ValueError:
                            rse_use = rse_stale
                    else:
                        p_init, _ = cal.estimate_target_with_current_extrinsics()
                else:
                    p_init, _ = cal.estimate_target_with_current_extrinsics()

                rse = SelfRefRSEEstimator(rse_calib=rse_use, pos_tol_mm=1.8, px_tol=5.0, gain=0.85, max_step_m=0.032, max_search_radius_px=300.0)
                hover_xy = np.clip(p_init[:2].copy(), [0.19, -0.13], [0.38, 0.13])
                rse_err = -1.0; conv = False; rgb_yaw = 0.0; yaw_ok = False
                tcp_err = float(np.linalg.norm(hover_xy - gt_pos[:2]) * 1000.0)
                for _ in range(4):
                    flange_xyz = np.array([float(np.clip(hover_xy[0], 0.17, 0.40)), float(np.clip(hover_xy[1], -0.15, 0.15)), hover_z_grip + TOOL_GRIP_M])
                    q_hov = backend.reachable_q(flange_xyz, R_vert, q_seed=backend.joints_deg(), j5_cap=72.0)
                    if q_hov is None:
                        break
                    backend.movej(q_hov, T=0.65, grip_mm=70.0)
                    q_now = backend.joints_deg()
                    T_f = backend.fk_flange_pose(q_now)
                    tcp_err = float(np.linalg.norm(T_f[:2, 3] - gt_pos[:2]) * 1000.0)
                    fr = sensor.capture(q_now, cal.fk_camera_est(T_f))
                    sr = rse.compute_step(fr.bgr, T_f[:3, :3])
                    if not sr.valid:
                        if sr.uv_det is not None:
                            duv = sr.uv_det - rse_use.uv_ref
                            df = rse_use.J_inv_m_per_px @ duv
                            sn = float(np.linalg.norm(df))
                            if sn > 1e-4:
                                df = df * (min(0.028, 0.7 * sn) / sn)
                                sb = T_f[:3, :3] @ np.array([df[0], df[1], 0.0])
                                hover_xy = hover_xy + sb[:2]
                                continue
                        break
                    rse_err = float(sr.err_mm)
                    ry, _ = rse.estimate_open_yaw_from_rgb(fr.bgr, T_f[:3, :3], uv_prior=sr.uv_det)
                    if ry is not None:
                        rgb_yaw = float(ry); yaw_ok = True
                    if sr.converged:
                        conv = True; break
                    hover_xy = hover_xy + sr.delta_base_xy_m

                p_grasp = np.array([hover_xy[0], hover_xy[1], backend.table_z_m + 0.030], dtype=np.float64)
                belief = TargetBelief(mean_xyz=p_grasp, cov_xyz=np.diag([0.004**2, 0.004**2, 0.005**2]), n_views=len(cal.measurements), last_quality=0.9, last_occlusion=0.0)
                if yaw_ok:
                    belief.yaw_cos2 = math.cos(2.0 * rgb_yaw); belief.yaw_sin2 = math.sin(2.0 * rgb_yaw); belief.yaw_valid = True
                ok, mode_fail, _ = DiscreteGatedExecutor(backend, perception, enable_gate_check=False, enable_yaw_align=True).execute_grasp(belief, estimator, sensor)
                backend.go_zero()
                rows.append({
                    "rot_init_deg": rot_deg, "seed": seed, "policy": policy,
                    "e_cons_px": round(float(e_px), 1), "accepted": accepted,
                    "rse_final_err_mm": round(float(rse_err), 2), "rse_converged": conv,
                    "tcp_gt_xy_mm": round(float(tcp_err), 2), "joint_l1_deg": round(float(backend.move_l1_deg), 1),
                    "success": bool(ok), "failure_mode": "ok" if ok else str(mode_fail),
                })
    return rows


def run_sn_ablation(robots_dir: Path, out_dir: Path, seed_start: int, seed_end: int) -> list[dict]:
    """补测 2：紧间隙 Ø56 mm 球体 (90°-170° + 目标 100% NaN) 配对消融 With_SN vs Without_SN。"""
    xml_path = build_tight_sphere_scene(robots_dir, out_dir / f"scene_sn_{seed_start}_{seed_end}.xml", radius_m=0.028)
    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)
    sensor.K = SIM_MUJOCO_K.copy()
    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    opt_axis_f = gt_R[:, 2] / np.linalg.norm(gt_R[:, 2])  # 真实相机光轴在法兰系下的单位方向
    K = SIM_MUJOCO_K.copy()
    rse_true = HoverRSECalibration.from_handeye(gt_R, gt_t, K, hover_z_m=0.080)
    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)

    rows = []
    for rot_deg in (90.0, 110.0, 130.0, 150.0, 170.0):
        for seed in range(seed_start, seed_end):
            rng = np.random.default_rng(302700 + int(rot_deg) * 1000 + seed * 43)
            obj_xyz, yaw_deg = sample_target_pose(rng)
            obj_xyz = np.array([obj_xyz[0], obj_xyz[1], 0.028], dtype=np.float64)
            R_est, t_est, tr_init_mm = sample_ladder_extrinsic(rng, rot_deg)
            R_rel_cam = gt_R.T @ R_est
            inplane_rad = math.atan2(float(R_rel_cam[1, 0]), float(R_rel_cam[0, 0]))
            Rz_stale = np.array([[math.cos(inplane_rad), -math.sin(inplane_rad)], [math.sin(inplane_rad), math.cos(inplane_rad)]])
            rse_stale = HoverRSECalibration(
                hover_z_m=0.080, uv_ref=rse_true.uv_ref.copy(),
                J_flange_px_per_m=rse_true.J_flange_px_per_m @ Rz_stale.T,
                calibrated_measured=True, source="stale",
            )

            for variant in ("With_SN", "Without_SN"):
                backend.reset_scene(obj_xyz, yaw_deg=yaw_deg, obstacles=[])
                backend.R_cam2flange = R_est.copy(); backend.t_cam2flange = t_est.copy()
                backend.reset_travel_metrics()
                sensor.reset_rng(seed=seed * 59 + int(rot_deg), noise_scale=1.0)
                gt_pos, _ = backend.duck_gt_pose()

                cal_cls = OnlineHandEyeCalibrator if variant == "With_SN" else NoSNCalibrator
                cal = cal_cls(R_est, t_est, table_z_m=backend.table_z_m, enable_gates=True)
                scan_q = DEFAULT_SCAN_Q_DEG.copy()
                q2 = scan_q + np.array([0.0, 4.0, -4.0, 0.0, 8.0, 0.0])

                backend.movej(scan_q, T=0.50, grip_mm=70.0)
                m1, _, _ = capture_target_nan_measurement(backend, sensor, perception, cal, "v1")
                if m1 is not None:
                    cal.add_measurement(m1)
                backend.movej(q2, T=0.50, grip_mm=70.0)
                m2, _, _ = capture_target_nan_measurement(backend, sensor, perception, cal, "v2")
                if m2 is not None:
                    cal.add_measurement(m2)
                for idx, dq in enumerate(SYM4_OFFSETS):
                    qc = scan_q + dq
                    if backend.path_safe(backend.joints_deg(), qc, allow_target=False):
                        backend.movej(qc, T=0.55, grip_mm=70.0)
                        mk, _, _ = capture_target_nan_measurement(backend, sensor, perception, cal, f"vc{idx}")
                        if mk is not None:
                            cal.add_measurement(mk)

                solve_res = cal.solve(optimize_extrinsics=True)
                accepted = bool(solve_res.accepted_update)
                backend.R_cam2flange = cal.R_cur.copy(); backend.t_cam2flange = cal.t_cur.copy()
                p_init = solve_res.p_obj_base.copy()
                rse_use = rse_stale
                if accepted:
                    try:
                        rse_use = HoverRSECalibration.from_handeye(cal.R_cur, cal.t_cur, K, hover_z_m=0.080)
                    except ValueError:
                        rse_use = rse_stale

                dt_vec = cal.t_cur - gt_t
                dt_total_mm = float(np.linalg.norm(dt_vec) * 1000.0)
                dt_opt_mm = float(abs(np.dot(dt_vec, opt_axis_f)) * 1000.0)
                dt_lat_mm = float(np.linalg.norm(dt_vec - np.dot(dt_vec, opt_axis_f) * opt_axis_f) * 1000.0)
                rot_after = so3_log_angle_deg(cal.R_cur, gt_R)
                eq_mm = float(np.linalg.norm(rse_true.J_inv_m_per_px @ (rse_use.uv_ref - rse_true.uv_ref)) * 1000.0)

                p_grasp, rse_err, tcp_err, _, _ = run_hover_rse_loop(
                    backend, sensor, cal, rse_use, p_init, gt_pos,
                    target_nan=True, gamma=0.85, grasp_z_m=0.028,
                )
                belief = TargetBelief(mean_xyz=p_grasp, cov_xyz=np.diag([0.004**2, 0.004**2, 0.005**2]), n_views=len(cal.measurements), last_quality=0.9, last_occlusion=0.0)
                ok, raw_mode, _ = DiscreteGatedExecutor(backend, perception, enable_gate_check=False, enable_yaw_align=False).execute_grasp(belief, estimator, sensor)
                backend.go_zero()
                rows.append({
                    "variant": variant, "rot_init_deg": rot_deg, "seed": seed,
                    "n_tracks": len(cal.tracks), "accepted": accepted,
                    "rot_after_deg": round(rot_after, 2),
                    "trans_after_mm": round(dt_total_mm, 2),
                    "trans_opt_axis_mm": round(dt_opt_mm, 2),
                    "trans_lateral_mm": round(dt_lat_mm, 2),
                    "eq_shift_mm": round(eq_mm, 2),
                    "rse_final_err_mm": round(float(rse_err), 2),
                    "tcp_gt_xy_mm": round(float(tcp_err), 2),
                    "success": bool(ok), "failure_mode": "ok" if ok else str(raw_mode),
                })
    return rows


def run_dlt_diag(robots_dir: Path, out_dir: Path) -> dict:
    """补测 3：纯 3 帧诊断（不跑物理抓取），对比 S_3D 跨帧重投影 vs. 2-view DLT vs. 独立第 3 帧留出 DLT。"""
    xml_path = build_textured_table_scene(robots_dir, out_dir / "scene_dlt_diag.xml")
    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)
    sensor.K = SIM_MUJOCO_K.copy()
    K = SIM_MUJOCO_K.copy()
    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)

    scan_q = DEFAULT_SCAN_Q_DEG.copy()
    q2 = scan_q + np.array([0.0, 4.0, -4.0, 0.0, 8.0, 0.0])
    q3 = scan_q + SYM4_OFFSETS[0]  # 独立留出第 3 帧

    summary = {}
    for rot_deg in (0.0, 6.0, 15.0, 30.0, 60.0, 90.0, 130.0):
        e3d_list, edlt2_list, edlt3_list = [], [], []
        for seed in range(10):
            rng = np.random.default_rng(509000 + int(rot_deg) * 100 + seed * 31)
            duck_xyz, yaw_deg = sample_target_pose(rng)
            R_est, t_est, _ = sample_ladder_extrinsic(rng, rot_deg)
            backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
            backend.R_cam2flange = R_est.copy(); backend.t_cam2flange = t_est.copy()
            sensor.reset_rng(seed=seed * 17 + int(rot_deg), noise_scale=1.0)
            cal = OnlineHandEyeCalibrator(R_est, t_est, table_z_m=backend.table_z_m, enable_gates=True)

            backend.movej(scan_q, T=0.45, grip_mm=70.0)
            m1, _, _ = _capture_view_measurement(backend, sensor, perception, cal, n_frames=1, tag="v1")
            backend.movej(q2, T=0.45, grip_mm=70.0)
            m2, _, _ = _capture_view_measurement(backend, sensor, perception, cal, n_frames=1, tag="v2")
            backend.movej(q3, T=0.45, grip_mm=70.0)
            m3, _, _ = _capture_view_measurement(backend, sensor, perception, cal, n_frames=1, tag="v3")
            if m1 is None or m2 is None or m3 is None:
                continue

            T1 = cal.fk_camera_est(m1.T_flange2base); T1_inv = invert_T(T1)
            T2 = cal.fk_camera_est(m2.T_flange2base); T2_inv = invert_T(T2)
            T3 = cal.fk_camera_est(m3.T_flange2base); T3_inv = invert_T(T3)

            pairs12 = match_pair_hybrid(m1, m2, max_matches=40)
            pairs13 = match_pair_hybrid(m1, m3, max_matches=40)

            uv_3d, uv_dlt2, uv_dlt3 = [], [], []
            for u1, u2, p1, p2 in pairs12:
                if p1 is not None and p2 is not None:
                    P1_b = T1[:3, :3] @ p1 + T1[:3, 3]
                    P2_b = T2[:3, :3] @ p2 + T2[:3, 3]
                    e12 = float(np.linalg.norm(project_point(K, T2_inv[:3, :3] @ P1_b + T2_inv[:3, 3]) - u2))
                    e21 = float(np.linalg.norm(project_point(K, T1_inv[:3, :3] @ P2_b + T1_inv[:3, 3]) - u1))
                    uv_3d.append(0.5 * (e12 + e21))
                P_tri = triangulate_point_dlt(K, [T1, T2], [u1, u2])
                if P_tri is not None:
                    e1 = float(np.linalg.norm(project_point(K, T1_inv[:3, :3] @ P_tri + T1_inv[:3, 3]) - u1))
                    e2 = float(np.linalg.norm(project_point(K, T2_inv[:3, :3] @ P_tri + T2_inv[:3, 3]) - u2))
                    uv_dlt2.append(0.5 * (e1 + e2))
                    # 在 pairs13 中寻找与 u1 匹配的同一物理点（<2.0 px），在独立第 3 帧留出验证
                    best_u3 = None; best_d = 2.0
                    for u1b, u3b, _, _ in pairs13:
                        d = float(np.linalg.norm(u1b - u1))
                        if d < best_d:
                            best_d = d; best_u3 = u3b
                    if best_u3 is not None:
                        e3 = float(np.linalg.norm(project_point(K, T3_inv[:3, :3] @ P_tri + T3_inv[:3, 3]) - best_u3))
                        uv_dlt3.append(e3)

            if uv_3d:
                e3d_list.append(float(np.median(uv_3d)))
            if uv_dlt2:
                edlt2_list.append(float(np.median(uv_dlt2)))
            if uv_dlt3:
                edlt3_list.append(float(np.median(uv_dlt3)))

        summary[str(int(rot_deg))] = {
            "n_seeds": len(e3d_list),
            "e_3d_px_med": round(float(np.median(e3d_list)), 2) if e3d_list else -1.0,
            "e_dlt_2v_px_med": round(float(np.median(edlt2_list)), 2) if edlt2_list else -1.0,
            "e_dlt_holdout_px_med": round(float(np.median(edlt3_list)), 2) if edlt3_list else -1.0,
            "n_holdout_seeds": len(edlt3_list),
        }
        print(f"[DLT diag rot={rot_deg:5.1f}°] {summary[str(int(rot_deg))]}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["mid_boundary", "sn_ablation", "dlt_diag"], required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=10)
    ap.add_argument("--robots-dir", default=r"/home/cq/piper_active_grasp_sim/robots/piper")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.task == "dlt_diag":
        res = run_dlt_diag(Path(args.robots_dir), out_path.parent)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"dlt_diag done in {time.perf_counter()-t0:.1f}s", flush=True)
    elif args.task == "mid_boundary":
        rows = run_mid_boundary(Path(args.robots_dir), out_path.parent, args.seed_start, args.seed_end)
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"mid_boundary ({args.seed_start}..{args.seed_end}) done {len(rows)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        rows = run_sn_ablation(Path(args.robots_dir), out_path.parent, args.seed_start, args.seed_end)
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"sn_ablation ({args.seed_start}..{args.seed_end}) done {len(rows)} rows in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

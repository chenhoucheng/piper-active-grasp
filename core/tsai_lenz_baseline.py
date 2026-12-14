#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""经典两阶段手眼标定基线：3D-3D SVD/RANSAC 相对相机位姿估计 + Tsai-Lenz (1989) 闭式 AX=XB 求解器。

用于论文消融对照（Classical Two-Stage Baseline）：
  1. 复用与 V2 相同的 KLT+ORB 静态背景匹配点对，先用 RANSAC + Umeyama SVD 估计相邻视角的相机相对变换 B_k；
  2. 计算对应的机械臂法兰相对变换 A_k = inv(T_f_i) @ T_f_j；
  3. 用 Tsai-Lenz (1989) 修改版 Rodrigues 线性方程求解旋转 R_c2f，再线性最小二乘求解平移 t_c2f；
  4. 无端到端重投影联合 BA、无 D-最优主动微旋激励、无四重安全更新门控。
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from .approach_planner import (
    ApproachCalibPlanner,
    _backend_flange_T,
    _capture_view_measurement,
)
from .estimator import BaseFrameFusionEstimator
from .executor import DiscreteGatedExecutor
from .fsm import BACKUP_SCAN_QS_DEG, DEFAULT_SCAN_Q_DEG, _finalize_failure_mode
from .online_calib import (
    OnlineHandEyeCalibrator,
    ViewMeasurement,
    make_T,
    match_pair_hybrid,
    so3_log_angle_deg,
)
from .perception import ObsQualityEstimator
from .types import GraspResult, RGBDFrame, RGBDSensor, RobotBackend, TargetBelief


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _rot_to_tsai_vec(R: np.ndarray) -> np.ndarray:
    """Tsai-Lenz 修改版 Rodrigues 向量：P = 2 * sin(theta/2) * axis。"""
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-7:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    nrm = float(np.linalg.norm(axis))
    if nrm < 1e-9:
        return np.zeros(3, dtype=np.float64)
    axis = axis / nrm
    return 2.0 * math.sin(0.5 * theta) * axis


def _tsai_vec_to_rot(P: np.ndarray) -> np.ndarray:
    """由 Tsai-Lenz 向量还原 3x3 旋转矩阵。"""
    p2 = float(np.dot(P, P))
    if p2 >= 4.0:
        P = P * (1.99 / math.sqrt(p2))
        p2 = float(np.dot(P, P))
    c = math.sqrt(max(4.0 - p2, 1e-12))
    return (1.0 - 0.5 * p2) * np.eye(3) + 0.5 * (np.outer(P, P) + c * _skew(P))


def estimate_rigid_transform_ransac(
    P1: np.ndarray,
    P2: np.ndarray,
    inlier_thresh_m: float = 0.015,
    n_iter: int = 80,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """估计从相机 1 到相机 2 的刚体变换 (R, t) 使 P2 ≈ R @ P1 + t（RANSAC + Kabsch/SVD）。"""
    n = len(P1)
    if n < 4:
        return None
    rng = np.random.default_rng(42)
    best_inl = None
    best_cnt = 0

    def _svd_fit(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ca = np.mean(A, axis=0)
        cb = np.mean(B, axis=0)
        H = (A - ca).T @ (B - cb)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        t = cb - R @ ca
        return R, t

    for _ in range(n_iter):
        idx = rng.choice(n, size=3, replace=False)
        R_c, t_c = _svd_fit(P1[idx], P2[idx])
        err = np.linalg.norm((P1 @ R_c.T + t_c) - P2, axis=1)
        inl = err < inlier_thresh_m
        cnt = int(np.count_nonzero(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl

    if best_inl is None or best_cnt < 4:
        return None
    R_fin, t_fin = _svd_fit(P1[best_inl], P2[best_inl])
    return R_fin, t_fin, best_cnt


def solve_tsai_lenz_ax_xb(
    A_list: list[np.ndarray],
    B_list: list[np.ndarray],
    R_init: np.ndarray,
    t_init: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """经典 Tsai-Lenz (1989) 线性 AX=XB 求解器，带合理幅值保护。"""
    if len(A_list) < 2:
        return R_init.copy(), t_init.copy(), False

    M_rows = []
    b_rows = []
    for A, B in zip(A_list, B_list):
        Pg = _rot_to_tsai_vec(A[:3, :3])
        Pc = _rot_to_tsai_vec(B[:3, :3])
        if np.linalg.norm(Pg) < 0.04 or np.linalg.norm(Pc) < 0.04:
            continue
        M_rows.append(_skew(Pg + Pc))
        b_rows.append(Pc - Pg)

    if len(M_rows) < 2:
        return R_init.copy(), t_init.copy(), False

    M = np.vstack(M_rows)
    b = np.concatenate(b_rows)
    try:
        P_prime, _, _, _ = np.linalg.lstsq(M, b, rcond=None)
    except np.linalg.LinAlgError:
        return R_init.copy(), t_init.copy(), False

    p_n2 = float(np.dot(P_prime, P_prime))
    P_cg = (2.0 * P_prime) / math.sqrt(1.0 + p_n2)
    R_x = _tsai_vec_to_rot(P_cg)

    # 求解平移: (R_A - I) t_x = R_x t_B - t_A
    C_rows = []
    d_rows = []
    for A, B in zip(A_list, B_list):
        C_rows.append(A[:3, :3] - np.eye(3))
        d_rows.append(R_x @ B[:3, 3] - A[:3, 3])
    C = np.vstack(C_rows)
    d = np.concatenate(d_rows)
    try:
        t_x, _, _, _ = np.linalg.lstsq(C, d, rcond=None)
    except np.linalg.LinAlgError:
        return R_init.copy(), t_init.copy(), False

    # 防止病态矩阵产生发散的米级离谱解
    if not (np.all(np.isfinite(R_x)) and np.all(np.isfinite(t_x))):
        return R_init.copy(), t_init.copy(), False
    if so3_log_angle_deg(R_x, R_init) > 25.0 or float(np.linalg.norm(t_x - t_init)) > 0.08:
        return R_init.copy(), t_init.copy(), False
    return R_x, t_x, True


def run_tsai_lenz_baseline(
    scenario: str,
    seed: int,
    backend: RobotBackend,
    sensor: RGBDSensor,
    R_init: np.ndarray,
    t_init: np.ndarray,
    gt_pos: np.ndarray | None = None,
    gt_yaw_deg: float | None = None,
    gt_R_c2f: np.ndarray | None = None,
    gt_t_c2f: np.ndarray | None = None,
    force_rgb_only: bool = False,
    n_calib_views: int = 4,
    frame_hook: Callable[[str, RGBDFrame], None] | None = None,
) -> GraspResult:
    """运行经典两阶段基线（3D-3D SVD 相对运动 -> Tsai-Lenz AX=XB -> 多视角融合抓取）。"""
    t0 = time.perf_counter()
    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)
    planner = ApproachCalibPlanner()
    calibrator = OnlineHandEyeCalibrator(
        R_cam2flange_init=R_init,
        t_cam2flange_init=t_init,
        table_z_m=backend.table_z_m,
    )

    calib_rot_before = so3_log_angle_deg(R_init, gt_R_c2f) if gt_R_c2f is not None else -1.0
    calib_tr_before = float(np.linalg.norm(t_init - gt_t_c2f) * 1000.0) if gt_t_c2f is not None else -1.0

    n_views = 0
    total_l1 = 0.0
    max_step = 0.0
    visited_dirs: list[np.ndarray] = []
    meas_list: list[ViewMeasurement] = []
    frames_list: list[RGBDFrame] = []

    def tracked_movej(q_target: np.ndarray, T: float = 0.70) -> None:
        nonlocal total_l1, max_step
        q_prev = backend.joints_deg()
        dq = np.abs(np.asarray(q_target, dtype=float) - q_prev)
        total_l1 += float(np.sum(dq))
        max_step = max(max_step, float(np.max(dq)))
        backend.movej(q_target, T=T, grip_mm=70.0)

    try:
        backend.grip_open(70.0)
        tracked_movej(DEFAULT_SCAN_Q_DEG, T=0.75)
        meas0, obs0, f0 = _capture_view_measurement(
            backend, sensor, perception, calibrator, n_frames=3,
            force_rgb_only=force_rgb_only, frame_hook=frame_hook, tag="tl_01_scan",
        )
        n_views += 1
        if meas0 is None:
            for idx, q_bk in enumerate(BACKUP_SCAN_QS_DEG, 1):
                if backend.path_safe(backend.joints_deg(), q_bk, allow_target=False):
                    tracked_movej(q_bk, T=0.75)
                    meas0, obs0, f0 = _capture_view_measurement(
                        backend, sensor, perception, calibrator, n_frames=3,
                        force_rgb_only=force_rgb_only, frame_hook=frame_hook, tag=f"tl_01_rec{idx}",
                    )
                    n_views += 1
                    if meas0 is not None:
                        break
        if meas0 is None:
            backend.go_zero()
            return GraspResult(
                success=False, failure_mode="detect_fail", method="TsaiLenz_AXB",
                scenario=scenario, seed=seed, n_views=n_views,
                cycle_time_s=round(time.perf_counter() - t0, 2),
            )

        calibrator.add_measurement(meas0)
        meas_list.append(meas0)
        frames_list.append(f0)
        p_est, _ = calibrator.estimate_target_with_current_extrinsics()
        T_cam0 = calibrator.fk_camera_est(meas0.T_flange2base)
        d0 = T_cam0[:3, 3] - p_est
        if np.linalg.norm(d0) > 1e-6:
            visited_dirs.append(d0 / np.linalg.norm(d0))

        # 采集多视角（采用常规靠近视角，无 D-optimal 主动微旋）
        for step_k in range(2, n_calib_views + 1):
            cand = planner.select_next_approach_view(
                mode="self_calib" if step_k >= 3 else "fast_track",
                step_idx=step_k,
                p_obj_est=p_est,
                calibrator=calibrator,
                backend=backend,
                K=f0.K,
                q_now=backend.joints_deg(),
                visited_cam_dirs=visited_dirs,
                include_depth_in_ig=False,
            )
            if cand is None:
                break
            tracked_movej(cand.q_deg, T=0.68)
            mk, _, fk = _capture_view_measurement(
                backend, sensor, perception, calibrator, n_frames=3,
                force_rgb_only=force_rgb_only, frame_hook=frame_hook, tag=f"tl_0{step_k}",
            )
            n_views += 1
            if mk is not None:
                calibrator.add_measurement(mk)
                meas_list.append(mk)
                frames_list.append(fk)
                T_ck = calibrator.fk_camera_est(mk.T_flange2base)
                dk = T_ck[:3, 3] - p_est
                if np.linalg.norm(dk) > 1e-6:
                    visited_dirs.append(dk / np.linalg.norm(dk))

        # 两阶段：1) 帧对 3D-3D SVD/RANSAC 估计相机相对运动 B_ij；2) Tsai-Lenz 闭式 AX=XB
        A_list: list[np.ndarray] = []
        B_list: list[np.ndarray] = []
        for i in range(len(meas_list)):
            for j in range(i + 1, len(meas_list)):
                m1, m2 = meas_list[i], meas_list[j]
                pairs = match_pair_hybrid(m1, m2, max_matches=90)
                pts1, pts2 = [], []
                for _, _, p1, p2 in pairs:
                    if p1 is not None and p2 is not None:
                        pts1.append(p1)
                        pts2.append(p2)
                if len(pts1) < 6:
                    continue
                fit = estimate_rigid_transform_ransac(np.asarray(pts1), np.asarray(pts2))
                if fit is None:
                    continue
                R_21, t_21, _ = fit
                # P_c2 = R_21 P_c1 + t_21 => T_c1->c2 = inv(T_21) 是从 c2 到 c1，故 B = T_c1^-1 T_c2 = inv(T_21)
                T_21 = make_T(R_21, t_21)
                B_ij = np.linalg.inv(T_21)
                A_ij = np.linalg.inv(m1.T_flange2base) @ m2.T_flange2base
                A_list.append(A_ij)
                B_list.append(B_ij)

        R_est, t_est, tl_ok = solve_tsai_lenz_ax_xb(A_list, B_list, R_init, t_init)
        calibrator.R_cur = R_est.copy()
        calibrator.t_cur = t_est.copy()
        backend.R_cam2flange = R_est.copy()
        backend.t_cam2flange = t_est.copy()

        # 用求解后的外参重新融合多视角目标位置与偏航
        belief = TargetBelief(
            mean_xyz=calibrator.estimate_target_with_current_extrinsics()[0],
            cov_xyz=np.diag([0.015**2, 0.015**2, 0.015**2]),
            n_views=len(meas_list),
        )
        for mk, fk in zip(meas_list, frames_list):
            fk.T_cam2base = calibrator.fk_camera_est(mk.T_flange2base)
            obs_ref = perception.assess_single(fk)
            if obs_ref.valid:
                belief = estimator.update(obs_ref, fk)

        executor = DiscreteGatedExecutor(backend, perception, enable_gate_check=False, enable_yaw_align=True)
        ok, raw_mode, diag = executor.execute_grasp(belief, estimator, sensor)
        fmode, pos_err_mm, yaw_err_deg = _finalize_failure_mode(ok, raw_mode, diag, gt_pos, gt_yaw_deg)

        calib_rot_after = so3_log_angle_deg(R_est, gt_R_c2f) if gt_R_c2f is not None else -1.0
        calib_tr_after = float(np.linalg.norm(t_est - gt_t_c2f) * 1000.0) if gt_t_c2f is not None else -1.0

        backend.go_zero()
        return GraspResult(
            success=bool(ok),
            failure_mode=fmode,
            method="TsaiLenz_AXB",
            scenario=scenario,
            seed=seed,
            n_views=n_views,
            pos_err_mm=round(pos_err_mm, 2),
            yaw_err_deg=round(yaw_err_deg, 2),
            final_xy_std_mm=round(belief.xy_std_max_m * 1000.0, 2),
            cycle_time_s=round(time.perf_counter() - t0, 2),
            extra={
                "mode_used": "tsai_lenz" if tl_ok else "tsai_lenz_fail",
                "total_joint_l1_deg": round(total_l1, 1),
                "max_step_deg": round(max_step, 1),
                "calib_rot_before_deg": round(calib_rot_before, 2),
                "calib_rot_after_deg": round(calib_rot_after, 2),
                "calib_tr_before_mm": round(calib_tr_before, 2),
                "calib_tr_after_mm": round(calib_tr_after, 2),
                "accepted_update": bool(tl_ok),
            },
        )
    except Exception as exc:
        try:
            backend.go_zero()
        except Exception:
            pass
        return GraspResult(
            success=False, failure_mode="exception", method="TsaiLenz_AXB",
            scenario=scenario, seed=seed, n_views=n_views,
            cycle_time_s=round(time.perf_counter() - t0, 2),
            extra={"error": str(exc)},
        )

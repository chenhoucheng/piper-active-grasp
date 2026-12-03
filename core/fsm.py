#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模块 4：四组对照策略与主方案 ActiveGraspFSM（统一接口，确保公平消融）。"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from .estimator import BaseFrameFusionEstimator
from .executor import DiscreteGatedExecutor
from .kinematics import build_camera_R_cv, build_vertical_flange_R, fk_tip, TOOL_GRIP_M
from .nbv_planner import ConstrainedNBVPlanner
from .perception import ObsQualityEstimator
from .types import GraspResult, RGBDFrame, RGBDSensor, RobotBackend, TargetBelief

# 真机 duck_visual_calibration.npz 实测默认高位扫描姿态
DEFAULT_SCAN_Q_DEG = np.array([0.0, 25.0, -35.0, 0.0, 45.0, 0.0], dtype=float)
BACKUP_SCAN_QS_DEG = [
    np.array([-24.0, 32.0, -36.0, 18.0, 48.0, -15.0], dtype=float),
    np.array([+24.0, 32.0, -36.0, -18.0, 48.0, +15.0], dtype=float),
    np.array([0.0, 52.0, -42.0, 0.0, 60.0, 0.0], dtype=float),
]


def _capture_and_assess(
    backend: RobotBackend,
    sensor: RGBDSensor,
    perception: ObsQualityEstimator,
    n_frames: int = 3,
    frame_hook: Callable[[str, RGBDFrame], None] | None = None,
    tag: str = "",
):
    q_now = backend.joints_deg()
    T_cam = backend.fk_camera(q_now)
    frames = [sensor.capture(q_now, T_cam) for _ in range(n_frames)]
    if frame_hook is not None and frames:
        frame_hook(tag, frames[-1])
    obs = perception.assess_multi(frames)
    return obs, frames[-1]


def _finalize_failure_mode(
    ok: bool,
    raw_mode: str,
    diag: dict,
    gt_pos: np.ndarray | None,
    gt_yaw_deg: float | None,
) -> tuple[str, float, float]:
    """根据落抓指令位姿与真值差距细化失败归因（对齐 DGBench 失败分析思路）。"""
    pos_err_mm = -1.0
    yaw_err_deg = -1.0
    cmd_xyz = diag.get("cmd_xyz_m")
    cmd_open_yaw_deg = diag.get("cmd_open_yaw_deg")
    if cmd_xyz is not None and gt_pos is not None:
        pos_err_mm = float(np.linalg.norm(np.asarray(cmd_xyz)[:2] - gt_pos[:2]) * 1000.0)
    if cmd_open_yaw_deg is not None and gt_yaw_deg is not None:
        # 鸭长轴为 gt_yaw_deg，理想夹爪开合方向应垂直于长轴（即 gt_yaw_deg ± 90°）
        ideal_open = gt_yaw_deg + 90.0
        diff = abs((cmd_open_yaw_deg - ideal_open + 90.0) % 180.0 - 90.0)
        yaw_err_deg = float(diff)

    if ok:
        return "ok", pos_err_mm, yaw_err_deg
    if raw_mode == "slip_drop":
        if pos_err_mm > 18.0:
            return "xy_miss", pos_err_mm, yaw_err_deg
        if yaw_err_deg > 35.0:
            return "yaw_miss", pos_err_mm, yaw_err_deg
    return raw_mode, pos_err_mm, yaw_err_deg


def run_policy(
    method: str,
    scenario: str,
    seed: int,
    backend: RobotBackend,
    sensor: RGBDSensor,
    gt_pos: np.ndarray | None = None,
    gt_yaw_deg: float | None = None,
    frame_hook: Callable[[str, RGBDFrame], None] | None = None,
) -> GraspResult:
    """运行指定基线（B1_SingleView / B2_FixedHover / B3_FixedMultiView / B4_Ours）。"""
    t0 = time.perf_counter()
    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)
    nbv = ConstrainedNBVPlanner()

    n_views = 0
    n_recoveries = 0

    try:
        backend.grip_open(70.0)

        # -------------------- 阶段 1：高位粗扫描 --------------------
        backend.movej(DEFAULT_SCAN_Q_DEG, T=0.75, grip_mm=70.0)
        obs0, f0 = _capture_and_assess(backend, sensor, perception, n_frames=3, frame_hook=frame_hook, tag="01_scan")
        n_views += 1

        # B1/B2/B3 无主动找回能力，高位没看到直接失败；B4 可切换备选高位视角找回
        if not obs0.valid:
            if method == "B4_Ours":
                for idx, q_bk in enumerate(BACKUP_SCAN_QS_DEG, 1):
                    if backend.path_safe(backend.joints_deg(), q_bk, allow_target=False):
                        backend.movej(q_bk, T=0.75, grip_mm=70.0)
                        n_recoveries += 1
                        obs0, f0 = _capture_and_assess(
                            backend, sensor, perception, n_frames=3,
                            frame_hook=frame_hook, tag=f"01_scan_rec{idx}",
                        )
                        n_views += 1
                        if obs0.valid:
                            break
            if not obs0.valid:
                backend.go_zero()
                return GraspResult(
                    success=False,
                    failure_mode="occlusion_abort" if obs0.occlusion_ratio > 0.5 else "detect_fail",
                    method=method, scenario=scenario, seed=seed,
                    n_views=n_views, n_recoveries=n_recoveries,
                    cycle_time_s=round(time.perf_counter() - t0, 2),
                    extra={"reason": obs0.reason},
                )

        belief = estimator.update(obs0, f0)

        # -------------------- 阶段 2：按不同基线执行视角策略 --------------------
        if method == "B1_SingleView":
            # 单视角开环：高位拍一帧直接下降，不做近距复测，也不转 joint6（对标传统固定开环）
            executor = DiscreteGatedExecutor(
                backend, perception, enable_gate_check=False, enable_yaw_align=False
            )
            ok, raw_mode, diag = executor.execute_grasp(belief, estimator, sensor)

        elif method == "B2_FixedHover":
            # 复现现有真机 pick_duck_real.py 方案：高位初测 -> 正上方 +80mm 单次复测（不转 joint6、无主动换视角）
            executor = DiscreteGatedExecutor(
                backend, perception, enable_gate_check=True, enable_yaw_align=False
            )
            # B2 若正上方被遮挡不触发恢复，直接按当前估计强下或中止
            ok, raw_mode, diag = executor.execute_grasp(belief, estimator, sensor)
            if raw_mode == "gate_occluded":
                raw_mode = "occlusion_abort"
            if diag.get("gate_obs_valid"):
                n_views += 1

        elif method == "B3_FixedMultiView":
            # 固定多视角基线（对标 MVP 对照组）：固定去目标左侧 (d=0.22, beta=20°, theta=-40°) 看第二眼后融合抓
            target = belief.mean_xyz.copy()
            target[2] = max(target[2], backend.table_z_m + 0.028)
            rad_xy = np.array([target[0], target[1], 0.0])
            rad_xy = rad_xy / max(float(np.linalg.norm(rad_xy)), 1e-6)
            tan_xy = np.array([-rad_xy[1], rad_xy[0], 0.0])
            b_rad, th_rad = math.radians(20.0), math.radians(-40.0)
            horiz = -math.cos(th_rad) * rad_xy + math.sin(th_rad) * tan_xy
            cam_pos = target + 0.22 * (math.cos(b_rad) * np.array([0.0, 0.0, 1.0]) + math.sin(b_rad) * horiz)
            R_c2b = build_camera_R_cv(cam_pos, target, roll_deg=0.0)
            R_f = R_c2b @ backend.R_cam2flange.T
            t_f = cam_pos - R_f @ backend.t_cam2flange
            q_now = backend.joints_deg()
            q_fixed = backend.reachable_q(t_f, R_f, q_seed=q_now, j5_cap=67.0)
            if q_fixed is not None and fk_tip(q_fixed)[2] >= backend.table_z_m + 0.015 and backend.path_safe(q_now, q_fixed):
                backend.movej(q_fixed, T=0.75, grip_mm=70.0)
                obs2, f2 = _capture_and_assess(
                    backend, sensor, perception, n_frames=3, frame_hook=frame_hook, tag="02_fixed_left"
                )
                n_views += 1
                if obs2.valid:
                    belief = estimator.update(obs2, f2)
            executor = DiscreteGatedExecutor(
                backend, perception, enable_gate_check=False, enable_yaw_align=True
            )
            ok, raw_mode, diag = executor.execute_grasp(belief, estimator, sensor)

        elif method == "B4_Ours":
            # 主方案：不确定性/遮挡驱动的主动视角循环 + 逆协方差融合 + 遮挡自救 + 稳定性门控 + 4-DoF 偏航对齐
            executor = DiscreteGatedExecutor(
                backend, perception, enable_gate_check=True, enable_yaw_align=True
            )
            max_nbv_steps = 2
            max_recoveries = 2

            for step_i in range(max_nbv_steps):
                # 已达到低不确定性且无明显遮挡、且已估出可靠主轴方向则提前收敛进入门控
                need_more_view = (
                    belief.n_views < 2
                    or belief.xy_std_max_m > 0.0045
                    or belief.last_occlusion > 0.18
                    or belief.last_quality < 0.62
                    or (not belief.yaw_valid)
                )
                if not need_more_view:
                    break

                cand = nbv.select_next_view(
                    belief, backend, backend.joints_deg(),
                    recovery_mode=(belief.last_occlusion > 0.30),
                )
                if cand is None:
                    break
                if not executor.move_to_view(cand.q_deg):
                    continue

                obs_k, f_k = _capture_and_assess(
                    backend, sensor, perception, n_frames=3,
                    frame_hook=frame_hook, tag=f"0{step_i+2}_nbv_d{int(cand.dist_m*1000)}_b{int(cand.beta_deg)}_t{int(cand.theta_deg)}",
                )
                n_views += 1

                if obs_k.valid:
                    belief = estimator.update(obs_k, f_k)
                elif n_recoveries < max_recoveries:
                    # 突发遮挡自救：记录无效视角避免重访，切恢复模式换远距/反侧视角
                    belief.visited_rays.append(cand.ray_base.copy())
                    n_recoveries += 1
                    rec_cand = nbv.select_next_view(belief, backend, backend.joints_deg(), recovery_mode=True)
                    if rec_cand is not None and executor.move_to_view(rec_cand.q_deg):
                        obs_r, f_r = _capture_and_assess(
                            backend, sensor, perception, n_frames=3,
                            frame_hook=frame_hook, tag=f"0{step_i+2}_recovery",
                        )
                        n_views += 1
                        if obs_r.valid:
                            belief = estimator.update(obs_r, f_r)

            ok, raw_mode, diag = executor.execute_grasp(belief, estimator, sensor)
            if diag.get("gate_obs_valid"):
                n_views += 1

            # 若末段门控检测到突发遮挡，执行一次遮挡恢复再抓
            if raw_mode == "gate_occluded" and n_recoveries < max_recoveries:
                n_recoveries += 1
                rec_cand = nbv.select_next_view(belief, backend, backend.joints_deg(), recovery_mode=True)
                if rec_cand is not None and executor.move_to_view(rec_cand.q_deg):
                    obs_r, f_r = _capture_and_assess(
                        backend, sensor, perception, n_frames=3, frame_hook=frame_hook, tag="04_gate_recovery"
                    )
                    n_views += 1
                    if obs_r.valid:
                        belief = estimator.update(obs_r, f_r)
                # 恢复后直接锁定融合位姿盲降，避免死循环
                executor_direct = DiscreteGatedExecutor(
                    backend, perception, enable_gate_check=False, enable_yaw_align=True
                )
                ok, raw_mode, diag = executor_direct.execute_grasp(belief, estimator, sensor)
        else:
            raise ValueError(f"未知基线方法: {method}")

        fmode, pos_err_mm, yaw_err_deg = _finalize_failure_mode(ok, raw_mode, diag, gt_pos, gt_yaw_deg)
        backend.go_zero()
        return GraspResult(
            success=ok,
            failure_mode=fmode,
            method=method,
            scenario=scenario,
            seed=seed,
            n_views=n_views,
            n_recoveries=n_recoveries,
            pos_err_mm=round(pos_err_mm, 2),
            yaw_err_deg=round(yaw_err_deg, 1),
            final_xy_std_mm=round(belief.xy_std_max_m * 1000.0, 2),
            cycle_time_s=round(time.perf_counter() - t0, 2),
            extra=diag,
        )
    except Exception as exc:
        try:
            backend.go_zero()
        except Exception:
            pass
        return GraspResult(
            success=False,
            failure_mode="runtime_error",
            method=method,
            scenario=scenario,
            seed=seed,
            n_views=n_views,
            n_recoveries=n_recoveries,
            cycle_time_s=round(time.perf_counter() - t0, 2),
            extra={"error": str(exc)},
        )

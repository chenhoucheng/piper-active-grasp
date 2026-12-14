#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""审稿人预判对照实验：Broyden 无标定视觉伺服（UVS, Jagersand et al., ICRA 1997）基线。

100% 复用 Suite 5b（紧间隙 Ø56 mm 球体，90°–170° 严重重装 + 100% 目标深度 NaN，SIM_MUJOCO_K）
的完全相同 CRN 随机种子与物理场景，公平对比两类规范 Broyden UVS 变体：
  1. Broyden_UVS_StaleRef  : 真实物理重装下的 UVS（通过 2 步正交探测在线辨识 J_hover 并做秩一 Broyden 更新，
                             但无外参恢复，只能沿用重装前标定的参考像素 u_ref_stale）。
  2. Broyden_UVS_OracleRef : 给 UVS 额外提供重装后的真实参考像素 u_ref_true（检验仅靠在线雅可比更新、
                             不做 Path C 全局外参恢复时，受限于旧外参悬停初值与有限步预算的上限）。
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

from core.estimator import BaseFrameFusionEstimator
from core.executor import DiscreteGatedExecutor
from core.fsm import DEFAULT_SCAN_Q_DEG
from core.kinematics import TOOL_GRIP_M, build_vertical_flange_R
from core.online_calib import OnlineHandEyeCalibrator
from core.perception import ObsQualityEstimator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from core.types import TargetBelief
from sim.eval_online_calib import TrackedSimBackend, sample_target_pose
from sim.eval_position_accuracy_suite import (
    build_tight_sphere_scene,
    capture_target_nan_measurement,
    compute_jacobian_rot_mismatch_deg,
    mask_out_target_depth,
    sample_ladder_extrinsic,
)
from sim.sim_backend import (
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SIM_MUJOCO_K,
    SimGemini2Sensor,
)


def damped_pinv_2x2(J: np.ndarray, lam: float = 20.0) -> np.ndarray:
    """2x2 阻尼伪逆，防止在线 Broyden 迭代中出现近奇异步长爆炸。"""
    return J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(2, dtype=np.float64))


def run_broyden_uvs_loop(
    backend: TrackedSimBackend,
    sensor: SimGemini2Sensor,
    calibrator: OnlineHandEyeCalibrator,
    uv_ref: np.ndarray,
    J_init_fallback: np.ndarray,
    rse_true: HoverRSECalibration,
    p_init: np.ndarray,
    gt_pos: np.ndarray,
    gamma: float = 0.85,
    grasp_z_m: float = 0.028,
    probe_m: float = 0.012,
    max_servo_steps: int = 5,
) -> dict[str, Any]:
    """执行标准 2-步正交探测初始化 + 秩一 Broyden 更新的无标定悬停视觉伺服。"""
    p_init = p_init.copy()
    p_init[0] = float(np.clip(p_init[0], 0.19, 0.38))
    p_init[1] = float(np.clip(p_init[1], -0.13, 0.13))

    hover_z_grip = backend.table_z_m + grasp_z_m + 0.080
    R_vert = build_vertical_flange_R(0.0)

    # 使用全图搜索半径（450 px），给予 UVS 最大公平性
    dummy_calib = HoverRSECalibration(
        hover_z_m=0.080,
        uv_ref=uv_ref.copy(),
        J_flange_px_per_m=J_init_fallback.copy(),
        calibrated_measured=True,
        source="broyden_uvs",
    )
    detector = SelfRefRSEEstimator(
        rse_calib=dummy_calib,
        pos_tol_mm=1.8,
        px_tol=5.0,
        gain=gamma,
        max_step_m=0.032,
        max_search_radius_px=450.0,
    )

    def move_and_observe(xy: np.ndarray) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
        xy_c = np.array([float(np.clip(xy[0], 0.17, 0.40)), float(np.clip(xy[1], -0.15, 0.15))], dtype=np.float64)
        flange_xyz = np.array([xy_c[0], xy_c[1], hover_z_grip + TOOL_GRIP_M], dtype=np.float64)
        q_hov = backend.reachable_q(flange_xyz, R_vert, q_seed=backend.joints_deg(), j5_cap=72.0)
        if q_hov is None:
            return False, None, None
        backend.movej(q_hov, T=0.65, grip_mm=70.0)
        q_now = backend.joints_deg()
        T_f = backend.fk_flange_pose(q_now)
        fr_rse = mask_out_target_depth(sensor.capture(q_now, calibrator.fk_camera_est(T_f)))
        det = detector.detect_target_rgb(fr_rse.bgr, uv_prior=np.array([320.0, 240.0], dtype=np.float64), max_radius_px=450.0)
        if not det.valid or det.uv is None:
            return True, T_f, None
        return True, T_f, det.uv.copy()

    hover_xy = p_init[:2].copy()
    ok0, T0, u0 = move_and_observe(hover_xy)
    if (not ok0) or (T0 is None) or (u0 is None):
        tcp_err = float(np.linalg.norm(hover_xy - gt_pos[:2]) * 1000.0)
        return {
            "p_grasp": np.array([hover_xy[0], hover_xy[1], backend.table_z_m + grasp_z_m], dtype=np.float64),
            "probe_ok": False,
            "j_mismatch_after_deg": 180.0,
            "rse_final_err_mm": -1.0,
            "tcp_gt_xy_mm": tcp_err,
            "converged": False,
            "servo_steps": 0,
            "abort_reason": "initial_fov_lost_or_ik",
        }

    # 2 步正交探测（沿法兰 +x 与 +y 各微移 probe_m，在线辨识真实 J_hover）
    R_f0 = T0[:3, :3]
    dx_base = (R_f0 @ np.array([probe_m, 0.0, 0.0]))[:2]
    dy_base = (R_f0 @ np.array([0.0, probe_m, 0.0]))[:2]

    # 选择远离工作空间边界的探测方向
    sgn_x = 1.0 if (hover_xy[0] + dx_base[0] <= 0.39 and hover_xy[0] + dx_base[0] >= 0.18) else -1.0
    xy_px = hover_xy + sgn_x * dx_base
    ok_x, Tx, ux = move_and_observe(xy_px)

    probe_ok = False
    J_est = J_init_fallback.copy()
    cur_T = T0
    cur_u = u0
    cur_xy = T0[:2, 3].copy()

    if ok_x and Tx is not None and ux is not None:
        df_x = (T0[:3, :3].T @ (Tx[:3, 3] - T0[:3, 3]))[:2]
        sgn_y = 1.0 if (Tx[1, 3] + dy_base[1] <= 0.14 and Tx[1, 3] + dy_base[1] >= -0.14) else -1.0
        xy_py = Tx[:2, 3] + sgn_y * dy_base
        ok_y, Ty, uy = move_and_observe(xy_py)
        if ok_y and Ty is not None and uy is not None:
            df_y = (Tx[:3, :3].T @ (Ty[:3, 3] - Tx[:3, 3]))[:2]
            F_mat = np.column_stack([df_x, df_y])  # (2, 2)
            # 法兰移动 +df 使静止目标在法兰系变化 -df，故 du = -J_hover @ df => -du = J_hover @ df
            U_mat = np.column_stack([-(ux - u0), -(uy - ux)])  # (2, 2)
            if abs(float(np.linalg.det(F_mat))) > 1e-7:
                J_est = U_mat @ np.linalg.inv(F_mat)
                probe_ok = True
            cur_T = Ty
            cur_u = uy
            cur_xy = Ty[:2, 3].copy()
        else:
            cur_T = Tx
            cur_u = ux
            cur_xy = Tx[:2, 3].copy()

    # Broyden 闭环伺服（最多 max_servo_steps 步）
    rse_final_err_mm = -1.0
    converged = False
    steps_used = 0
    abort_reason = "ok"

    for step_idx in range(max_servo_steps):
        steps_used = step_idx + 1
        du_err = cur_u - uv_ref
        J_pinv = damped_pinv_2x2(J_est, lam=20.0)
        df_full = J_pinv @ du_err  # 目标相对夹爪中心的平面偏差估计（米）
        err_mm = float(np.linalg.norm(df_full) * 1000.0)
        rse_final_err_mm = err_mm
        if err_mm < 1.8:
            converged = True
            break

        df_cmd = gamma * df_full
        sn = float(np.linalg.norm(df_cmd))
        if sn > 0.032:
            df_cmd = df_cmd * (0.032 / sn)
        db_cmd = (cur_T[:3, :3] @ np.array([df_cmd[0], df_cmd[1], 0.0]))[:2]
        next_xy = cur_xy + db_cmd

        ok_n, Tn, un = move_and_observe(next_xy)
        if (not ok_n) or (Tn is None):
            abort_reason = "ik_unreachable"
            break
        if un is None:
            cur_T = Tn
            cur_xy = Tn[:2, 3].copy()
            abort_reason = "fov_lost"
            break

        # 经典秩一 Broyden 更新：y = -du, s = df
        df_actual = (cur_T[:3, :3].T @ (Tn[:3, 3] - cur_T[:3, 3]))[:2]
        denom = float(np.dot(df_actual, df_actual))
        if denom > 1e-7:
            y_vec = -(un - cur_u)
            J_est = J_est + np.outer(y_vec - J_est @ df_actual, df_actual) / (denom + 1e-8)

        cur_T = Tn
        cur_u = un
        cur_xy = Tn[:2, 3].copy()

    # 记录最后一次误差
    if not converged and cur_u is not None and abort_reason == "ok":
        df_end = damped_pinv_2x2(J_est, lam=20.0) @ (cur_u - uv_ref)
        rse_final_err_mm = float(np.linalg.norm(df_end) * 1000.0)
        if rse_final_err_mm < 1.8:
            converged = True

    tcp_gt_xy_mm = float(np.linalg.norm(cur_xy - gt_pos[:2]) * 1000.0)
    j_mis = compute_jacobian_rot_mismatch_deg(J_est, rse_true.J_flange_px_per_m)

    return {
        "p_grasp": np.array([cur_xy[0], cur_xy[1], backend.table_z_m + grasp_z_m], dtype=np.float64),
        "probe_ok": probe_ok,
        "j_mismatch_after_deg": round(float(j_mis), 2),
        "rse_final_err_mm": round(float(rse_final_err_mm), 2),
        "tcp_gt_xy_mm": round(float(tcp_gt_xy_mm), 2),
        "converged": converged,
        "servo_steps": steps_used,
        "abort_reason": abort_reason,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=10)
    ap.add_argument("--robots-dir", default=r"/home/cq/piper_active_grasp_sim/robots/piper")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path = build_tight_sphere_scene(Path(args.robots_dir), out_path.parent / f"scene_uvs_{args.seed_start}_{args.seed_end}.xml", radius_m=0.028)
    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)
    sensor.K = SIM_MUJOCO_K.copy()

    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    K = SIM_MUJOCO_K.copy()
    rse_true = HoverRSECalibration.from_handeye(gt_R, gt_t, K, hover_z_m=0.080)
    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)

    angles = (90.0, 110.0, 130.0, 150.0, 170.0)
    variants = ("Broyden_UVS_Blind", "Broyden_UVS_NearInit_StaleRef", "Broyden_UVS_NearInit_OracleRef")
    t0 = time.perf_counter()
    rows = []

    with out_path.open("w", encoding="utf-8") as fout:
        for rot_deg in angles:
            sub = []
            for seed in range(args.seed_start, args.seed_end):
                # 100% 复用 Suite 5b (tight_sphere_v2_n200) 的 CRN 种子！
                rng = np.random.default_rng(302700 + int(rot_deg) * 1000 + seed * 43)
                obj_xyz, yaw_deg = sample_target_pose(rng)
                obj_xyz = np.array([obj_xyz[0], obj_xyz[1], 0.028], dtype=np.float64)
                R_est, t_est, tr_init_mm = sample_ladder_extrinsic(rng, rot_deg)
                near_ang = float(rng.uniform(0.0, 2.0 * math.pi))
                near_offset = np.array([0.022 * math.cos(near_ang), 0.022 * math.sin(near_ang), 0.0], dtype=np.float64)

                # 计算旧外参下的真实重装前参考像素 u_ref_stale
                try:
                    rse_old_full = HoverRSECalibration.from_handeye(R_est, t_est, K, hover_z_m=0.080)
                    uv_ref_stale = rse_old_full.uv_ref.copy()
                    J_old_fallback = rse_old_full.J_flange_px_per_m.copy()
                except ValueError:
                    uv_ref_stale = rse_true.uv_ref.copy()
                    J_old_fallback = rse_true.J_flange_px_per_m.copy()

                uv_shift_px = float(np.linalg.norm(uv_ref_stale - rse_true.uv_ref))

                for variant in variants:
                    backend.reset_scene(obj_xyz, yaw_deg=yaw_deg, obstacles=[])
                    backend.R_cam2flange = R_est.copy()
                    backend.t_cam2flange = t_est.copy()
                    backend.reset_travel_metrics()
                    sensor.reset_rng(seed=seed * 59 + int(rot_deg), noise_scale=1.0)
                    gt_pos, _ = backend.duck_gt_pose()

                    cal = OnlineHandEyeCalibrator(R_est, t_est, table_z_m=backend.table_z_m, enable_gates=True)
                    scan_q = DEFAULT_SCAN_Q_DEG.copy()
                    q2 = scan_q + np.array([0.0, 4.0, -4.0, 0.0, 8.0, 0.0], dtype=np.float64)

                    backend.movej(scan_q, T=0.50, grip_mm=70.0)
                    m1, _, _ = capture_target_nan_measurement(backend, sensor, perception, cal, "v1")
                    if m1 is not None:
                        cal.add_measurement(m1)
                    backend.movej(q2, T=0.50, grip_mm=70.0)
                    m2, _, _ = capture_target_nan_measurement(backend, sensor, perception, cal, "v2")
                    if m2 is not None:
                        cal.add_measurement(m2)

                    if variant == "Broyden_UVS_Blind":
                        p_init, _ = cal.estimate_target_with_current_extrinsics()
                        uv_ref_use = uv_ref_stale
                    elif variant == "Broyden_UVS_NearInit_StaleRef":
                        p_init = gt_pos + near_offset
                        uv_ref_use = uv_ref_stale
                    else:
                        p_init = gt_pos + near_offset
                        uv_ref_use = rse_true.uv_ref.copy()

                    uvs_res = run_broyden_uvs_loop(
                        backend=backend,
                        sensor=sensor,
                        calibrator=cal,
                        uv_ref=uv_ref_use,
                        J_init_fallback=J_old_fallback,
                        rse_true=rse_true,
                        p_init=p_init,
                        gt_pos=gt_pos,
                        gamma=0.85,
                        grasp_z_m=0.028,
                        probe_m=0.012,
                        max_servo_steps=5,
                    )

                    belief = TargetBelief(
                        mean_xyz=uvs_res["p_grasp"],
                        cov_xyz=np.diag([0.004 ** 2, 0.004 ** 2, 0.005 ** 2]),
                        n_views=len(cal.measurements),
                        last_quality=0.9,
                        last_occlusion=0.0,
                    )
                    ok, raw_mode, _ = DiscreteGatedExecutor(
                        backend, perception, enable_gate_check=False, enable_yaw_align=False
                    ).execute_grasp(belief, estimator, sensor)
                    backend.go_zero()

                    rec = {
                        "variant": variant,
                        "rot_init_deg": rot_deg,
                        "tr_init_mm": round(float(tr_init_mm), 2),
                        "seed": seed,
                        "uv_ref_shift_px": round(uv_shift_px, 2),
                        "probe_ok": uvs_res["probe_ok"],
                        "j_mismatch_after_deg": uvs_res["j_mismatch_after_deg"],
                        "rse_final_err_mm": uvs_res["rse_final_err_mm"],
                        "tcp_gt_xy_mm": uvs_res["tcp_gt_xy_mm"],
                        "converged": uvs_res["converged"],
                        "servo_steps": uvs_res["servo_steps"],
                        "abort_reason": uvs_res["abort_reason"],
                        "joint_l1_deg": round(float(backend.move_l1_deg), 1),
                        "success": bool(ok),
                        "failure_mode": "ok" if ok else str(raw_mode),
                    }
                    rows.append(rec)
                    sub.append(rec)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()

            parts = []
            for v in variants:
                vs = [r for r in sub if r["variant"] == v]
                sr = 100.0 * sum(r["success"] for r in vs) / len(vs)
                jm = float(np.median([r["j_mismatch_after_deg"] for r in vs if r["probe_ok"]])) if any(r["probe_ok"] for r in vs) else -1.0
                tcp = float(np.median([r["tcp_gt_xy_mm"] for r in vs]))
                parts.append(f"{v}={sr:5.1f}%(Jmis={jm:4.1f}°,TCP={tcp:5.1f}mm)")
            print(f"[UVS rot={rot_deg:5.1f}° | t={time.perf_counter()-t0:5.1f}s] " + " | ".join(parts), flush=True)

    print(f"Done {len(rows)} UVS trials in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MuJoCo 仿真大偏角物理重装扫描与消融实验（30°–170°）。

直接验证：
  - 消融 D（Park-Martin 全局恢复通道）：对比 LocalBA_StaticRSE vs. GlobalPM_BA_DynRSE
  - 消融 F（动态 uv_ref 与 2x2 悬停雅可比重投影）：对比 GlobalPM_BA_StaticRSE vs. GlobalPM_BA_DynRSE
  - 补齐真机 ~134° 单角度小样本（n=3）的多角度统计覆盖（7 角度 × N=10 配对种子 × 4 方法 = 280 局）

对比方法（严格 CRN 配对）：
  1. B1_SingleView         : 单视角开环抓取基线
  2. LocalBA_StaticRSE     : 禁用 Park-Martin 全局恢复（仅局部 LM BA）+ 静态旧 RSE 雅可比
  3. GlobalPM_BA_StaticRSE : 启用 Park-Martin 全局恢复 + BA，但保留静态旧 RSE 雅可比（消融 F）
  4. GlobalPM_BA_DynRSE    : 完整方法（Park-Martin + BA + 动态重投影 uv_ref 与 2x2 雅可比）
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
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
from core.fsm import DEFAULT_SCAN_Q_DEG, run_policy
from core.kinematics import TOOL_GRIP_M, build_vertical_flange_R
from core.online_calib import (
    OnlineHandEyeCalibrator,
    ViewMeasurement,
    extract_static_orb_features,
    make_T,
    so3_exp,
    so3_log_angle_deg,
)
from core.perception import ObsQualityEstimator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from core.types import TargetBelief
from sim.eval_online_calib import (
    TrackedSimBackend,
    build_textured_table_scene,
    sample_target_pose,
)
from sim.sim_backend import (
    REAL_GEMINI2_K,
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SIM_MUJOCO_K,
    SimGemini2Sensor,
)


class LocalOnlyCalibrator(OnlineHandEyeCalibrator):
    """禁用 Park-Martin 全局恢复通道的局部 BA 消融版（消融 D）。"""

    def _solve_catastrophic_large_angle(self, rms_before: float, d3_before: float):
        return None


def sample_remount_extrinsic(
    rng: np.random.Generator,
    rot_deg: float,
    trans_mm: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    """生成模拟物理支架重装的大偏角外参误差：绕相机光轴旋转 rot_deg + 轻微 3° 离轴倾角 + 平移偏心。"""
    sign = 1.0 if rng.random() > 0.5 else -1.0
    tilt_x = math.radians(float(rng.uniform(-2.5, 2.5)))
    tilt_y = math.radians(float(rng.uniform(-2.5, 2.5)))
    rot_z = math.radians(sign * rot_deg)
    R_err = so3_exp(np.array([tilt_x, tilt_y, rot_z], dtype=np.float64))
    R_est = REAL_GEMINI2_R_CAM_CV2FLANGE @ R_err

    u_t = rng.normal(size=3)
    u_t[2] *= 0.35  # 物理支架重装以平面偏心为主
    u_t = u_t / max(float(np.linalg.norm(u_t)), 1e-9)
    t_est = REAL_GEMINI2_T_CAM2FLANGE + u_t * (trans_mm / 1000.0)
    return R_est, t_est


def capture_sim_measurement(
    backend: TrackedSimBackend,
    sensor: SimGemini2Sensor,
    perception: ObsQualityEstimator,
    calibrator: OnlineHandEyeCalibrator,
    tag: str,
) -> tuple[ViewMeasurement, Any, Any]:
    q_now = backend.joints_deg()
    T_f = backend.fk_flange_pose(q_now)
    T_cam_est = calibrator.fk_camera_est(T_f)
    fr = sensor.capture(q_now, T_cam_est)
    obs = perception.assess_single(fr)
    gray = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2GRAY)
    kp_uv, kp_desc, kp_p3d = extract_static_orb_features(fr.bgr, fr.depth_m, fr.K, max_features=350)
    uv_obs = obs.uv_center if (obs.valid and obs.uv_center is not None) else np.array([320.0, 240.0], dtype=np.float64)
    p_cam_obs = obs.p_cam if (obs.valid and obs.depth_valid and obs.p_cam is not None) else None
    meas = ViewMeasurement(
        T_flange2base=T_f,
        K=fr.K,
        uv_obs=uv_obs,
        p_cam_obs=p_cam_obs,
        depth_valid=bool(obs.valid and obs.depth_valid),
        quality=float(obs.quality if obs.valid else 0.1),
        tag=tag,
        gray=gray,
        depth_map=fr.depth_m,
        kp_uv=kp_uv,
        kp_desc=kp_desc,
        kp_p3d_cam=kp_p3d,
    )
    return meas, obs, fr


def run_large_angle_trial(
    method: str,
    rot_deg: float,
    seed: int,
    backend: TrackedSimBackend,
    sensor: SimGemini2Sensor,
    R_est: np.ndarray,
    t_est: np.ndarray,
    gt_pos: np.ndarray,
    gt_yaw: float,
) -> dict[str, Any]:
    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()

    if method == "B1_SingleView":
        res = run_policy(
            method="B1_SingleView",
            scenario=f"Remount_{int(rot_deg)}deg",
            seed=seed,
            backend=backend,
            sensor=sensor,
            gt_pos=gt_pos,
            gt_yaw_deg=gt_yaw,
        )
        return {
            "rot_init_deg": rot_deg,
            "method": method,
            "seed": seed,
            "success": bool(res.success),
            "pos_err_mm": float(res.pos_err_mm),
            "rot_after_deg": round(so3_log_angle_deg(R_est, gt_R), 2),
            "tr_after_mm": round(float(np.linalg.norm(t_est - gt_t) * 1000.0), 2),
            "accepted_update": False,
            "rse_final_err_mm": -1.0,
            "failure_mode": res.failure_mode,
        }

    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)
    cal_cls = LocalOnlyCalibrator if method == "LocalBA_StaticRSE" else OnlineHandEyeCalibrator
    calibrator = cal_cls(
        R_cam2flange_init=R_est,
        t_cam2flange_init=t_est,
        table_z_m=backend.table_z_m,
        enable_gates=True,
    )

    # 旧（未重投影）悬停 RSE 标定：由旧外参 R_est 推导（对应重装前未更新的 uv_ref 与旋转偏移了 rot_deg 的雅可比）
    rse_calib_true = HoverRSECalibration.from_handeye(gt_R, gt_t, SIM_MUJOCO_K, hover_z_m=0.080)
    # 旋转旧雅可比以严格反映相机物理拧转后未更新静态标定参数的真实失配
    R_rel_cam = gt_R.T @ R_est
    inplane_rad = math.atan2(float(R_rel_cam[1, 0]), float(R_rel_cam[0, 0]))
    Rz_stale = np.array(
        [[math.cos(inplane_rad), -math.sin(inplane_rad)], [math.sin(inplane_rad), math.cos(inplane_rad)]],
        dtype=np.float64,
    )
    rse_calib_stale = HoverRSECalibration(
        hover_z_m=rse_calib_true.hover_z_m,
        uv_ref=rse_calib_true.uv_ref.copy(),
        J_flange_px_per_m=rse_calib_true.J_flange_px_per_m @ Rz_stale.T,
        calibrated_measured=True,
        source="stale_pre_remount",
    )

    # 1) 高位扫描 + 原地安全三轴正交微旋激励（与真机 run_v2_approach_real.py 一致）
    backend.grip_open(70.0)
    scan_q = DEFAULT_SCAN_Q_DEG.copy()
    excite_offsets = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, +4.0, -4.0, 0.0, +8.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, +14.0, -9.0, +16.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, -14.0, +9.0, -16.0], dtype=np.float64),
        np.array([+9.0, -3.0, +3.0, 0.0, -11.0, +12.0], dtype=np.float64),
        np.array([-9.0, +3.0, -3.0, 0.0, +10.0, -14.0], dtype=np.float64),
    ]

    for idx, dq in enumerate(excite_offsets):
        q_cand = scan_q + dq
        if idx > 0 and not backend.path_safe(backend.joints_deg(), q_cand, allow_target=False):
            continue
        backend.movej(q_cand, T=0.60, grip_mm=70.0)
        meas, obs, fr = _capture_view_measurement(
            backend, sensor, perception, calibrator, n_frames=1, force_rgb_only=False, tag=f"v{idx}"
        )
        if meas is None:
            continue
        calibrator.add_measurement(meas)

    solve_res = calibrator.solve(optimize_extrinsics=True)
    ever_accepted = bool(solve_res.accepted_update)

    # 重建信念（使用求解后当前外参）
    backend.R_cam2flange = calibrator.R_cur.copy()
    backend.t_cam2flange = calibrator.t_cur.copy()
    p_final = solve_res.p_obj_base.copy()
    # 安全裁剪初始悬停目标到合理工作区，防止大偏角未恢复时直接超限崩溃
    p_final[0] = float(np.clip(p_final[0], 0.19, 0.38))
    p_final[1] = float(np.clip(p_final[1], -0.13, 0.13))

    # 2) 悬停纯 RGB RSE 阶段（验证消融 F：StaticRSE vs DynRSE）
    if method == "GlobalPM_BA_DynRSE" and ever_accepted:
        try:
            rse_calib_use = HoverRSECalibration.from_handeye(
                calibrator.R_cur, calibrator.t_cur, SIM_MUJOCO_K, hover_z_m=0.080
            )
        except ValueError:
            rse_calib_use = rse_calib_stale
    else:
        rse_calib_use = rse_calib_stale

    rse = SelfRefRSEEstimator(
        rse_calib=rse_calib_use,
        pos_tol_mm=1.8,
        px_tol=5.0,
        gain=0.85,
        max_step_m=0.032,
        max_search_radius_px=300.0,
    )
    hover_xy = p_final[:2].copy()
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
    ok, raw_mode, diag = executor.execute_grasp(belief, estimator, sensor)
    pos_err_mm = float(np.linalg.norm(p_grasp[:2] - gt_pos[:2]) * 1000.0)
    rot_after = so3_log_angle_deg(calibrator.R_cur, gt_R)
    tr_after = float(np.linalg.norm(calibrator.t_cur - gt_t) * 1000.0)
    backend.go_zero()

    return {
        "rot_init_deg": rot_deg,
        "method": method,
        "seed": seed,
        "success": bool(ok),
        "pos_err_mm": round(pos_err_mm, 2),
        "rot_after_deg": round(rot_after, 2),
        "tr_after_mm": round(tr_after, 2),
        "accepted_update": bool(solve_res.accepted_update),
        "rse_final_err_mm": round(rse_final_err_mm, 2),
        "failure_mode": "ok" if ok else str(raw_mode),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=-1)
    ap.add_argument("--robots-dir", default=r"D:\杂七杂八\奥校研究院机械臂urdf\piper_mujoco\piper_rl\robots\piper")
    ap.add_argument("--out", default=str(ROOT / "results" / "paper_eval_n20" / "large_angle_sweep_sim.jsonl"))
    args = ap.parse_args()
    s_start = int(args.seed_start)
    s_end = int(args.n_seeds) if args.seed_end < 0 else int(args.seed_end)

    robots_dir = Path(args.robots_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path = build_textured_table_scene(robots_dir, out_path.parent / f"scene_large_angle_{s_start}_{s_end}.xml")

    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)

    angles = [30.0, 60.0, 90.0, 110.0, 130.0, 150.0, 170.0]
    methods = ["B1_SingleView", "LocalBA_StaticRSE", "GlobalPM_BA_StaticRSE", "GlobalPM_BA_DynRSE"]

    t0 = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    with out_path.open("w", encoding="utf-8") as fout:
        for rot_deg in angles:
            for seed in range(s_start, s_end):
                rng = np.random.default_rng(202699 + int(rot_deg) * 1000 + seed * 37)
                duck_xyz, yaw_deg = sample_target_pose(rng)
                R_est, t_est = sample_remount_extrinsic(rng, rot_deg=rot_deg, trans_mm=18.0)

                for m in methods:
                    backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
                    backend.R_cam2flange = R_est.copy()
                    backend.t_cam2flange = t_est.copy()
                    backend.reset_travel_metrics()
                    sensor.reset_rng(seed=seed * 53 + int(rot_deg), noise_scale=1.0)
                    gt_pos, gt_yaw = backend.duck_gt_pose()

                    rec = run_large_angle_trial(m, rot_deg, seed, backend, sensor, R_est, t_est, gt_pos, gt_yaw)
                    all_rows.append(rec)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()

            # 打印该角度汇总
            sub = [r for r in all_rows if r["rot_init_deg"] == rot_deg]
            parts = []
            for m in methods:
                ms = [r for r in sub if r["method"] == m]
                sr = 100.0 * sum(r["success"] for r in ms) / max(len(ms), 1)
                ra = float(np.mean([r["rot_after_deg"] for r in ms]))
                parts.append(f"{m}={sr:5.1f}%({ra:4.1f}°)")
            print(f"[rot={rot_deg:5.1f}° | t={time.perf_counter()-t0:5.1f}s] " + " | ".join(parts), flush=True)

    print(f"\nDone {len(all_rows)} trials in {time.perf_counter()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()

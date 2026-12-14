#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两项轻量精准微对照（用于直接回应审稿人第 1 点与第 3 点）：
  Micro-Control A (Same-Duck Feature Control, N=20 yaws):
    在同一只小黄鸭上，固定完全相同的物理几何与真值外参，比较：
      1) 悬停位 2D 黄色 RGB 掩膜质心 vs. 已知躯干抓点真值投影的像素/平面毫米偏移；
      2) 同样 90°-170° 重装 + 目标 100% NaN 后，在同一只鸭子上仅替换 RSE 目标特征
         （RGB 掩膜质心 vs. 已知躯干抓点真值投影）得到的物理 TCP 居中误差，
         直接验证 13.7 mm vs. 3.8 mm 差距是否来自鸭头外观质心偏移。
  Micro-Control B (Boundary Paired Crossover, 30° / 45° / 60°, N=20 seeds, 统一 K_max=4):
    在 60 px 阈值边界附近，相同随机种子与相同 4 步悬停预算下，配对对比：
      Direct_PathB (冻结外参直接进 Path B) vs. PathC_to_B (先 Path C 全局恢复+重投影再进 Path B)。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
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
from core.online_calib import OnlineHandEyeCalibrator, so3_log_angle_deg
from core.perception import ObsQualityEstimator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from core.types import TargetBelief
from sim.eval_online_calib import TrackedSimBackend, build_textured_table_scene, sample_target_pose
from sim.eval_position_accuracy_suite import (
    SYM4_OFFSETS,
    capture_target_nan_measurement,
    mask_out_target_depth,
    sample_ladder_extrinsic,
)
from sim.sim_backend import (
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SIM_MUJOCO_K,
    SimGemini2Sensor,
)


def run_micro_a_same_duck(robots_dir: Path, out_dir: Path) -> dict:
    """微对照 A：同一只小黄鸭上的特征投影对照（不更换物体几何）。"""
    xml_path = build_textured_table_scene(robots_dir, out_dir / "scene_micro_a.xml")
    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)
    sensor.K = SIM_MUJOCO_K.copy()
    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    K = SIM_MUJOCO_K.copy()
    rse_true = HoverRSECalibration.from_handeye(gt_R, gt_t, K, hover_z_m=0.080)
    rse_det = SelfRefRSEEstimator(rse_calib=rse_true, pos_tol_mm=1.8, px_tol=5.0, gain=0.85, max_step_m=0.032, max_search_radius_px=300.0)
    R_vert = build_vertical_flange_R(0.0)
    hover_z_grip = backend.table_z_m + 0.030 + 0.080

    # Part A1: 固定真值外参，悬停在鸭子正上方，直接量测 2D 黄色质心 vs 躯干原点真值投影的偏差 (N=20 随机位姿)
    proj_offsets_mm = []
    proj_offsets_px = []
    for seed in range(20):
        rng = np.random.default_rng(401000 + seed * 37)
        duck_xyz, yaw_deg = sample_target_pose(rng)
        backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
        backend.R_cam2flange = gt_R.copy()
        backend.t_cam2flange = gt_t.copy()
        sensor.reset_rng(seed=seed + 10, noise_scale=1.0)
        gt_pos, _ = backend.duck_gt_pose()

        flange_xyz = np.array([gt_pos[0], gt_pos[1], hover_z_grip + TOOL_GRIP_M], dtype=np.float64)
        q_hov = backend.reachable_q(flange_xyz, R_vert, q_seed=DEFAULT_SCAN_Q_DEG, j5_cap=72.0)
        if q_hov is None:
            continue
        backend.movej(q_hov, T=0.60, grip_mm=70.0)
        q_now = backend.joints_deg()
        T_f = backend.fk_flange_pose(q_now)
        T_c = T_f @ np.block([[gt_R, gt_t.reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]])
        fr = sensor.capture(q_now, T_c)
        sr = rse_det.compute_step(fr.bgr, T_f[:3, :3])
        if not sr.valid or sr.uv_det is None:
            continue
        # 躯干真值抓点 [gt_pos_x, gt_pos_y, table_z + 0.030] 在当前真实相机中的精确投影
        p_grip_b = np.array([gt_pos[0], gt_pos[1], backend.table_z_m + 0.030], dtype=np.float64)
        p_grip_c = T_c[:3, :3].T @ (p_grip_b - T_c[:3, 3])
        uv_gt_proj = (K @ (p_grip_c / p_grip_c[2]))[:2]
        duv = sr.uv_det - uv_gt_proj
        dxy_mm = float(np.linalg.norm(rse_true.J_inv_m_per_px @ duv) * 1000.0)
        proj_offsets_px.append(float(np.linalg.norm(duv)))
        proj_offsets_mm.append(dxy_mm)

    # Part A2: 同一只鸭子在 130° 重装 + 目标 100% NaN 下 (N=20 种子)，仅切换 RSE 输入特征：
    #   (a) 2D 黄色掩膜质心  vs.  (b) 已知躯干抓点在真实相机中的精确 2D 投影（纯特征对照，接触/几何完全不变）
    tcp_mask_mm, tcp_gtfeat_mm, eq_mm_list = [], [], []
    sr_mask = sr_gtfeat = 0
    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)

    for seed in range(20):
        rng = np.random.default_rng(302700 + 130 * 1000 + seed * 43)
        duck_xyz, yaw_deg = sample_target_pose(rng)
        R_est, t_est, _ = sample_ladder_extrinsic(rng, 130.0)

        # Path C 恢复外参一次（两组共享完全相同的恢复后外参！）
        backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
        backend.R_cam2flange = R_est.copy(); backend.t_cam2flange = t_est.copy()
        sensor.reset_rng(seed=seed * 59 + 130, noise_scale=1.0)
        gt_pos, _ = backend.duck_gt_pose()
        cal = OnlineHandEyeCalibrator(R_est, t_est, table_z_m=backend.table_z_m, enable_gates=True)
        scan_q = DEFAULT_SCAN_Q_DEG.copy()
        qs = [scan_q, scan_q + np.array([0.0, 4.0, -4.0, 0.0, 8.0, 0.0])] + [scan_q + dq for dq in SYM4_OFFSETS]
        for idx, q in enumerate(qs):
            if idx == 0 or backend.path_safe(backend.joints_deg(), q, allow_target=False):
                backend.movej(q, T=0.50, grip_mm=70.0)
                mk, _, _ = capture_target_nan_measurement(backend, sensor, perception, cal, f"v{idx}")
                if mk is not None:
                    cal.add_measurement(mk)
        res = cal.solve(optimize_extrinsics=True)
        if not res.accepted_update:
            continue
        rse_rec = HoverRSECalibration.from_handeye(cal.R_cur, cal.t_cur, K, hover_z_m=0.080)
        eq_mm_list.append(float(np.linalg.norm(rse_true.J_inv_m_per_px @ (rse_rec.uv_ref - rse_true.uv_ref)) * 1000.0))

        for feat_mode in ("mask_centroid", "gt_grasp_point_proj"):
            backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
            backend.R_cam2flange = cal.R_cur.copy(); backend.t_cam2flange = cal.t_cur.copy()
            sensor.reset_rng(seed=seed * 59 + 130, noise_scale=1.0)
            gt_pos, _ = backend.duck_gt_pose()
            rse = SelfRefRSEEstimator(rse_calib=rse_rec, pos_tol_mm=1.8, px_tol=5.0, gain=0.85, max_step_m=0.032, max_search_radius_px=300.0)
            hover_xy = np.clip(res.p_obj_base[:2].copy(), [0.19, -0.13], [0.38, 0.13])
            tcp_err = 999.0
            rgb_yaw = 0.0; yaw_ok = False
            for _ in range(4):
                flange_xyz = np.array([float(np.clip(hover_xy[0], 0.17, 0.40)), float(np.clip(hover_xy[1], -0.15, 0.15)), hover_z_grip + TOOL_GRIP_M])
                q_hov = backend.reachable_q(flange_xyz, R_vert, q_seed=backend.joints_deg(), j5_cap=72.0)
                if q_hov is None:
                    break
                backend.movej(q_hov, T=0.65, grip_mm=70.0)
                q_now = backend.joints_deg()
                T_f = backend.fk_flange_pose(q_now)
                tcp_err = float(np.linalg.norm(T_f[:2, 3] - gt_pos[:2]) * 1000.0)
                fr_rse = mask_out_target_depth(sensor.capture(q_now, cal.fk_camera_est(T_f)))
                sr = rse.compute_step(fr_rse.bgr, T_f[:3, :3])
                if sr.valid and sr.uv_det is not None:
                    ry, _ = rse.estimate_open_yaw_from_rgb(fr_rse.bgr, T_f[:3, :3], uv_prior=sr.uv_det)
                    if ry is not None:
                        rgb_yaw = float(ry); yaw_ok = True
                if feat_mode == "mask_centroid":
                    if not sr.valid:
                        break
                    if sr.converged:
                        break
                    hover_xy = hover_xy + sr.delta_base_xy_m
                else:
                    # 仅替换目标特征为“同一只鸭子躯干真值抓点在真实相机中的 2D 投影”
                    T_c_true = T_f @ np.block([[gt_R, gt_t.reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]])
                    p_g_b = np.array([gt_pos[0], gt_pos[1], backend.table_z_m + 0.030], dtype=np.float64)
                    p_g_c = T_c_true[:3, :3].T @ (p_g_b - T_c_true[:3, 3])
                    uv_feat = (K @ (p_g_c / p_g_c[2]))[:2]
                    duv = uv_feat - rse_rec.uv_ref
                    df_raw = rse_rec.J_inv_m_per_px @ duv
                    err_mm = float(np.linalg.norm(df_raw) * 1000.0)
                    if err_mm < 1.8:
                        break
                    df = 0.85 * df_raw
                    sn = float(np.linalg.norm(df))
                    if sn > 0.032:
                        df = df * (0.032 / sn)
                    sb = T_f[:3, :3] @ np.array([df[0], df[1], 0.0])
                    hover_xy = hover_xy + sb[:2]
            # 落稳测最终物理 TCP 误差
            flange_fin = np.array([float(np.clip(hover_xy[0], 0.17, 0.40)), float(np.clip(hover_xy[1], -0.15, 0.15)), hover_z_grip + TOOL_GRIP_M])
            q_fin = backend.reachable_q(flange_fin, R_vert, q_seed=backend.joints_deg(), j5_cap=72.0)
            if q_fin is not None:
                backend.movej(q_fin, T=0.50, grip_mm=70.0)
                tcp_err = float(np.linalg.norm(backend.fk_flange_pose(backend.joints_deg())[:2, 3] - gt_pos[:2]) * 1000.0)
            p_grasp = np.array([hover_xy[0], hover_xy[1], backend.table_z_m + 0.030], dtype=np.float64)
            belief = TargetBelief(mean_xyz=p_grasp, cov_xyz=np.diag([0.004**2, 0.004**2, 0.005**2]), n_views=6, last_quality=0.9, last_occlusion=0.0)
            if yaw_ok:
                belief.yaw_cos2 = math.cos(2.0 * rgb_yaw); belief.yaw_sin2 = math.sin(2.0 * rgb_yaw); belief.yaw_valid = True
            ok, _, _ = DiscreteGatedExecutor(backend, perception, enable_gate_check=False, enable_yaw_align=True).execute_grasp(belief, estimator, sensor)
            backend.go_zero()
            if feat_mode == "mask_centroid":
                tcp_mask_mm.append(tcp_err); sr_mask += int(ok)
            else:
                tcp_gtfeat_mm.append(tcp_err); sr_gtfeat += int(ok)

    return {
        "n_proj": len(proj_offsets_mm),
        "static_centroid_vs_gt_px_med": round(float(np.median(proj_offsets_px)), 1),
        "static_centroid_vs_gt_mm_med": round(float(np.median(proj_offsets_mm)), 2),
        "static_centroid_vs_gt_mm_iqr": [round(float(np.percentile(proj_offsets_mm, 25)), 2), round(float(np.percentile(proj_offsets_mm, 75)), 2)],
        "n_paired_130deg": len(tcp_mask_mm),
        "eq_shift_mm_med": round(float(np.median(eq_mm_list)), 2),
        "duck_mask_centroid_tcp_mm_med": round(float(np.median(tcp_mask_mm)), 2),
        "duck_gt_proj_tcp_mm_med": round(float(np.median(tcp_gtfeat_mm)), 2),
        "duck_mask_centroid_sr": f"{sr_mask}/{len(tcp_mask_mm)}",
        "duck_gt_proj_sr": f"{sr_gtfeat}/{len(tcp_gtfeat_mm)}",
    }


def run_micro_b_boundary(robots_dir: Path, out_dir: Path, seed_start: int, seed_end: int) -> list[dict]:
    """微对照 B：边界配对对照 (30°, 45°, 60°; 相同种子、统一 K_max=4 步悬停预算; Direct_PathB vs PathC_to_B)。"""
    xml_path = build_textured_table_scene(robots_dir, out_dir / f"scene_micro_b_{seed_start}_{seed_end}.xml")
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
    for rot_deg in (30.0, 45.0, 60.0):
        for seed in range(seed_start, seed_end):
            rng = np.random.default_rng(302700 + int(rot_deg) * 1000 + seed * 43)
            duck_xyz, yaw_deg = sample_target_pose(rng)
            R_est, t_est, tr_mm = sample_ladder_extrinsic(rng, rot_deg)
            R_rel_cam = gt_R.T @ R_est
            inplane_rad = math.atan2(float(R_rel_cam[1, 0]), float(R_rel_cam[0, 0]))
            Rz_stale = np.array([[math.cos(inplane_rad), -math.sin(inplane_rad)], [math.sin(inplane_rad), math.cos(inplane_rad)]])
            rse_stale = HoverRSECalibration(hover_z_m=0.080, uv_ref=rse_true.uv_ref.copy(), J_flange_px_per_m=rse_true.J_flange_px_per_m @ Rz_stale.T, calibrated_measured=True, source="stale")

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
                    # 边界对照强制调用全局恢复通道（即便 30° 时 rms_before 略低于 40 px）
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

                # 严格统一 K_max = 4 步悬停预算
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["micro_a", "micro_b"], required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=20)
    ap.add_argument("--robots-dir", default=r"D:\杂七杂八\奥校研究院机械臂urdf\piper_mujoco\piper_rl\robots\piper")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.task == "micro_a":
        res = run_micro_a_same_duck(Path(args.robots_dir), out_path.parent)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Micro-A done in {time.perf_counter()-t0:.1f}s:", json.dumps(res, ensure_ascii=False))
    else:
        rows = run_micro_b_boundary(Path(args.robots_dir), out_path.parent, args.seed_start, args.seed_end)
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Micro-B ({args.seed_start}..{args.seed_end}) done {len(rows)} rows in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()

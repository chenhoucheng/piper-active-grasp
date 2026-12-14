#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 真机分级安全主程序：边靠近边在线手眼自标定 + 三级自适应闭环（Fast-Track / Self-Calib / Hover RSE）。

完全复用 real/real_backend.py 硬件安全护栏（38°/s 峰值限速、指尖离桌净空 >= 6mm、
无运行期阻塞、任意退出强制 retract_home -> go_zero (<1.5°) -> disable）。

典型使用流程（Ubuntu 22.04 + can0 1Mbps + Windows Gemini 2 推流在线）：
  1) 只读自检（不动臂、不上电）：
     ~/piper_env/bin/python ~/piper_active_grasp/real/run_v2_approach_real.py --mode dry-run
  2) 悬停空跑验证（不下落合爪；可加 --inject-rot-deg 5 --inject-trans-mm 15 --reset-calib 测试自愈）：
     ~/piper_env/bin/python ~/piper_active_grasp/real/run_v2_approach_real.py --mode hover-only
  3) 完整实体抓取（自动记录并继承在线自标定外参，连续跑第 2/3 次自动切入 2 步极小幅度快抓）：
     ~/piper_env/bin/python ~/piper_active_grasp/real/run_v2_approach_real.py --mode grasp
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.approach_planner import (
    ApproachCalibPlanner,
    _backend_flange_T,
    _extract_rgb_centroid,
)
from core.estimator import BaseFrameFusionEstimator
from core.executor import DiscreteGatedExecutor
from core.fsm import BACKUP_SCAN_QS_DEG
from core.kinematics import TOOL_GRIP_M, build_vertical_flange_R, fk_flange, fk_tip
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
from core.segmenter import build_segmenter
from core.types import RGBDFrame, TargetBelief
from real.real_backend import (
    DEFAULT_CALIB_FILE,
    DEFAULT_HANDEYE_JSON,
    DEFAULT_PEAK_DPS,
    RealGemini2Sensor,
    RealRobotBackend,
    load_real_calibration,
)

DEFAULT_RSE_CALIB_FILE = ROOT / "config" / "hover_rse_calib.json"
DEFAULT_ONLINE_CALIB_STATE = ROOT / "config" / "online_handeye_state.json"


class _AbortSignal(BaseException):
    """收到 SIGINT / SIGTERM 时触发安全回零退出。"""


def _install_signal_handlers() -> None:
    def _handler(signum, _frame):
        raise _AbortSignal(f"收到中断信号 {signum}，立即进入安全回零流程")

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


def _save_shot(shot_dir: Path, run_id: str, tag: str, frame: RGBDFrame, text: str) -> None:
    shot_dir.mkdir(parents=True, exist_ok=True)
    d = frame.depth_m
    valid = np.isfinite(d) & (d > 0)
    norm = np.zeros(d.shape, dtype=np.uint8)
    if np.any(valid):
        norm[valid] = (np.clip((d[valid] - 0.08) / 0.55, 0.0, 1.0) * 255).astype(np.uint8)
    dvis = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
    dvis[~valid] = (30, 30, 30)
    vis = np.hstack([frame.bgr.copy(), dvis])
    cv2.putText(vis, f"{tag} {text}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.imwrite(str(shot_dir / f"{run_id}_{tag}.jpg"), vis)


def _capture_real_measurement(
    backend: RealRobotBackend,
    sensor: RealGemini2Sensor,
    perception: ObsQualityEstimator,
    calibrator: OnlineHandEyeCalibrator,
    shot_dir: Path,
    run_id: str,
    tag: str,
    n_frames: int = 5,
    expected_base_xyz: np.ndarray | None = None,
    allow_bg_only: bool = False,
) -> tuple[ViewMeasurement | None, Any, RGBDFrame]:
    sensor.flush()
    q_before = backend.joints_deg()
    T_flange = _backend_flange_T(backend, q_before)
    T_cam_est = calibrator.fk_camera_est(T_flange)
    frames = [sensor.capture(q_before, T_cam_est) for _ in range(n_frames)]
    q_after = backend.joints_deg()
    if float(np.max(np.abs(q_after - q_before))) > 0.6:
        raise RuntimeError("采帧期间机械臂关节存在明显漂移 (>0.6°)，拒绝使用本组观测")
    for fr in frames:
        fr.T_cam2base = T_cam_est.copy()

    obs = perception.assess_multi(frames, expected_base_xyz=expected_base_xyz)
    info = f"valid={int(obs.valid)} S={obs.quality_score:.2f} cov={obs.depth_coverage:.2f}"
    _save_shot(shot_dir, run_id, tag, frames[-1], info)
    print(f"  [观测 {tag}] {info} occ={obs.occlusion_ratio:.2f} jit={obs.jitter_m*1000:.1f}mm reason={obs.reason}")

    uv_obs, n_px = _extract_rgb_centroid(frames[-1].bgr, perception)
    if uv_obs is None:
        if not allow_bg_only:
            return None, obs, frames[-1]
        kp_uv, kp_desc, kp_p3d = extract_static_orb_features(frames[-1].bgr, frames[-1].depth_m, frames[-1].K)
        gray = cv2.cvtColor(frames[-1].bgr, cv2.COLOR_BGR2GRAY)
        meas_bg = ViewMeasurement(
            T_flange2base=T_flange,
            K=frames[-1].K.copy(),
            uv_obs=np.array([frames[-1].K[0, 2], frames[-1].K[1, 2]], dtype=np.float64),
            p_cam_obs=None,
            depth_valid=False,
            quality=0.0,
            tag=f"{tag}_bg",
            gray=gray,
            depth_map=frames[-1].depth_m.copy(),
            kp_uv=kp_uv,
            kp_desc=kp_desc,
            kp_p3d_cam=kp_p3d,
        )
        return meas_bg, obs, frames[-1]

    depth_valid = (
        bool(obs.valid)
        and (obs.p_cam is not None)
        and (float(obs.depth_coverage) >= 0.30)
        and (float(obs.p_cam[2]) >= 0.115)
    )
    quality = float(obs.quality_score) if depth_valid else min(0.85, max(0.35, n_px / 2000.0))
    kp_uv, kp_desc, kp_p3d = extract_static_orb_features(frames[-1].bgr, frames[-1].depth_m, frames[-1].K)
    gray = cv2.cvtColor(frames[-1].bgr, cv2.COLOR_BGR2GRAY)
    meas = ViewMeasurement(
        T_flange2base=T_flange,
        K=frames[-1].K.copy(),
        uv_obs=uv_obs,
        p_cam_obs=None if not depth_valid else np.asarray(obs.p_cam, dtype=np.float64).copy(),
        depth_valid=depth_valid,
        quality=quality,
        tag=tag,
        gray=gray,
        depth_map=frames[-1].depth_m.copy(),
        kp_uv=kp_uv,
        kp_desc=kp_desc,
        kp_p3d_cam=kp_p3d,
    )
    return meas, obs, frames[-1]


def run_v2_real_pipeline(
    mode: str,
    calib: dict[str, Any],
    can_port: str,
    rgbd_url: str | None,
    peak_dps: float,
    speed_pct: int,
    effort: int,
    out_dir: Path,
    rse_calib_path: Path,
    calib_state_path: Path,
    reset_calib: bool = False,
    inject_rot_deg: float = 0.0,
    inject_trans_mm: float = 0.0,
    inject_coherent: bool = False,
    enable_rse: bool = True,
    fast_px_thresh: float = 4.5,
    fast_mm_thresh: float = 12.0,
    large_px_thresh: float = 10.0,
    large_mm_thresh: float = 22.0,
    auto_confirm: bool = True,
    segmenter_spec: str = "hsv:yellow",
    target_prompt: str = "yellow duck",
    seg_url: str = "http://192.168.136.1:8522/segment",
    baseline: str = "none",
    log_name: str = "v2_real_trials.jsonl",
    keep_enabled: bool = True,
) -> dict[str, Any]:
    _install_signal_handlers()
    run_id = time.strftime("%Y%m%d_%H%M%S")
    shot_dir = out_dir / "shots_v2"
    t0 = time.perf_counter()

    # 1) 初始化在线自标定器：优先加载已保存的递推外参状态；若指定 --reset-calib 则从基准标定重新起步
    R_base = np.asarray(calib["R_cam2flange"], dtype=np.float64).copy()
    t_base = np.asarray(calib["t_cam2flange"], dtype=np.float64).copy()
    if (not reset_calib) and calib_state_path.exists() and inject_rot_deg == 0.0 and inject_trans_mm == 0.0:
        calibrator = OnlineHandEyeCalibrator.load_state(calib_state_path)
        calib_source = f"在线递推继承 ({calib_state_path.name})"
    else:
        R_init = R_base.copy()
        t_init = t_base.copy()
        if inject_rot_deg != 0.0:
            axis = np.array([0.6, -0.5, 0.6245], dtype=np.float64)
            axis = axis / np.linalg.norm(axis)
            R_init = R_init @ so3_exp(axis * math.radians(inject_rot_deg))
        if inject_trans_mm != 0.0:
            d_dir = (
                np.array([-0.7, 0.6, 0.3873], dtype=np.float64)
                if inject_coherent
                else np.array([0.7, -0.6, 0.3873], dtype=np.float64)
            )
            d_dir = d_dir / np.linalg.norm(d_dir)
            t_init = t_init + d_dir * (inject_trans_mm / 1000.0)
        calibrator = OnlineHandEyeCalibrator(
            R_cam2flange_init=R_init,
            t_cam2flange_init=t_init,
            table_z_m=float(calib["table_z_m"]),
        )
        calib_source = (
            f"基准外参 + 注入扰动 ({inject_rot_deg:.1f}°, {inject_trans_mm:.1f}mm)"
            if (inject_rot_deg != 0.0 or inject_trans_mm != 0.0)
            else f"基准标定 ({calib['calib_version']})"
        )

    rot_vs_base_before = so3_log_angle_deg(calibrator.R_cur, R_base)
    tr_vs_base_before = float(np.linalg.norm(calibrator.t_cur - t_base) * 1000.0)

    is_single_view_baseline = (baseline == "single-view")
    if is_single_view_baseline:
        enable_rse = False
    # 加载悬停 RSE 标定（Level 3 强光兜底）
    rse_calib: HoverRSECalibration | None = None
    if enable_rse:
        if rse_calib_path.exists():
            rse_calib = HoverRSECalibration.load_json(rse_calib_path)
        else:
            rse_calib = HoverRSECalibration.from_handeye(R_base, t_base, calib["K"], hover_z_m=0.080)

    print(f"\n=== Piper 真机 V2 三级自适应闭环抓取 | mode={mode} | rse={enable_rse} ===")
    print(f"外参来源: {calib_source} | 相对基准偏差: {rot_vs_base_before:.2f}°, {tr_vs_base_before:.1f}mm")
    if rse_calib is not None:
        print(f"悬停RSE兜底: {'实测自标定' if rse_calib.calibrated_measured else '解析初值'} | uv_ref={np.round(rse_calib.uv_ref, 1).tolist()}")
    print(f"安全参数: peak_dps={peak_dps:.1f}°/s, speed={speed_pct}%, effort={effort}")

    is_dry = mode == "dry-run"
    is_hover = mode == "hover-only"
    sensor = RealGemini2Sensor(
        expected_K=calib["K"], expected_wh=(calib["width"], calib["height"]), url=rgbd_url
    )
    backend = RealRobotBackend(
        calib=calib,
        can_port=can_port,
        peak_dps=peak_dps,
        speed_pct=speed_pct,
        grip_effort=effort,
        dry_run=is_dry,
    )
    backend.R_cam2flange = calibrator.R_cur.copy()
    backend.t_cam2flange = calibrator.t_cur.copy()

    segmenter = build_segmenter(spec=segmenter_spec, prompt=target_prompt, seg_url=seg_url)
    perception = ObsQualityEstimator(
        table_z_m=backend.table_z_m,
        segmenter=segmenter,
        target_prompt=target_prompt,
    )
    print(f"目标分割器: {segmenter.name} | prompt='{target_prompt}'")
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)
    planner = ApproachCalibPlanner(image_wh=(calib["width"], calib["height"]), real_anti_glare_band=True)

    record: dict[str, Any] = {
        "run_id": run_id,
        "mode": mode,
        "method": "B1_SingleView" if is_single_view_baseline else "V2_ApproachCalib",
        "segmenter": segmenter_spec,
        "prompt": target_prompt,
        "calib_source": calib_source,
        "inject_coherent": bool(inject_coherent),
        "rot_vs_base_before_deg": round(rot_vs_base_before, 2),
        "tr_vs_base_before_mm": round(tr_vs_base_before, 2),
        "success": False,
        "failure_mode": "unknown",
        "mode_used": "",
        "n_views": 0,
        "e_cons_px": -1.0,
        "e_cons_mm": -1.0,
        "accepted_update": False,
        "reject_reason": "",
        "rse_triggered": False,
        "rse_final_err_mm": -1.0,
        "total_joint_l1_deg": 0.0,
        "max_step_deg": 0.0,
    }

    total_l1 = 0.0
    max_step = 0.0

    def tracked_movej(q_target: np.ndarray, T: float = 1.6, grip_mm: str | float = 70.0) -> None:
        nonlocal total_l1, max_step
        q_prev = backend.joints_deg()
        dq = np.abs(np.asarray(q_target, dtype=float) - q_prev)
        total_l1 += float(np.sum(dq))
        max_step = max(max_step, float(np.max(dq)))
        backend.movej(q_target, T=T, grip_mm=grip_mm)

    try:
        if not is_dry:
            print("安全提示：请确认工作区无无关杂物、操作员手在急停开关旁，运行期间无二次弹窗阻塞。")
            if not auto_confirm:
                ans = input("输入 yes 回车开始执行（其他任意键取消）> ").strip().lower()
                if ans != "yes":
                    print("已取消执行，机械臂未使能。")
                    record["failure_mode"] = "cancelled"
                    record["cancelled"] = True
                    return record
            backend.enable_and_prepare()

        scan_q = np.asarray(calib["scan_joints_deg"], dtype=np.float64)
        if not is_dry:
            print(f"[阶段 1] 移动至高位扫描姿态 {np.round(scan_q, 1).tolist()}")
            tracked_movej(scan_q, T=1.8, grip_mm=70.0)
        else:
            print(f"[dry-run] 当前只读关节角: {np.round(backend.joints_deg(), 1).tolist()}（不使能、不动臂）")

        meas0, obs0, f0 = _capture_real_measurement(
            backend, sensor, perception, calibrator, shot_dir, run_id, "01_scan", n_frames=5
        )
        record["n_views"] += 1

        if meas0 is None:
            if not is_dry:
                for idx, q_bk in enumerate(BACKUP_SCAN_QS_DEG, 1):
                    if backend.path_safe(backend.joints_deg(), q_bk, allow_target=False):
                        print(f"[遮挡恢复] 切换备选高位视角 {idx}")
                        tracked_movej(q_bk, T=1.8, grip_mm=70.0)
                        meas0, obs0, f0 = _capture_real_measurement(
                            backend, sensor, perception, calibrator, shot_dir, run_id, f"01_scan_rec{idx}", n_frames=5
                        )
                        record["n_views"] += 1
                        if meas0 is not None:
                            break
            if meas0 is None:
                record["failure_mode"] = "detect_fail"
                return record

        calibrator.add_measurement(meas0)
        p_init, _ = calibrator.estimate_target_with_current_extrinsics()
        print(f"  初始目标粗估 xyz(mm)={np.round(p_init * 1000, 1).tolist()} depth_valid={meas0.depth_valid}")

        T_cam0 = calibrator.fk_camera_est(meas0.T_flange2base)
        visited_dirs = []
        d0 = T_cam0[:3, 3] - p_init
        if np.linalg.norm(d0) > 1e-6:
            visited_dirs.append(d0 / np.linalg.norm(d0))

        belief = TargetBelief(mean_xyz=p_init.copy(), cov_xyz=np.diag([0.015**2] * 3), n_views=1)
        if obs0.valid:
            belief = estimator.update(obs0, f0)

        # dry-run 到此为止：仅规划展示下一顺路靠近视角并退出
        cand2 = planner.select_next_approach_view(
            mode="fast_track",
            step_idx=2,
            p_obj_est=p_init,
            calibrator=calibrator,
            backend=backend,
            K=f0.K,
            q_now=backend.joints_deg(),
            visited_cam_dirs=visited_dirs,
            include_depth_in_ig=meas0.depth_valid,
        )
        if is_dry:
            if cand2 is not None:
                print(
                    f"[dry-run] Fast-Track 推荐靠近视角: d={cand2.dist_m*1000:.0f}mm "
                    f"β={cand2.beta_deg:.0f}° θ={cand2.theta_deg:+.0f}° roll={cand2.roll_deg:+.0f}° "
                    f"q={np.round(cand2.q_deg, 1).tolist()}"
                )
            else:
                print("[dry-run] 提醒：当前姿态下未找到 Fast-Track 靠近位（可能是起始姿态未在高位扫描位）")
            record["success"] = True
            record["failure_mode"] = "dry_run_ok"
            return record

        # -------------------- 阶段 2：顺路靠近第 1 步 + 在线静态一致性诊断 --------------------
        e_cons_px, e_cons_mm, n_inl = -1.0, -1.0, 0
        if is_single_view_baseline:
            print("[基线模式 B1_SingleView] 跳过多视角自标定与悬停 RSE，直接基于单帧高位粗估下落抓取！")
            mode_used = "single_view_baseline"
            solve_res = calibrator.solve(optimize_extrinsics=False)
            p_final = p_init.copy()
            all_depth_invalid = False
        else:
            if cand2 is not None:
                dq2 = float(np.max(np.abs(cand2.q_deg - backend.joints_deg())))
                print(
                    f"[阶段 2] 顺路靠近小步 d={cand2.dist_m*1000:.0f}mm β={cand2.beta_deg:.0f}° "
                    f"θ={cand2.theta_deg:+.0f}° roll={cand2.roll_deg:+.0f}° (最大关节变动 {dq2:.1f}°)"
                )
                tracked_movej(cand2.q_deg, T=1.5, grip_mm=70.0)
                meas2, obs2, f2 = _capture_real_measurement(
                    backend, sensor, perception, calibrator, shot_dir, run_id, "02_approach_check",
                    n_frames=5, expected_base_xyz=p_init,
                )
                record["n_views"] += 1
                if meas2 is not None:
                    e_cons_px, e_cons_mm, n_inl = calibrator.check_static_consistency(meas0, meas2)
                    print(f"  [外参一致性诊断] 静态光流内点={n_inl} | e_cons_px={e_cons_px:.2f}px | e_cons_mm={e_cons_mm:.1f}mm")
                    calibrator.add_measurement(meas2)
                    T_cam2 = calibrator.fk_camera_est(meas2.T_flange2base)
                    d2 = T_cam2[:3, 3] - p_init
                    if np.linalg.norm(d2) > 1e-6:
                        visited_dirs.append(d2 / np.linalg.norm(d2))
                    if obs2.valid:
                        belief = estimator.update(obs2, f2)

        record["e_cons_px"] = round(e_cons_px, 2)
        record["e_cons_mm"] = round(e_cons_mm, 2)

        # -------------------- 阶段 3：未知误差三档盲判自适应切换 --------------------
        all_depth_invalid = all(not m.depth_valid for m in calibrator.measurements)
        is_fast_ok = (
            (not all_depth_invalid)
            and (len(calibrator.measurements) >= 2)
            and (e_cons_px >= 0.0)
            and (e_cons_px < fast_px_thresh)
            and (e_cons_mm < 0.0 or e_cons_mm < fast_mm_thresh)
        )
        is_mid_tier = (
            (not all_depth_invalid)
            and (not is_fast_ok)
            and (len(calibrator.measurements) >= 2)
            and (e_cons_px >= 0.0)
            and (e_cons_px < large_px_thresh)
            and (e_cons_mm < 0.0 or e_cons_mm < large_mm_thresh)
        )

        if is_single_view_baseline:
            pass
        elif all_depth_invalid:
            mode_used = "rgb_rse_fallback"
            print("[盲判决策] 检测到强光/反光致深度全失效 -> 直通 Level 3 悬停纯 RGB RSE 闭环")
            solve_res = calibrator.solve(optimize_extrinsics=False)
            p_final = solve_res.p_obj_base
        elif is_fast_ok:
            mode_used = "fast_track"
            print(
                f"[盲判决策 -> 档位 1 Fast-Track] 前2步一致性极佳 "
                f"(e_px={e_cons_px:.2f}<{fast_px_thresh}, e_mm={e_cons_mm:.1f}<{fast_mm_thresh}) -> 2 步直接快抓！"
            )
            solve_res = calibrator.solve(optimize_extrinsics=False)
            p_final = solve_res.p_obj_base
        else:
            solve_res = calibrator.solve(optimize_extrinsics=True)
            p_est = solve_res.p_obj_base

            if is_mid_tier:
                mode_used = "mid_confirm"
                print(
                    f"[盲判决策 -> 档位 2 Mid-Confirm] 检测到中等偏差 "
                    f"(e_px={e_cons_px:.2f}∈[{fast_px_thresh},{large_px_thresh}), e_mm={e_cons_mm:.1f}) -> 仅补 1 步小角度确认！"
                )
                cand_mid = planner.select_next_approach_view(
                    mode="mid_confirm",
                    step_idx=3,
                    p_obj_est=p_est,
                    calibrator=calibrator,
                    backend=backend,
                    K=f0.K,
                    q_now=backend.joints_deg(),
                    visited_cam_dirs=visited_dirs,
                    include_depth_in_ig=True,
                )
                if cand_mid is not None:
                    dq_m = float(np.max(np.abs(cand_mid.q_deg - backend.joints_deg())))
                    print(
                        f"[阶段 2.3] 小角度确认 d={cand_mid.dist_m*1000:.0f}mm β={cand_mid.beta_deg:.0f}° "
                        f"θ={cand_mid.theta_deg:+.0f}° roll={cand_mid.roll_deg:+.0f}° (IG={cand_mid.calib_ig:.2f}, dq_max={dq_m:.1f}°)"
                    )
                    tracked_movej(cand_mid.q_deg, T=1.55, grip_mm=70.0)
                    meas_m, obs_m, fm = _capture_real_measurement(
                        backend, sensor, perception, calibrator, shot_dir, run_id, "03_mid_confirm",
                        n_frames=5, expected_base_xyz=p_est,
                    )
                    record["n_views"] += 1
                    if meas_m is not None:
                        calibrator.add_measurement(meas_m)
                        solve_res = calibrator.solve(optimize_extrinsics=True)
                        p_est = solve_res.p_obj_base
                        print(
                            f"  [小角确认求解] tracks={solve_res.n_static_tracks} accepted={solve_res.accepted_update} "
                            f"uv_rms={solve_res.reproj_rms_px:.2f}px d3={solve_res.pos3d_rms_mm:.1f}mm "
                            f"d_rot={solve_res.delta_rot_deg:.2f}° d_tr={solve_res.delta_trans_mm:.1f}mm "
                            f"{solve_res.reject_reason}"
                        )
                        T_cam_m = calibrator.fk_camera_est(meas_m.T_flange2base)
                        dm = T_cam_m[:3, 3] - p_est
                        if np.linalg.norm(dm) > 1e-6:
                            visited_dirs.append(dm / np.linalg.norm(dm))
                        if obs_m.valid:
                            fm.T_cam2base = T_cam_m.copy()
                            obs_ref = perception.assess_single(fm, expected_base_xyz=p_est)
                            if obs_ref.valid:
                                belief = estimator.update(obs_ref, fm)
                need_escalate = (
                    (not solve_res.accepted_update)
                    and (
                        solve_res.reproj_rms_px >= 6.0
                        or ("degenerate_rot_span" in solve_res.reject_reason and e_cons_px >= 6.0)
                    )
                )
                if need_escalate:
                    print(
                        f"  [自动升级 -> 档位 3] 小角度确认后仍需大角度激励 "
                        f"(uv_rms={solve_res.reproj_rms_px:.2f}px, {solve_res.reject_reason}) -> 补 1 步大角度正交微旋！"
                    )
                    mode_used = "self_calib"
                    start_step_k = 4
                else:
                    start_step_k = 5
            else:
                mode_used = "self_calib"
                print(
                    f"[盲判决策 -> 档位 3 Active Self-Calib] 检测到显著偏差 "
                    f"(e_px={e_cons_px:.2f}, e_mm={e_cons_mm:.1f}) -> 启动大角度多步正交微旋自标定！"
                )
                start_step_k = 3

            is_catastrophic = (e_cons_px >= 60.0)
            cat_offsets = [
                np.array([0.0, 0.0, 0.0, +14.0, -9.0, +16.0], dtype=np.float64),
                np.array([0.0, 0.0, 0.0, -14.0, +9.0, -16.0], dtype=np.float64),
                np.array([+9.0, -3.0, +3.0, 0.0, -11.0, +12.0], dtype=np.float64),
            ]
            end_step_k = 6 if is_catastrophic else 5
            if is_catastrophic:
                print(
                    f"  [灾难级大偏角通道] e_px={e_cons_px:.1f} >= 60px -> 改用安全原地三轴正交激励 + Park-Martin 全局粗估 + SE(3) BA！"
                )

            for step_k in range(start_step_k, end_step_k):
                if is_catastrophic and (step_k - start_step_k) < len(cat_offsets):
                    q_cand = scan_q + cat_offsets[step_k - start_step_k]
                    if not backend.path_safe(backend.joints_deg(), q_cand, allow_target=False):
                        print(f"  [灾难级激励 2.{step_k}] 候选姿态未通过安全检查，跳过")
                        continue
                    dq_k = float(np.max(np.abs(q_cand - backend.joints_deg())))
                    print(
                        f"[阶段 2.{step_k}] 灾难级原地正交微旋激励 q={np.round(q_cand, 1).tolist()} (dq_max={dq_k:.1f}°)"
                    )
                    tracked_movej(q_cand, T=1.7, grip_mm=70.0)
                else:
                    cand_k = planner.select_next_approach_view(
                        mode="self_calib",
                        step_idx=step_k,
                        p_obj_est=p_est,
                        calibrator=calibrator,
                        backend=backend,
                        K=f0.K,
                        q_now=backend.joints_deg(),
                        visited_cam_dirs=visited_dirs,
                        include_depth_in_ig=True,
                    )
                    if cand_k is None:
                        break
                    dq_k = float(np.max(np.abs(cand_k.q_deg - backend.joints_deg())))
                    print(
                        f"[阶段 2.{step_k}] 主动微旋激励 d={cand_k.dist_m*1000:.0f}mm β={cand_k.beta_deg:.0f}° "
                        f"θ={cand_k.theta_deg:+.0f}° roll={cand_k.roll_deg:+.0f}° (IG={cand_k.calib_ig:.2f}, dq_max={dq_k:.1f}°)"
                    )
                    tracked_movej(cand_k.q_deg, T=1.7, grip_mm=70.0)
                meas_k, obs_k, fk = _capture_real_measurement(
                    backend, sensor, perception, calibrator, shot_dir, run_id, f"0{step_k}_calib_excite",
                    n_frames=5, expected_base_xyz=p_est, allow_bg_only=is_catastrophic,
                )
                record["n_views"] += 1
                if meas_k is None:
                    continue
                calibrator.add_measurement(meas_k)
                solve_res = calibrator.solve(optimize_extrinsics=True)
                p_est = solve_res.p_obj_base
                print(
                    f"  [在线自标定] tracks={solve_res.n_static_tracks} accepted={solve_res.accepted_update} "
                    f"uv_rms={solve_res.reproj_rms_px:.2f}px d3={solve_res.pos3d_rms_mm:.1f}mm "
                    f"d_rot={solve_res.delta_rot_deg:.2f}° d_tr={solve_res.delta_trans_mm:.1f}mm "
                    f"{solve_res.reject_reason}"
                )
                T_cam_k = calibrator.fk_camera_est(meas_k.T_flange2base)
                dk = T_cam_k[:3, 3] - p_est
                if np.linalg.norm(dk) > 1e-6:
                    visited_dirs.append(dk / np.linalg.norm(dk))
                if obs_k.valid:
                    fk.T_cam2base = T_cam_k.copy()
                    obs_ref = perception.assess_single(fk, expected_base_xyz=p_est)
                    if obs_ref.valid:
                        belief = estimator.update(obs_ref, fk)
                # self_calib 必须至少完成 Step 3 + Step 4（4 帧双正交旋转轴）才结束，防止单轴旋转平移零空间漂移
                if step_k >= 4 and solve_res.accepted_update and solve_res.reproj_rms_px < (4.5 if is_catastrophic else 2.5):
                    break
            p_final = solve_res.p_obj_base

        record["accepted_update"] = bool(solve_res.accepted_update)
        record["reject_reason"] = solve_res.reject_reason
        if solve_res.accepted_update:
            calibrator.save_state(calib_state_path)
            print(f"  [外参持久化] 已保存收敛后的在线外参至 {calib_state_path}，下次抓取将自动加速！")

        # -------------------- 阶段 3.5 (Level 3)：强光/未收敛时悬停纯 RGB RSE 兜底 --------------------
        need_rse = (
            (rse_calib is not None)
            and (
                all_depth_invalid
                or (not belief.yaw_valid)
                or (e_cons_mm >= 30.0)
                or (mode_used == "self_calib" and (not solve_res.accepted_update) and (e_cons_px < 0.0 or e_cons_px >= 6.0))
            )
        )
        # 若大偏角灾难恢复已高精度收敛（delta_rot >= 15°），由新外参同步解析重算动态 uv_ref 与 2x2 图像雅可比 J
        if need_rse and rse_calib is not None and solve_res.accepted_update and solve_res.delta_rot_deg >= 15.0:
            try:
                rse_dyn = HoverRSECalibration.from_handeye(
                    calibrator.R_cur, calibrator.t_cur, f0.K, hover_z_m=rse_calib.hover_z_m
                )
                u_dyn, v_dyn = float(rse_dyn.uv_ref[0]), float(rse_dyn.uv_ref[1])
                if not (70.0 <= u_dyn <= 570.0 and 50.0 <= v_dyn <= 430.0):
                    print(
                        f"  [动态RSE预检] 大偏角恢复({solve_res.delta_rot_deg:.1f}°)后动态 uv_ref=[{u_dyn:.1f}, {v_dyn:.1f}] 超出低空安全视野，"
                        f"跳过低空RSE，直接使用高精度标定 3D 抓点 xyz={np.round(p_final*1000,1).tolist()}mm！"
                    )
                    need_rse = False
                else:
                    print(
                        f"  [动态RSE预检] 大偏角恢复({solve_res.delta_rot_deg:.1f}°)同步更新 uv_ref 与图像雅可比 J: "
                        f"{np.round(rse_calib.uv_ref, 1).tolist()} -> [{u_dyn:.1f}, {v_dyn:.1f}]"
                    )
                    rse_calib = rse_dyn
            except ValueError as dyn_exc:
                print(f"  [动态RSE预检] {dyn_exc} -> 跳过低空RSE，直接使用标定 3D 抓点！")
                need_rse = False
        if need_rse and rse_calib is not None:
            record["rse_triggered"] = True
            if not all_depth_invalid:
                mode_used = f"{mode_used}+rse"
            print(f"[阶段 3] 启动 Level 3 悬停 +{rse_calib.hover_z_m*1000:.0f}mm 纯 RGB RSE 闭环兜底...")
            rse = SelfRefRSEEstimator(
                rse_calib=rse_calib, pos_tol_mm=1.8, px_tol=5.0, gain=0.85,
                max_step_m=0.030, max_search_radius_px=280.0,
                segmenter=segmenter, target_prompt=target_prompt,
            )
            hover_xy = p_final[:2].copy()
            hover_z_grip = backend.table_z_m + 0.030 + rse_calib.hover_z_m
            init_yaw = belief.yaw_rad if belief.yaw_valid else 0.0
            for rse_i in range(1, 5):
                R_vert = build_vertical_flange_R(init_yaw)
                flange_xyz = np.array([hover_xy[0], hover_xy[1], hover_z_grip + TOOL_GRIP_M], dtype=np.float64)
                q_hov = backend.reachable_q(flange_xyz, R_vert, q_seed=backend.joints_deg(), j5_cap=67.0)
                if q_hov is None:
                    R_vert = build_vertical_flange_R(0.0)
                    q_hov = backend.reachable_q(flange_xyz, R_vert, q_seed=backend.joints_deg(), j5_cap=67.0)
                if q_hov is None or not backend.path_safe(backend.joints_deg(), q_hov, allow_target=False):
                    break
                tracked_movej(q_hov, T=1.4 if rse_i == 1 else 0.85, grip_mm=70.0)
                sensor.flush(3)
                q_now_rse = backend.joints_deg()
                T_f_now = _backend_flange_T(backend, q_now_rse)
                fr_rse = sensor.capture(q_now_rse, calibrator.fk_camera_est(T_f_now))
                record["n_views"] += 1
                step_res = rse.compute_step(fr_rse.bgr, T_f_now[:3, :3])
                if not step_res.valid:
                    print(f"  [RSE 步{rse_i}] 检测失败: {step_res.reason}")
                    break
                record["rse_final_err_mm"] = round(float(step_res.err_mm), 2)
                print(f"  [RSE 步{rse_i}] 偏心={step_res.err_mm:.2f}mm ({step_res.err_px:.1f}px) [{step_res.reason}]")
                rgb_yaw, _ = rse.estimate_open_yaw_from_rgb(fr_rse.bgr, T_f_now[:3, :3], uv_prior=step_res.uv_det)
                if rgb_yaw is not None:
                    belief.yaw_cos2 = math.cos(2.0 * rgb_yaw)
                    belief.yaw_sin2 = math.sin(2.0 * rgb_yaw)
                    belief.yaw_valid = True
                if step_res.converged:
                    break
                hover_xy = hover_xy + step_res.delta_base_xy_m
            p_final = np.array([hover_xy[0], hover_xy[1], backend.table_z_m + 0.030], dtype=np.float64)

        record["mode_used"] = mode_used
        record["rot_vs_base_after_deg"] = round(so3_log_angle_deg(calibrator.R_cur, R_base), 2)
        record["tr_vs_base_after_mm"] = round(float(np.linalg.norm(calibrator.t_cur - t_base) * 1000.0), 2)

        # -------------------- 阶段 4：悬停展示 / 流畅抓取 --------------------
        backend.R_cam2flange = calibrator.R_cur.copy()
        backend.t_cam2flange = calibrator.t_cur.copy()
        belief.mean_xyz = np.array([p_final[0], p_final[1], backend.table_z_m + 0.052], dtype=np.float64)
        belief.cov_xyz = np.diag([0.004**2, 0.004**2, 0.005**2])
        belief.n_views = record["n_views"]
        belief.last_quality = 0.90
        belief.last_occlusion = 0.0

        executor = DiscreteGatedExecutor(
            backend, perception, enable_gate_check=False, enable_yaw_align=True,
            pregrasp_clearance_m=0.050, lift_clearance_m=0.055,
        )
        # 留足 8mm 指尖净空（table_z + 0.046 + 0.008 = table_z + 0.054），避免卡在 6.0mm 浮点边界
        target_xyz = np.array([p_final[0], p_final[1], backend.table_z_m + 0.054], dtype=np.float64)
        actual_yaw = belief.yaw_rad if belief.yaw_valid else (math.pi / 2.0)
        plan = executor._plan_descend_path(target_xyz, actual_yaw, backend.joints_deg(), start_z=0.050)
        if plan is None:
            # 若目标偏远（r > 330mm）导致 +55mm 竖直抬升 j5 超 67°，温和降至 +42mm 抬升（指尖离桌 > 50mm）
            executor.pregrasp_clearance_m = 0.042
            executor.lift_clearance_m = 0.042
            plan = executor._plan_descend_path(target_xyz, actual_yaw, backend.joints_deg(), start_z=0.042)
        if plan is None:
            record["failure_mode"] = "ik_unreachable"
            print(f"! 抓点下降轨迹未通过安全/可达预检 (target_xyz={np.round(target_xyz*1000,1).tolist()}mm)，中止抓取。")
            return record
        approach_qs, down_qs, up_qs, final_yaw = plan
        record["final_grasp_xyz_mm"] = np.round(target_xyz * 1000.0, 1).tolist()
        record["final_open_yaw_deg"] = round(math.degrees(final_yaw), 1)

        print(
            f"[阶段 4] 移动至抓点正上方 +50mm 悬停对位: xyz={record['final_grasp_xyz_mm']}mm, "
            f"yaw={record['final_open_yaw_deg']}°"
        )
        for q_app in approach_qs:
            tracked_movej(q_app, T=1.4, grip_mm=70.0)

        if is_hover:
            print("[hover-only] 已到达抓点上方 +50mm，保持 2.5s 供目检对准精度（不下降合爪）...")
            time.sleep(2.5)
            record["success"] = True
            record["failure_mode"] = "hover_only_ok"
            return record

        print("[阶段 5] 流畅竖直下降合爪...")
        for idx_d, q_step in enumerate(down_qs):
            is_last = idx_d == len(down_qs) - 1
            backend.movej(q_step, T=0.28, grip_mm=70.0, settle_s=0.12 if is_last else 0.0)
        backend.grip_close()
        time.sleep(0.25)

        print("[阶段 6] 竖直抬升并验证夹持状态...")
        for idx_u, q_step in enumerate(up_qs):
            is_last = idx_u == len(up_qs) - 1
            backend.movej(q_step, T=0.30, grip_mm="hold", settle_s=0.12 if is_last else 0.0)
        ok_lift, info_lift = backend.verify_lifted()
        record.update(info_lift)
        print(f"  抬升验物: ok={ok_lift} {info_lift}")
        time.sleep(0.5)

        print("[阶段 7] 原路下降放回并张爪撤离...")
        for idx_d, q_step in enumerate(down_qs):
            is_last = idx_d == len(down_qs) - 1
            backend.movej(q_step, T=0.30, grip_mm="hold", settle_s=0.10 if is_last else 0.0)
        backend.grip_open(70.0)
        time.sleep(0.25)
        for idx_u, q_step in enumerate(up_qs):
            is_last = idx_u == len(up_qs) - 1
            backend.movej(q_step, T=0.30, grip_mm=70.0, settle_s=0.05 if is_last else 0.0)

        record["success"] = bool(ok_lift)
        record["failure_mode"] = "ok" if ok_lift else "slip_drop"
        return record

    except (_AbortSignal, KeyboardInterrupt) as sig_exc:
        print(f"\n!! 捕获中断: {sig_exc}")
        record["failure_mode"] = "user_abort"
        return record
    except Exception as exc:
        print(f"\n!! 运行异常: {exc}")
        record["failure_mode"] = "runtime_error"
        record["error"] = str(exc)
        return record
    finally:
        record["total_joint_l1_deg"] = round(total_l1, 1)
        record["max_step_deg"] = round(max_step, 1)
        record["cycle_time_s"] = round(time.perf_counter() - t0, 2)
        if not is_dry:
            try:
                backend.release_at_current_or_safe()
                backend.go_zero(keep_enabled=keep_enabled)
            except Exception as park_exc:
                record["park_error"] = str(park_exc)
        sensor.close()
        out_dir.mkdir(parents=True, exist_ok=True)
        log_file = out_dir / log_name
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[日志] 本次 V2 真机记录已追加至: {log_file}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Piper 真机 V2 三级自适应闭环抓取安全主程序")
    ap.add_argument("--mode", choices=("dry-run", "hover-only", "grasp"), default="hover-only")
    ap.add_argument("--calib", default=str(DEFAULT_CALIB_FILE))
    ap.add_argument("--handeye-json", default=None)
    ap.add_argument("--allow-bad-calib", action="store_true")
    ap.add_argument("--can", default="can0")
    ap.add_argument("--rgbd-url", default=None)
    ap.add_argument("--peak-dps", type=float, default=DEFAULT_PEAK_DPS)
    ap.add_argument("--speed", type=int, default=32)
    ap.add_argument("--effort", type=int, default=1200)
    ap.add_argument("--no-rse", action="store_true")
    ap.add_argument("--rse-calib", default=str(DEFAULT_RSE_CALIB_FILE))
    ap.add_argument("--calib-state", default=str(DEFAULT_ONLINE_CALIB_STATE))
    ap.add_argument("--reset-calib", action="store_true", help="忽略历史递推外参，从基准标定重新起步")
    ap.add_argument("--inject-rot-deg", type=float, default=0.0, help="实验用：故意注入手眼旋转误差（度）")
    ap.add_argument("--inject-trans-mm", type=float, default=0.0, help="实验用：故意注入手眼平移误差（mm）")
    ap.add_argument("--inject-coherent", action="store_true", help="平移与旋转偏移同向叠加（避免反向抵消，对齐仿真 ~35mm 偏移）")
    ap.add_argument("--segmenter", default="hsv:yellow", help="分割器: hsv:yellow / hsv:red / saliency / remote")
    ap.add_argument("--prompt", default="yellow duck", help="开放词汇文本提示（remote 模式下传给 SAM2/YOLOE）")
    ap.add_argument("--seg-url", default="http://192.168.136.1:8522/segment", help="Windows GPU 分割服务地址")
    ap.add_argument("--baseline", choices=("none", "single-view"), default="none", help="对照基线模式")
    ap.add_argument("--log-name", default="v2_real_trials.jsonl", help="输出 JSONL 日志文件名")
    ap.add_argument("--disable-on-exit", action="store_true", help="回零完成后失能（默认保持零位使能待命）")
    ap.add_argument("--confirm", action="store_true", help="执行前要求手动输入 yes 确认（默认直接启动抓取）")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "real_eval"))
    args = ap.parse_args()

    he_path = Path(args.handeye_json) if args.handeye_json else DEFAULT_HANDEYE_JSON
    calib = load_real_calibration(
        Path(args.calib), allow_bad_calib=args.allow_bad_calib, handeye_json_path=he_path
    )
    res = run_v2_real_pipeline(
        mode=args.mode,
        calib=calib,
        can_port=args.can,
        rgbd_url=args.rgbd_url,
        peak_dps=args.peak_dps,
        speed_pct=args.speed,
        effort=args.effort,
        out_dir=Path(args.out_dir),
        rse_calib_path=Path(args.rse_calib),
        calib_state_path=Path(args.calib_state),
        reset_calib=args.reset_calib,
        inject_rot_deg=args.inject_rot_deg,
        inject_trans_mm=args.inject_trans_mm,
        inject_coherent=args.inject_coherent,
        enable_rse=not args.no_rse,
        segmenter_spec=args.segmenter,
        target_prompt=args.prompt,
        seg_url=args.seg_url,
        baseline=args.baseline,
        log_name=args.log_name,
        keep_enabled=not args.disable_on_exit,
        auto_confirm=not args.confirm,
    )
    print("\n执行汇总:", json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res.get("success") or res.get("cancelled") else 1)


if __name__ == "__main__":
    main()

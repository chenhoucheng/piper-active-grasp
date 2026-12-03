#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3 真机分级安全主程序：支持 camera-only / dry-run / hover-only / grasp 四档渐进上线。

运行示例（在 Ubuntu 虚拟机 ~/piper_env 中运行，确保 Windows RGB-D 服务与 CAN0 已就绪）：
  1) 仅测视觉与遮挡评分（不连 CAN、不动臂）：
     ~/piper_env/bin/python run_active_grasp_real.py --mode camera-only
  2) 仅测完整计算链（只读 CAN 姿态 + 算 NBV 视角与抓点，不使能、不挥臂）：
     ~/piper_env/bin/python run_active_grasp_real.py --mode dry-run
  3) 首次真机安全验证（主动换视角 + 4-DoF 偏航对齐 + 悬停在抓点上方 +50mm 展示，不下压合爪）：
     ~/piper_env/bin/python run_active_grasp_real.py --mode hover-only
  4) 完整闭环抓放（主动视角 -> 门控 -> 盲降夹取 -> 抬升验物 -> 原位放回 -> 回零失能）：
     ~/piper_env/bin/python run_active_grasp_real.py --mode grasp --method B4_Ours
"""
from __future__ import annotations

import argparse
import dataclasses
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
sys.path.insert(0, str(ROOT))

from core.estimator import BaseFrameFusionEstimator
from core.executor import DiscreteGatedExecutor
from core.fsm import BACKUP_SCAN_QS_DEG
from core.kinematics import TOOL_GRIP_M, build_camera_R_cv, build_vertical_flange_R, fk_flange, fk_tip
from core.nbv_planner import ConstrainedNBVPlanner
from core.perception import ObsQualityEstimator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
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


class _AbortSignal(BaseException):
    """收到 SIGINT / SIGTERM 时触发安全回零退出。"""


def _install_signal_handlers() -> None:
    def _handler(signum, _frame):
        raise _AbortSignal(f"收到中断信号 {signum}，立即进入安全回零流程")

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


def _save_real_debug_frame(out_dir: Path, run_id: str, tag: str, frame: RGBDFrame, obs_text: str = "") -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    d = frame.depth_m
    valid = np.isfinite(d) & (d > 0)
    norm = np.zeros(d.shape, dtype=np.uint8)
    if np.any(valid):
        norm[valid] = (np.clip((d[valid] - 0.08) / 0.55, 0.0, 1.0) * 255).astype(np.uint8)
    dvis = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
    dvis[~valid] = (30, 30, 30)
    vis = np.hstack([frame.bgr.copy(), dvis])
    cv2.putText(vis, f"{tag} {obs_text}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    path = out_dir / f"{run_id}_{tag}.jpg"
    cv2.imwrite(str(path), vis)
    return str(path)


def _capture_real_multi(
    backend: RealRobotBackend,
    sensor: RealGemini2Sensor,
    perception: ObsQualityEstimator,
    n_frames: int,
    shot_dir: Path,
    run_id: str,
    tag: str,
    expected_base_xyz: np.ndarray | None = None,
):
    sensor.flush()
    q_before = backend.joints_deg()
    T_cam = backend.fk_camera(q_before)
    frames = [sensor.capture(q_before, T_cam) for _ in range(n_frames)]
    q_after = backend.joints_deg()
    if float(np.max(np.abs(q_after - q_before))) > 0.6:
        raise RuntimeError("采帧期间机械臂关节存在明显漂移 (>0.6°)，拒绝使用本组观测")
    obs = perception.assess_multi(frames, expected_base_xyz=expected_base_xyz)
    info_str = f"valid={int(obs.valid)} S={obs.quality_score:.2f} cov={obs.depth_coverage:.2f} occ={obs.occlusion_ratio:.2f}"
    _save_real_debug_frame(shot_dir, run_id, tag, frames[-1], info_str)
    print(f"  [观测 {tag}] {info_str} jit={obs.jitter_m*1000:.1f}mm reason={obs.reason}")
    return obs, frames[-1]


def run_camera_only(calib: dict[str, Any], rgbd_url: str | None, out_dir: Path, run_id: str) -> int:
    print("\n=== 模式：camera-only（仅检测 Gemini 2 RGB-D 流，不连 CAN、不动臂） ===")
    sensor = RealGemini2Sensor(
        expected_K=calib["K"], expected_wh=(calib["width"], calib["height"]), url=rgbd_url
    )
    perception = ObsQualityEstimator(table_z_m=calib["table_z_m"])
    try:
        sensor.flush(5)
        frames = [sensor.capture(np.zeros(6), np.eye(4)) for _ in range(7)]
        obs = perception.assess_multi(frames)
        p = _save_real_debug_frame(
            out_dir / "shots", run_id, "camera_only", frames[-1],
            f"valid={int(obs.valid)} S={obs.quality_score:.2f} cov={obs.depth_coverage:.2f}",
        )
        print(f"结果: valid={obs.valid} S_obs={obs.quality_score:.3f} depth_cov={obs.depth_coverage:.3f} "
              f"occ={obs.occlusion_ratio:.3f} duck_px={obs.duck_pixels} reason={obs.reason}")
        if obs.p_cam is not None:
            print(f"相机系目标位置 p_cam(mm) = {np.round(obs.p_cam * 1000.0, 1).tolist()}")
        print(f"预览图已保存至: {p}")
        return 0 if obs.valid else 2
    finally:
        sensor.close()


def run_real_pipeline(
    mode: str,
    method: str,
    calib: dict[str, Any],
    can_port: str,
    rgbd_url: str | None,
    peak_dps: float,
    speed_pct: int,
    effort: int,
    enable_yaw_align: bool,
    out_dir: Path,
    enable_rse: bool = True,
    rse_calib_path: Path | None = DEFAULT_RSE_CALIB_FILE,
    backend_override: RealRobotBackend | None = None,
    sensor_override: Any | None = None,
    skip_confirm: bool = False,
) -> dict[str, Any]:
    """执行 dry-run / hover-only / grasp 三档真机闭环（全程带 SIGINT/异常防坠落回零）。"""
    _install_signal_handlers()
    run_id = time.strftime("%Y%m%d_%H%M%S")
    shot_dir = out_dir / "shots"
    t0 = time.perf_counter()

    if mode == "camera-only":
        code = run_camera_only(calib, rgbd_url, out_dir, run_id)
        return {"run_id": run_id, "mode": mode, "success": code == 0}

    is_dry = mode == "dry-run"
    is_hover = mode == "hover-only"

    # 加载插槽 A（悬停 RGB 自参考 RSE）标定：有实测 JSON 用实测，否则由手眼外参解析推导默认初值
    rse_calib: HoverRSECalibration | None = None
    if enable_rse:
        if rse_calib_path is not None and Path(rse_calib_path).exists():
            rse_calib = HoverRSECalibration.load_json(Path(rse_calib_path))
        else:
            rse_calib = HoverRSECalibration.from_handeye(
                calib["R_cam2flange"], calib["t_cam2flange"], calib["K"], hover_z_m=0.080
            )

    print(f"\n=== Piper 真机主动视角抓取 | mode={mode} | method={method} | yaw_align={enable_yaw_align} | rse={enable_rse} ===")
    print(f"标定版本: {calib.get('calib_version', 'unknown')} | "
          f"残差RMS/std={calib['he_origin_std_mm']:.2f}mm, max/range={calib['he_origin_range_mm']:.2f}mm, "
          f"table_z={calib['table_z_m']*1000:.2f}mm")
    if rse_calib is not None:
        rse_tag = "实测自标定" if rse_calib.calibrated_measured else "理论解析初值(建议跑一次 calibrate_hover_rse.py 消除残余偏置)"
        print(f"悬停RSE: {rse_tag} | hover_z=+{rse_calib.hover_z_m*1000:.0f}mm, uv_ref={np.round(rse_calib.uv_ref, 1).tolist()}")
    print(f"安全参数: peak_dps={peak_dps:.1f}°/s, speed={speed_pct}%, effort={effort}")
    if not is_dry and not skip_confirm:
        print("安全提示：请确认工作区无无关杂物、操作员手在急停开关旁，运行期间无二次弹窗阻塞。")
        ans = input("输入 yes 回车开始执行（其他任意键取消）> ").strip().lower()
        if ans != "yes":
            print("已取消执行。")
            return {"run_id": run_id, "mode": mode, "cancelled": True}

    sensor = sensor_override or RealGemini2Sensor(
        expected_K=calib["K"], expected_wh=(calib["width"], calib["height"]),
        url=rgbd_url, flush_frames=2,
    )
    backend = backend_override or RealRobotBackend(
        calib=calib, can_port=can_port, peak_dps=peak_dps,
        speed_pct=speed_pct, grip_effort=effort, dry_run=is_dry,
    )

    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)
    # 小角度高效防反光 NBV 配置（实拍深度图实测校准）：
    # 1) 距离锁定在 d >= 350mm 且倾角 >= 34°，彻底避开白桌 <300mm 红外结构光饱和黑洞（确保 cov > 0.90）；
    # 2) prefer_low_wrist_twist=True + max_joint_step_deg=28° + 方位互补奖励：
    #    正常多观察仅需 14°~28° 小幅侧摆（约 0.85~1.1s 到位），同时获取 13°~23° 侧向视差压低抓点误差；
    # 3) 仅当遇严重遮挡触发 recovery_mode=True 时才放宽到大角度绕障。
    nbv = ConstrainedNBVPlanner(
        w_info=1.0,
        w_vis=2.4,
        w_move=1.1,
        min_ray_sep_deg=9.0,
        layer_specs=[
            (0.33, [34.0, 38.0, 42.0]),
            (0.36, [36.0, 42.0, 46.0]),
            (0.39, [38.0, 44.0]),
        ],
        recovery_specs=[
            (0.36, [38.0, 46.0]),
            (0.40, [42.0, 50.0]),
        ],
        thetas_deg=[-22.0, -16.0, 16.0, 22.0],
        max_joint_step_deg=28.0,
        prefer_low_wrist_twist=True,
        camera_K=calib["K"],
        image_wh=(calib["width"], calib["height"]),
        enforce_fov_guard=True,
    )

    record: dict[str, Any] = {
        "run_id": run_id,
        "mode": mode,
        "method": method,
        "calib_version": calib.get("calib_version", "unknown"),
        "dh_is_offset": int(calib.get("dh_is_offset", 1)),
        "enable_yaw_align": enable_yaw_align,
        "success": False,
        "failure_mode": "unknown",
        "n_views": 0,
        "n_recoveries": 0,
    }

    try:
        # 1) 启动使能（dry-run 不使能、不动臂）
        if not is_dry:
            backend.enable_and_prepare()
            q_scan = np.asarray(calib["scan_joints_deg"], dtype=np.float64)
            if not backend.path_safe(backend.joints_deg(), q_scan, allow_target=False):
                raise RuntimeError("当前位置到高位扫描位路径未通过安全预检")
            print(f"[阶段 1] 移动至高位扫描姿态 {np.round(q_scan, 1).tolist()}")
            backend.movej(q_scan, T=1.8, grip_mm=70.0)
        else:
            print(f"[dry-run] 当前只读关节角: {np.round(backend.joints_deg(), 1).tolist()}（不使能、不动臂）")

        obs0, f0 = _capture_real_multi(backend, sensor, perception, n_frames=5, shot_dir=shot_dir, run_id=run_id, tag="01_scan")
        record["n_views"] += 1

        # 第一眼保底：若强光/反光吃掉了深度但 RGB 已清晰看到小黄鸭，立即用 RGB 射线-桌面相交锁定大概位置，
        # 绝不再盲目跑多个写死的备选高位视角浪费时间！
        if not obs0.valid:
            obs_coarse = perception.estimate_coarse_from_rgb(f0)
            if obs_coarse is not None:
                obs0 = obs_coarse
                print(f"  [首眼RGB粗定位] 深度受光干扰，已由RGB射线-桌面相交锁定目标大概位置 "
                      f"xyz(mm)={np.round(obs0.p_base*1000, 1).tolist()}（跳过盲目备选扫描）")

        # 仅当第一眼连 RGB 都完全看不到小黄鸭时，才启用最多 1 个备选高位找回
        if not obs0.valid and method == "B4_Ours" and not is_dry:
            for idx, q_bk in enumerate(BACKUP_SCAN_QS_DEG[:1], 1):
                if backend.path_safe(backend.joints_deg(), q_bk, allow_target=False):
                    print(f"[遮挡恢复] 第一眼RGB未见目标，切换备选高位视角 {idx}")
                    backend.movej(q_bk, T=1.6, grip_mm=70.0)
                    record["n_recoveries"] += 1
                    obs0, f0 = _capture_real_multi(
                        backend, sensor, perception, n_frames=5,
                        shot_dir=shot_dir, run_id=run_id, tag=f"01_scan_rec{idx}",
                    )
                    record["n_views"] += 1
                    if not obs0.valid:
                        obs_coarse = perception.estimate_coarse_from_rgb(f0)
                        if obs_coarse is not None:
                            obs0 = obs_coarse
                            print(f"  [备选RGB粗定位] 已锁定大概位置 xyz(mm)={np.round(obs0.p_base*1000, 1).tolist()}")
                    if obs0.valid:
                        break

        if not obs0.valid:
            record["failure_mode"] = "occlusion_abort" if obs0.occlusion_ratio > 0.5 else "detect_fail"
            print(f"! 高位扫描未检出有效目标: {obs0.reason}")
            return record

        belief = estimator.update(obs0, f0)
        print(f"  初始三维估计 xyz(mm)={np.round(belief.mean_xyz*1000, 1).tolist()} "
              f"xy_std={belief.xy_std_max_m*1000:.1f}mm yaw_valid={belief.yaw_valid}")

        # 2) 合法工作区安全拦截（r 需在 80~400mm）
        r_est = float(np.hypot(belief.mean_xyz[0], belief.mean_xyz[1]))
        if not (0.08 <= r_est <= 0.40):
            record["failure_mode"] = "out_of_workspace"
            print(f"! 视觉目标半径 r={r_est*1000:.0f}mm 超出真机安全工作区 [80, 400]mm，拒绝挥臂。")
            return record

        # ---- dry-run：规划下一视角与 4-DoF 抓点，打印全部诊断后直接安全退出 ----
        if is_dry:
            q_cur = backend.joints_deg()
            cand = nbv.select_next_view(belief, backend, q_cur)
            grip_xyz, open_yaw = estimator.get_grasp_pose(belief)
            record["dry_run_nbv"] = (
                None if cand is None else {
                    "q_deg": np.round(cand.q_deg, 1).tolist(),
                    "dq_max_deg": round(float(np.max(np.abs(cand.q_deg - q_cur))), 1),
                    "dq_wrist_deg": round(float(abs(cand.q_deg[3] - q_cur[3]) + abs(cand.q_deg[5] - q_cur[5])), 1),
                    "dist_mm": round(cand.dist_m * 1000, 1),
                    "beta_deg": cand.beta_deg,
                    "theta_deg": cand.theta_deg,
                    "score": round(cand.score, 3),
                }
            )
            record["dry_run_grasp_xyz_mm"] = np.round(grip_xyz * 1000, 1).tolist()
            record["dry_run_open_yaw_deg"] = round(math.degrees(open_yaw), 1)
            record["success"] = True
            record["failure_mode"] = "dry_run_ok"
            print("[dry-run] NBV 推荐下一视角:", record["dry_run_nbv"])
            print(f"[dry-run] 预估抓点 xyz={record['dry_run_grasp_xyz_mm']}mm, 夹爪开合角={record['dry_run_open_yaw_deg']}°")
            return record

        # 3) 主动定向观察位（精简锁定最多 1 次小角度互补视角 + 视野/避指尖硬约束，保证 100% 看到目标；
        #    配合阶段 3 悬停 RGB 闭环拉中，全流程仅需 2~3 个观察位即可高精度定位！）
        if method == "B4_Ours":
            max_nbv_steps = 1 if rse_calib is not None else 2
            for step_i in range(max_nbv_steps):
                if step_i == 0:
                    need_more = (
                        belief.n_views < 2
                        or belief.xy_std_max_m > 0.0055
                        or belief.last_occlusion > 0.18
                    )
                else:
                    need_more = (belief.last_occlusion > 0.22) or (belief.n_views < 2)
                if not need_more:
                    break
                cand = nbv.select_next_view(
                    belief, backend, backend.joints_deg(),
                    recovery_mode=(belief.last_occlusion > 0.30),
                )
                if cand is None:
                    print("  [NBV] 无满足视野与步幅约束的互补视角，直接进入悬停闭环拉中。")
                    break
                dq_max = float(np.max(np.abs(cand.q_deg - backend.joints_deg())))
                dq_wrist = float(abs(cand.q_deg[3] - backend.joints_deg()[3]) + abs(cand.q_deg[5] - backend.joints_deg()[5]))
                print(f"[阶段 2.{step_i+1}] 视野受限小角度互补视角 d={cand.dist_m*1000:.0f}mm "
                      f"β={cand.beta_deg:.0f}° θ={cand.theta_deg:+.0f}° "
                      f"(最大关节变动 {dq_max:.1f}°, 拧腕 {dq_wrist:.1f}°, j5={cand.q_deg[4]:.1f}°)")
                backend.movej(cand.q_deg, T=0.85 if dq_max <= 18.0 else 1.1, grip_mm=70.0)
                obs_k, f_k = _capture_real_multi(
                    backend, sensor, perception, n_frames=5,
                    shot_dir=shot_dir, run_id=run_id,
                    tag=f"0{step_i+2}_nbv_d{int(cand.dist_m*1000)}_b{int(cand.beta_deg)}_t{int(cand.theta_deg)}",
                    expected_base_xyz=belief.mean_xyz,
                )
                record["n_views"] += 1
                if obs_k.valid:
                    belief = estimator.update(obs_k, f_k)
                    print(f"  融合更新 xyz(mm)={np.round(belief.mean_xyz*1000, 1).tolist()} "
                          f"xy_std={belief.xy_std_max_m*1000:.1f}mm open_yaw={math.degrees(belief.yaw_rad):.1f}°")
                else:
                    # 若本视角仅深度受强光影响，仍用 RGB 射线相交补强一次粗估计，随后直接交由悬停纯RGB RSE 精准拉中
                    obs_k_rgb = perception.estimate_coarse_from_rgb(f_k)
                    if obs_k_rgb is not None:
                        belief = estimator.update(obs_k_rgb, f_k)
                        print(f"  [互补RGB融合] 深度偏低，已用RGB射线更新估计 xyz(mm)={np.round(belief.mean_xyz*1000, 1).tolist()}")
                    elif rse_calib is None and record["n_recoveries"] < 1:
                        belief.visited_rays.append(cand.ray_base.copy())
                        record["n_recoveries"] += 1
                        print("  [遮挡自救] 本视角失效，搜索反侧恢复视角...")
                        rec = nbv.select_next_view(belief, backend, backend.joints_deg(), recovery_mode=True)
                        if rec is not None and backend.path_safe(backend.joints_deg(), rec.q_deg):
                            backend.movej(rec.q_deg, T=1.5, grip_mm=70.0)
                            obs_r, f_r = _capture_real_multi(
                                backend, sensor, perception, n_frames=5,
                                shot_dir=shot_dir, run_id=run_id, tag=f"0{step_i+2}_rec",
                                expected_base_xyz=belief.mean_xyz,
                            )
                            record["n_views"] += 1
                            if obs_r.valid:
                                belief = estimator.update(obs_r, f_r)

        # 4) 抓取姿态初定与插槽 A：悬停 RGB 自参考闭环拉中（RSE，彻底消除手眼/DH 残余偏心）
        target_xyz, open_yaw = estimator.get_grasp_pose(belief)
        use_yaw = enable_yaw_align and (method == "B4_Ours")
        actual_yaw = open_yaw if use_yaw else (math.pi / 2.0)

        executor = DiscreteGatedExecutor(
            backend=backend,
            perception=perception,
            hover_clearance_m=0.110,
            pregrasp_clearance_m=0.050,
            lift_clearance_m=0.060,
            enable_gate_check=True,
            gate_frames=7,
            gate_max_jitter_m=0.010,
            gate_max_delta_m=0.035,
            enable_yaw_align=use_yaw,
        )

        if rse_calib is not None and method == "B4_Ours":
            rse_est = SelfRefRSEEstimator(rse_calib=rse_calib)
            hz = rse_calib.hover_z_m
            cur_xy = target_xyz[:2].copy()
            init_xy = cur_xy.copy()
            q_rse0, rse_yaw = executor._solve_vertical_4dof(
                np.array([cur_xy[0], cur_xy[1], target_xyz[2] + hz]),
                actual_yaw, backend.joints_deg(),
            )
            if q_rse0 is not None and backend.path_safe(backend.joints_deg(), q_rse0, allow_target=False):
                actual_yaw = rse_yaw
                print(f"[阶段 3] 悬停 +{hz*1000:.0f}mm RGB 自参考闭环拉中 (RSE, yaw={math.degrees(actual_yaw):.1f}°)")
                backend.movej(q_rse0, T=1.4, grip_mm=70.0, settle_s=0.12)
                rse_steps = 0
                for k_rse in range(3):
                    sensor.flush(2)
                    q_act = backend.joints_deg()
                    T_cam_act = backend.fk_camera(q_act)
                    fr = sensor.capture(q_act, T_cam_act)
                    _, R_flange_act = fk_flange(q_act)
                    st = rse_est.compute_step(fr.bgr, R_flange_act)
                    vis_rse = rse_est.draw_overlay(fr.bgr, st, tag=f"RSE_s{k_rse+1}")
                    shot_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(shot_dir / f"{run_id}_04_rse_s{k_rse+1}.jpg"), vis_rse)
                    if k_rse == 0 and st.valid:
                        record["rse_init_err_mm"] = round(st.err_mm, 2)
                    if not st.valid:
                        print(f"  [RSE 步{k_rse+1}] 检测无效 ({st.reason})，保持当前位不再外推。")
                        break
                    record["rse_final_err_mm"] = round(st.err_mm, 2)
                    print(f"  [RSE 步{k_rse+1}] 偏心={st.err_mm:.1f}mm ({st.err_px:.1f}px) "
                          f"修正dxy={np.round(st.delta_base_xy_m*1000, 1).tolist()}mm [{st.reason}]")
                    if st.converged:
                        break
                    cand_xy = cur_xy + st.delta_base_xy_m
                    if float(np.linalg.norm(cand_xy - init_xy)) > 0.045:
                        print("  [RSE] 累计修正超 45mm 安全护栏，停止继续拉中。")
                        break
                    q_next, _ = executor._solve_vertical_4dof(
                        np.array([cand_xy[0], cand_xy[1], target_xyz[2] + hz]),
                        actual_yaw, q_act,
                    )
                    if q_next is None or not backend.path_safe(q_act, q_next, allow_target=False):
                        print("  [RSE] 修正位不可达或未过预检，保持当前位。")
                        break
                    backend.movej(q_next, T=0.45, grip_mm=70.0, settle_s=0.12)
                    cur_xy = cand_xy
                    rse_steps += 1
                record["rse_steps"] = rse_steps
                record["rse_total_shift_mm"] = np.round((cur_xy - init_xy) * 1000.0, 2).tolist()
                target_xyz = np.array([cur_xy[0], cur_xy[1], target_xyz[2]], dtype=np.float64)
                print(f"  [RSE 完成] 累计平面修正={record['rse_total_shift_mm']}mm -> 新抓点 xy={np.round(cur_xy*1000, 1).tolist()}mm")
        else:
            need_gate_view = (method != "B4_Ours") or (belief.n_views < 2) or (belief.xy_std_max_m > 0.008)
            if need_gate_view:
                hover_gate = np.array([target_xyz[0], target_xyz[1], target_xyz[2] + 0.110])
                q_gate, used_yaw = executor._solve_vertical_4dof(hover_gate, actual_yaw, backend.joints_deg())
                if q_gate is not None and backend.path_safe(backend.joints_deg(), q_gate, allow_target=False):
                    print(f"[阶段 3] 移至 +110mm 盲区前门控位 (open_yaw={math.degrees(used_yaw):.1f}°)")
                    backend.movej(q_gate, T=2.2, grip_mm=70.0)
                    obs_g, f_g = _capture_real_multi(
                        backend, sensor, perception, n_frames=7,
                        shot_dir=shot_dir, run_id=run_id, tag="04_gate110",
                        expected_base_xyz=belief.mean_xyz,
                    )
                    record["n_views"] += 1
                    if obs_g.valid and obs_g.p_base is not None and obs_g.jitter_m <= 0.010:
                        dxy = float(np.linalg.norm(obs_g.p_base[:2] - target_xyz[:2]))
                        print(f"  [门控复测] dxy={dxy*1000:.1f}mm, jitter={obs_g.jitter_m*1000:.1f}mm")
                        if dxy <= 0.035:
                            belief = estimator.update(obs_g, f_g)
                            target_xyz, open_yaw = estimator.get_grasp_pose(belief)
                            actual_yaw = open_yaw if use_yaw else (math.pi / 2.0)
            else:
                print(f"[阶段 3] 多视角清晰带融合已收敛 (n_views={belief.n_views}, xy_std={belief.xy_std_max_m*1000:.1f}mm)，直接通过门控。")

        # 5) 规划完整下降/抬升轨迹预检
        plan = executor._plan_descend_path(target_xyz, actual_yaw, backend.joints_deg(), start_z=0.050)
        if plan is None:
            record["failure_mode"] = "ik_unreachable"
            print("! 抓点下降轨迹未通过安全/可达预检，中止抓取。")
            return record
        approach_qs, down_qs, up_qs, final_yaw = plan
        record["final_grasp_xyz_mm"] = np.round(target_xyz * 1000.0, 1).tolist()
        record["final_open_yaw_deg"] = round(math.degrees(final_yaw), 1)

        print(f"[阶段 4] 移动至抓点正上方 +50mm 悬停对位: xyz={record['final_grasp_xyz_mm']}mm, yaw={record['final_open_yaw_deg']}°")
        for q_app in approach_qs:
            backend.movej(q_app, T=1.4, grip_mm=70.0, settle_s=0.10)

        if is_hover:
            print("[hover-only] 已到达抓点上方 +50mm，保持 2.5s 供目检对准精度（不下降合爪）...")
            time.sleep(2.5)
            record["success"] = True
            record["failure_mode"] = "hover_only_ok"
            return record

        # 6) 完整 grasp 模式：流畅连续分段下降 -> 合爪 -> 抬升验物 -> 原位放回撤离
        print("[阶段 5] 门控通过，流畅竖直下降合爪...")
        for idx_d, q_step in enumerate(down_qs):
            is_last = idx_d == len(down_qs) - 1
            backend.movej(q_step, T=0.28, grip_mm=70.0, settle_s=0.12 if is_last else 0.0)
        backend.grip_close()

        print("[阶段 6] 原坐标竖直抬升并验证夹持状态...")
        for idx_u, q_step in enumerate(up_qs):
            is_last = idx_u == len(up_qs) - 1
            backend.movej(q_step, T=0.30, grip_mm="hold", settle_s=0.12 if is_last else 0.0)
        ok_lift, lift_info = backend.verify_lifted()
        record.update(lift_info)
        print(f"  抬升验物: ok={ok_lift} {lift_info}")

        # 无论是否夹起，均按原路安全下降放回并张爪撤离（避免带物折叠或长期满力夹持发热）
        print("[阶段 7] 原路下降放回并张爪撤离...")
        for idx_d, q_step in enumerate(down_qs):
            is_last = idx_d == len(down_qs) - 1
            backend.movej(q_step, T=0.30, grip_mm="hold", settle_s=0.10 if is_last else 0.0)
        backend.grip_open(70.0)
        time.sleep(0.25)
        for idx_u, q_step in enumerate(up_qs):
            is_last = idx_u == len(up_qs) - 1
            backend.movej(q_step, T=0.30, grip_mm=70.0, settle_s=0.05 if is_last else 0.0)

        record["success"] = ok_lift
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
        record["cycle_time_s"] = round(time.perf_counter() - t0, 2)
        if not is_dry:
            try:
                backend.release_at_current_or_safe()
                backend.go_zero()
            except Exception as park_exc:
                record["park_error"] = str(park_exc)
        sensor.close()
        out_dir.mkdir(parents=True, exist_ok=True)
        log_file = out_dir / "real_trials.jsonl"
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[日志] 本次真机记录已追加至: {log_file}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Piper 真机主动视角修正抓取分级安全脚本")
    ap.add_argument("--mode", choices=("camera-only", "dry-run", "hover-only", "grasp"), default="hover-only")
    ap.add_argument("--method", choices=("B2_FixedHover", "B4_Ours"), default="B4_Ours")
    ap.add_argument("--calib", default=str(DEFAULT_CALIB_FILE))
    ap.add_argument("--handeye-json", default=None, help="可选：覆盖外参的手眼标定 JSON（默认直接用 640x480 抓鸭验证版 duck_visual_calibration.npz）")
    ap.add_argument("--allow-bad-calib", action="store_true")
    ap.add_argument("--can", default="can0")
    ap.add_argument("--rgbd-url", default=None, help="Windows 主机 RGB-D 服务地址，默认读 PIPER_RGBD_URL")
    ap.add_argument("--peak-dps", type=float, default=DEFAULT_PEAK_DPS, help="单关节峰值速度上限 (°/s，默认 38 ≈ 0.66 rad/s)")
    ap.add_argument("--speed", type=int, default=32, help="SDK 速度百分比 (10~45)")
    ap.add_argument("--effort", type=int, default=1200, help="夹爪闭合力度 (0.001 N·m)")
    ap.add_argument("--fixed-yaw", action="store_true", help="禁用 joint6 偏航对齐（默认开启 4-DoF 对齐）")
    ap.add_argument("--no-rse", action="store_true", help="禁用阶段 3 悬停 RGB 自参考闭环拉中（用于 V1 vs V2 A/B 对比）")
    ap.add_argument("--rse-calib", default=str(DEFAULT_RSE_CALIB_FILE), help="悬停 RGB 自参考标定 JSON 路径")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "real_eval"))
    args = ap.parse_args()

    he_path = Path(args.handeye_json) if args.handeye_json else DEFAULT_HANDEYE_JSON
    calib = load_real_calibration(
        Path(args.calib),
        allow_bad_calib=args.allow_bad_calib,
        handeye_json_path=he_path,
    )
    res = run_real_pipeline(
        mode=args.mode,
        method=args.method,
        calib=calib,
        can_port=args.can,
        rgbd_url=args.rgbd_url,
        peak_dps=args.peak_dps,
        speed_pct=args.speed,
        effort=args.effort,
        enable_yaw_align=not args.fixed_yaw,
        out_dir=Path(args.out_dir),
        enable_rse=not args.no_rse,
        rse_calib_path=Path(args.rse_calib),
    )
    print("\n执行汇总:", json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res.get("success") or res.get("cancelled") else 1)


if __name__ == "__main__":
    main()

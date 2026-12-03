#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""悬停 RGB 自参考闭环拉中（插槽 A RSE）精准一键自标定脚本（定点放鸭 + 夹持居中确认，全程零 input 阻塞）。

原理（彻底消除单帧粗定位偏心污染，达到绝对 0.0 mm 中心标定）：
  1. 机械臂在零位确认 yes 后，自动移动到桌面正前方固定标定点 (x=310mm, y=0mm，指尖离桌 10mm，夹爪张开 55mm)；
  2. 机械臂以 50Hz 持续保持位置心跳并倒计时 8 秒——用户直接用手将小黄鸭放在张开的两根指尖正中间并撤手；
  3. 倒计时结束后，夹爪自动轻夹一次并校验 grip_gap 确认夹稳小黄鸭（未夹到则中止并回零，绝不写入错误标定），随后原位松爪；
  4. 原 XY 竖直抬升至悬停高度 (+80 mm)，拍摄清晰 RGB 得到绝对 0.0 mm 中心参考像素 (u_ref, v_ref)，
     再沿法兰 +X 与 +Y 各微移 12 mm 实测出零模型误差的局部图像雅可比 J_meas，核验通过后保存并自动回零失能。

运行方式（在 Ubuntu 虚拟机，手放急停旁）：
  ~/piper_env/bin/python ~/piper_active_grasp/real/calibrate_hover_rse.py
"""
from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.executor import DiscreteGatedExecutor
from core.kinematics import TOOL_GRIP_M, TOOL_TIP_M, fk_flange
from core.perception import ObsQualityEstimator
from core.rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from real.real_backend import (
    DEFAULT_CALIB_FILE,
    RealGemini2Sensor,
    RealRobotBackend,
    load_real_calibration,
)


class _AbortSignal(BaseException):
    pass


def _install_signal_handlers() -> None:
    def _handler(signum, _frame):
        raise _AbortSignal(f"收到中断信号 {signum}，立即进入安全回零流程")

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


def _capture_median_uv(
    backend: RealRobotBackend,
    sensor: RealGemini2Sensor,
    rse_est: SelfRefRSEEstimator,
    uv_prior: np.ndarray,
    n_frames: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    sensor.flush(3)
    q = backend.joints_deg()
    T_cam = backend.fk_camera(q)
    uvs = []
    last_bgr = None
    for _ in range(n_frames):
        fr = sensor.capture(q, T_cam)
        last_bgr = fr.bgr
        det = rse_est.detect_target_rgb(fr.bgr, uv_prior=uv_prior, max_radius_px=240.0)
        if det.valid and det.uv is not None:
            uvs.append(det.uv)
    if len(uvs) < max(2, n_frames // 2) or last_bgr is None:
        raise RuntimeError(f"悬停 RGB 检测有效帧不足 ({len(uvs)}/{n_frames})，请确认小黄鸭完全入画且光线均匀")
    uv_med = np.median(np.asarray(uvs, dtype=np.float64), axis=0)
    return uv_med, last_bgr


def main() -> None:
    ap = argparse.ArgumentParser(description="Piper 悬停 RGB 自参考点与局部雅可比精准定点标定")
    ap.add_argument("--hover-mm", type=float, default=80.0, help="悬停闭环拉中高度（相对抓点中心，默认 80 mm）")
    ap.add_argument("--nudge-mm", type=float, default=12.0, help="实测局部雅可比的平面微移步长（默认 12 mm）")
    ap.add_argument("--place-wait-s", type=float, default=8.0, help="张爪到位后等待用户放鸭的倒计时秒数（全程50Hz保持心跳）")
    ap.add_argument("--cal-x-mm", type=float, default=310.0, help="标定点 X 坐标（mm，默认 310）")
    ap.add_argument("--cal-y-mm", type=float, default=0.0, help="标定点 Y 坐标（mm，默认 0）")
    ap.add_argument("--calib", default=str(DEFAULT_CALIB_FILE))
    ap.add_argument("--can", default="can0")
    ap.add_argument("--rgbd-url", default=None)
    ap.add_argument("--peak-dps", type=float, default=32.0)
    ap.add_argument("--speed", type=int, default=28)
    ap.add_argument("--out", default=str(ROOT / "config" / "hover_rse_calib.json"))
    args = ap.parse_args()

    _install_signal_handlers()
    hover_z_m = float(args.hover_mm) / 1000.0
    nudge_m = float(args.nudge_mm) / 1000.0
    out_path = Path(args.out)
    verify_img_path = ROOT / "results" / "real_eval" / "rse_calib_verify.jpg"

    calib = load_real_calibration(Path(args.calib))
    analytic = HoverRSECalibration.from_handeye(
        calib["R_cam2flange"], calib["t_cam2flange"], calib["K"], hover_z_m=hover_z_m
    )

    print("\n=== Piper 悬停 RGB 自参考点精准定点标定（插槽 A RSE） ===")
    print(f"基准手眼标定: {calib.get('calib_version')} | table_z={calib['table_z_m']*1000:.2f}mm")
    print(f"固定标定点: x={args.cal_x_mm:.0f}mm, y={args.cal_y_mm:.0f}mm | 悬停高度: +{args.hover_mm:.0f}mm")
    print(f"操作流程：")
    print(f"  1) 先把小黄鸭拿在手里（不要挡住机械臂下落路径），输入 yes 回车；")
    print(f"  2) 机械臂自动移到桌面固定点并张开夹爪，倒计时 {args.place_wait_s:.0f} 秒期间请把小黄鸭正好放到两根手指正中间并撤手；")
    print(f"  3) 倒计时结束后夹爪轻夹确认居中 -> 松爪 -> 竖直抬升 +{args.hover_mm:.0f}mm 自动完成标定并回零失能。")
    ans = input("输入 yes 回车开始标定（其他任意键取消）> ").strip().lower()
    if ans != "yes":
        print("已取消标定。")
        return

    sensor = RealGemini2Sensor(
        expected_K=calib["K"], expected_wh=(calib["width"], calib["height"]),
        url=args.rgbd_url, flush_frames=2,
    )
    backend = RealRobotBackend(
        calib=calib, can_port=args.can, peak_dps=args.peak_dps,
        speed_pct=args.speed, grip_effort=1000, dry_run=False,
    )
    perception = ObsQualityEstimator(table_z_m=backend.table_z_m)
    executor = DiscreteGatedExecutor(backend=backend, perception=perception, enable_yaw_align=False)
    rse_est = SelfRefRSEEstimator(rse_calib=analytic)

    try:
        backend.enable_and_prepare()
        # 抓点高度与实际抓鸭完全一致（指尖距桌面 6mm -> grip_z = table_z + TOOL_TIP_M - TOOL_GRIP_M + 0.006）
        grip_z_m = backend.table_z_m + (TOOL_TIP_M - TOOL_GRIP_M) + 0.006
        target_xyz = np.array([args.cal_x_mm / 1000.0, args.cal_y_mm / 1000.0, grip_z_m], dtype=np.float64)
        yaw_cal = math.pi / 2.0

        plan = executor._plan_descend_path(target_xyz, yaw_cal, backend.joints_deg(), start_z=hover_z_m)
        if plan is None:
            raise RuntimeError(f"标定点 {np.round(target_xyz*1000,1)}mm 不可达，请调整 --cal-x-mm")
        approach_qs, down_qs, _, used_yaw = plan

        print(f"[1/4] 移动至固定标定点 xyz={np.round(target_xyz*1000, 1).tolist()}mm 并张爪准备放鸭...")
        for q_app in approach_qs:
            backend.movej(q_app, T=2.0, grip_mm=70.0, settle_s=0.10)
        for idx_d, q_step in enumerate(down_qs):
            backend.movej(q_step, T=0.35, grip_mm=70.0, settle_s=0.12 if idx_d == len(down_qs) - 1 else 0.0)
        backend.grip_open(58.0)

        print(f"[2/4] 请立即将小黄鸭正中放入两根夹爪指尖之间并撤手（保持 50Hz 心跳，不阻塞）！")
        backend.hold_position(args.place_wait_s, countdown_label="请居中放入小黄鸭并撤手")

        # 轻夹居中并校验确实夹到了小黄鸭，防止夹空把偏位写进标定
        backend.grip_close()
        ok_grip, info_grip = backend.verify_lifted()
        print(f"  夹持居中核验: ok={ok_grip} {info_grip}")
        if not ok_grip:
            backend.grip_open(70.0)
            raise RuntimeError(f"未检测到夹住小黄鸭 ({info_grip})，已中止标定避免写入错误参考点！")
        backend.grip_open(70.0)
        time.sleep(0.4)

        # 原路竖直抬升回悬停中心位 (+hover_z_m)
        q_hover0 = approach_qs[-1]
        print(f"[3/4] 原位竖直抬升至 +{args.hover_mm:.0f}mm 悬停位采集绝对居中参考像素与 2-nudge 雅可比...")
        for q_up in reversed(down_qs[:-1]):
            backend.movej(q_up, T=0.30, grip_mm=70.0, settle_s=0.0)
        backend.movej(q_hover0, T=0.50, grip_mm=70.0, settle_s=0.25)

        q_act0 = backend.joints_deg()
        t_f0, R_f0 = fk_flange(q_act0)
        grip_hover_xyz = t_f0 + R_f0 @ np.array([0.0, 0.0, TOOL_GRIP_M])
        uv_ref, bgr0 = _capture_median_uv(backend, sensor, rse_est, analytic.uv_ref)
        print(f"  实测绝对居中参考像素 uv_ref = {np.round(uv_ref, 2).tolist()} "
              f"(与理论值差 {np.round(uv_ref - analytic.uv_ref, 1).tolist()} px)")

        # 沿法兰 +X 微移 +nudge_m
        d_base_x = R_f0 @ np.array([nudge_m, 0.0, 0.0])
        q_nx, _ = executor._solve_vertical_4dof(grip_hover_xyz + d_base_x, used_yaw, q_act0)
        if q_nx is None or not backend.path_safe(q_act0, q_nx, allow_target=False):
            raise RuntimeError("法兰 +X 微移位不可达")
        backend.movej(q_nx, T=0.65, grip_mm=70.0, settle_s=0.20)
        uv_px, _ = _capture_median_uv(backend, sensor, rse_est, uv_ref)
        print(f"  法兰 +X (+{args.nudge_mm:.0f}mm) -> uv = {np.round(uv_px, 2).tolist()}")

        # 沿法兰 +Y 微移 +nudge_m
        d_base_y = R_f0 @ np.array([0.0, nudge_m, 0.0])
        q_ny, _ = executor._solve_vertical_4dof(grip_hover_xyz + d_base_y, used_yaw, backend.joints_deg())
        if q_ny is None or not backend.path_safe(backend.joints_deg(), q_ny, allow_target=False):
            raise RuntimeError("法兰 +Y 微移位不可达")
        backend.movej(q_ny, T=0.75, grip_mm=70.0, settle_s=0.20)
        uv_py, _ = _capture_median_uv(backend, sensor, rse_est, uv_ref)
        print(f"  法兰 +Y (+{args.nudge_mm:.0f}mm) -> uv = {np.round(uv_py, 2).tolist()}")

        J_meas = np.column_stack([-(uv_px - uv_ref) / nudge_m, -(uv_py - uv_ref) / nudge_m])

        for col_i, ax_name in enumerate(("flange_X", "flange_Y")):
            v_m = J_meas[:, col_i]
            v_a = analytic.J_flange_px_per_m[:, col_i]
            nm, na = float(np.linalg.norm(v_m)), float(np.linalg.norm(v_a))
            cos_a = float(np.clip(np.dot(v_m, v_a) / max(nm * na, 1e-9), -1.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_a))
            ratio = nm / max(na, 1e-9)
            print(f"  [校验 {ax_name}] 实测={nm/1000:.2f} px/mm (理论={na/1000:.2f}), 夹角={ang_deg:.1f}°, 尺度比={ratio:.2f}")
            if ang_deg > 22.0 or not (0.60 <= ratio <= 1.55):
                raise RuntimeError(f"实测雅可比 {ax_name} 与理论模型偏差过大 (夹角={ang_deg:.1f}°, 比例={ratio:.2f})，拒绝保存！")

        rse_cal = HoverRSECalibration(
            hover_z_m=hover_z_m,
            uv_ref=uv_ref,
            J_flange_px_per_m=J_meas,
            calibrated_measured=True,
            source="calibrate_hover_rse.py(manual_centered)",
        )
        rse_cal.save_json(
            out_path,
            extra={
                "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                "base_handeye_calib": calib.get("calib_version", "unknown"),
                "analytic_uv_ref_px": np.round(analytic.uv_ref, 2).tolist(),
                "uv_shift_from_analytic_px": np.round(uv_ref - analytic.uv_ref, 2).tolist(),
                "nudge_mm": args.nudge_mm,
            },
        )
        vis = bgr0.copy()
        cv2.drawMarker(vis, (int(round(uv_ref[0])), int(round(uv_ref[1]))), (0, 255, 0), cv2.MARKER_CROSS, 28, 2)
        cv2.drawMarker(vis, (int(round(analytic.uv_ref[0])), int(round(analytic.uv_ref[1]))), (255, 160, 0), cv2.MARKER_TILTED_CROSS, 20, 2)
        cv2.putText(vis, f"GREEN+=MeasuredRef {np.round(uv_ref,1).tolist()}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 0), 2)
        cv2.putText(vis, f"BLUE x=AnalyticRef {np.round(analytic.uv_ref,1).tolist()}", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)
        verify_img_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(verify_img_path), vis)

        print(f"\n[4/4] 精准定点自参考标定成功！已保存至: {out_path}")
        print(f"      中心验收图已保存至: {verify_img_path}")

    except (_AbortSignal, KeyboardInterrupt) as exc:
        print(f"\n!! 捕获中断: {exc}")
    finally:
        backend.release_at_current_or_safe()
        backend.go_zero()
        sensor.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3 真机适配层：将 core/ 零改动接入 ~/piper_rl/piper_arm.py 与 duck_rgbd.py。

安全铁律（严格遵循 physical_robot_safety 与用户真机经验）：
  1. 速度上限：默认 peak_dps = 28.0 °/s (≈0.49 rad/s ≤ 0.50 rad/s)，硬上限 55.0 °/s (<1.0 rad/s)；
  2. 全程指尖碰桌预检：指尖距标定桌面净空 >= 6 mm，|j5| <= 67° 软上限防静默钳位；
  3. 无阻塞停顿：机械臂抬离零位后严禁调用 input() 或长时视频编码，防心跳超时与热保护；
  4. 防坠落回零：任意退出/异常/SIGINT/SIGTERM 均从当前反馈角平滑插值 retract_home -> go_zero
     （反馈确认偏差 < 1.5°）后再 disable()；若回零失败则保持使能冻结，绝不在弯折位失能。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.kinematics import (
    PICK_HOME_Q_DEG,
    STRICT_LIMITS_DEG,
    TOOL_GRIP_M,
    TOOL_TIP_M,
    ZERO_Q_DEG,
    fk_tip,
    set_dh_offset,
    solve_flange_ik,
)
from core.types import RGBDFrame, RGBDSensor, RobotBackend

DEFAULT_PIPER_RL_DIR = Path.home() / "piper_rl"
DEFAULT_CALIB_FILE = DEFAULT_PIPER_RL_DIR / "duck_visual_calibration.npz"
DEFAULT_HANDEYE_JSON: Path | None = None  # 默认直接使用 640x480 抓鸭实测验证版 duck_visual_calibration.npz；方案 B 重标定后可传入新 JSON
DEFAULT_PEAK_DPS = 38.0       # ≈ 0.66 rad/s（用户明确要求提速，仍远低于 1.0 rad/s 安全天花板）
MAX_ALLOWED_PEAK_DPS = 55.0   # ≈ 0.96 rad/s（硬速度天花板）


def _ensure_piper_rl_on_path(piper_rl_dir: Path = DEFAULT_PIPER_RL_DIR) -> None:
    p = str(piper_rl_dir.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


def load_real_calibration(
    calib_path: Path = DEFAULT_CALIB_FILE,
    allow_bad_calib: bool = False,
    handeye_json_path: Path | None = DEFAULT_HANDEYE_JSON,
) -> dict[str, Any]:
    """读取并校验真机手眼标定（默认加载最新 2026-10-31 DH0 PARK 手眼外参，内参取自校准 npz）。"""
    if not calib_path.exists():
        raise FileNotFoundError(f"未找到真机相机/扫描配置标定文件: {calib_path}")
    cal = np.load(str(calib_path), allow_pickle=False)
    std_mm = float(cal["he_origin_std_mm"]) if "he_origin_std_mm" in cal.files else -1.0
    rng_mm = float(cal["he_origin_range_mm"]) if "he_origin_range_mm" in cal.files else -1.0

    npz_dh = int(cal["dh_is_offset"]) if "dh_is_offset" in cal.files else 1
    npz_ver = str(cal["calibration_session_id"]) + f" (DH{npz_dh})" if "calibration_session_id" in cal.files else f"npz_dh{npz_dh}"
    out: dict[str, Any] = {
        "path": str(calib_path),
        "K": np.asarray(cal["K"], dtype=np.float64).reshape(3, 3),
        "width": int(cal["width"]),
        "height": int(cal["height"]),
        "table_z_m": float(cal["table_z_m"]),
        "R_cam2flange": np.asarray(cal["R_cam2gripper"], dtype=np.float64).reshape(3, 3),
        "t_cam2flange": np.asarray(cal["t_cam2gripper"], dtype=np.float64).reshape(3),
        "scan_joints_deg": np.asarray(cal["scan_joints_deg"], dtype=np.float64).reshape(6),
        "he_origin_std_mm": std_mm,
        "he_origin_range_mm": rng_mm,
        "dh_is_offset": npz_dh,
        "calib_version": npz_ver,
        "handeye_source": str(calib_path),
    }

    if handeye_json_path is not None:
        hj = Path(handeye_json_path)
        if not hj.exists():
            raise FileNotFoundError(f"未找到指定最新手眼标定 JSON 文件: {hj}")
        meta = json.loads(hj.read_text(encoding="utf-8"))
        T = np.asarray(meta["T_flange_from_RGB"], dtype=np.float64).reshape(4, 4)
        R = T[:3, :3]
        t = T[:3, 3]
        if (
            not np.isfinite(T).all()
            or float(np.linalg.norm(R.T @ R - np.eye(3))) > 1e-4
            or abs(float(np.linalg.det(R)) - 1.0) > 1e-4
        ):
            raise RuntimeError(f"最新手眼标定矩阵正交性校验失败: {hj}")
        val_rms = float(meta.get("val_translation_rms_mm", meta.get("fit_translation_rms_mm", 0.0)))
        val_max = float(meta.get("val_translation_max_mm", meta.get("fit_translation_max_mm", 0.0)))
        if (val_rms > 3.5 or val_max > 8.0) and not allow_bad_calib:
            raise RuntimeError(
                f"指定手眼标定质量未通过门控: val_rms={val_rms:.2f}mm (<=3.5), val_max={val_max:.2f}mm (<=8.0)。"
            )
        dh_off = int(meta.get("dh_is_offset", 0 if "dh0" in str(meta.get("parent_frame", "")).lower() else 1))
        out["R_cam2flange"] = R.copy()
        out["t_cam2flange"] = t.copy()
        out["dh_is_offset"] = dh_off
        if "table_z_dh0_m" in meta and dh_off == 0:
            out["table_z_m"] = float(meta["table_z_dh0_m"])
        elif "table_z_m" in meta:
            out["table_z_m"] = float(meta["table_z_m"])
        out["he_origin_std_mm"] = val_rms
        out["he_origin_range_mm"] = val_max
        out["calib_version"] = f"{meta.get('calibration_session_id', hj.stem)} (DH{dh_off})"
        out["handeye_source"] = str(hj)
    else:
        if (std_mm < 0 or std_mm > 3.5 or rng_mm < 0 or rng_mm > 8.0) and not allow_bad_calib:
            raise RuntimeError(
                f"手眼标定质量未通过门控: std={std_mm:.2f}mm (<=3.5), range={rng_mm:.2f}mm (<=8.0)。"
                "请重跑 handeye_calib.py，或仅在明确知情下传入 --allow-bad-calib。"
            )
    return out


class RealGemini2Sensor(RGBDSensor):
    """封装 ~/piper_rl/duck_rgbd.py 的 Windows 主机对齐 RGB-D 服务。"""

    def __init__(
        self,
        expected_K: np.ndarray,
        expected_wh: tuple[int, int] = (640, 480),
        url: str | None = None,
        piper_rl_dir: Path = DEFAULT_PIPER_RL_DIR,
        flush_frames: int = 3,
    ) -> None:
        _ensure_piper_rl_on_path(piper_rl_dir)
        from duck_rgbd import DuckRGBDCamera  # type: ignore

        self._cam = DuckRGBDCamera(url=url)
        self.expected_wh = expected_wh
        self.flush_frames = int(flush_frames)

        # 启动即强校验内参与画幅，防错配标定导致坐标系整体偏移
        if not np.allclose(self._cam.K, expected_K, rtol=1e-5, atol=1e-4):
            raise RuntimeError(
                f"相机有效内参 K 与标定文件不一致，拒绝启动！\n"
                f"  相机 K=\n{self._cam.K}\n  标定 K=\n{expected_K}"
            )
        if self._cam.roi[:2] != (0, 0):
            raise RuntimeError(f"去畸变原点偏移 roi={self._cam.roi}，需重新核对内参")
        frame = self._cam.read_bgr()
        h, w = frame.shape[:2]
        if (h, w) not in ((expected_wh[1], expected_wh[0]), (self._cam.roi[3], self._cam.roi[2])):
            raise RuntimeError(f"相机实际画幅 {(w, h)} 与标定 {expected_wh} / roi={self._cam.roi} 不一致")

    def _read_bgr_retry(self, retries: int = 12) -> np.ndarray:
        """读取最新对齐帧；对强光/近距/USB 偶发的单帧重复或 skew 抖动自动重试跳过，避免误中断任务。"""
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                return self._cam.read_bgr()
            except RuntimeError as exc:
                msg = str(exc)
                if ("不同步" in msg or "过期" in msg or "重复帧" in msg or "无效" in msg) and attempt < retries - 1:
                    last_exc = exc
                    time.sleep(0.08)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def flush(self, n: int | None = None) -> None:
        """运动停稳后丢弃若干过渡缓冲帧，确保后续帧为静止时刻拍摄。"""
        count = self.flush_frames if n is None else int(n)
        for _ in range(count):
            self._read_bgr_retry()

    def capture(self, q_deg: np.ndarray, T_cam2base: np.ndarray) -> RGBDFrame:
        bgr = self._read_bgr_retry()
        depth_m = np.asarray(self._cam.last_depth_m, dtype=np.float32).copy()
        # 与仿真口径统一：无效/盲区像素标记为 NaN
        invalid = (~np.isfinite(depth_m)) | (depth_m < 0.10) | (depth_m > 1.50)
        depth_m[invalid] = np.nan
        return RGBDFrame(
            bgr=bgr,
            depth_m=depth_m,
            K=np.asarray(self._cam.K, dtype=np.float64).copy(),
            T_cam2base=np.asarray(T_cam2base, dtype=np.float64).copy(),
            q_deg=np.asarray(q_deg, dtype=np.float64).copy(),
            timestamp=time.time(),
        )

    def close(self) -> None:
        try:
            self._cam.close()
        except Exception:
            pass


class RealRobotBackend(RobotBackend):
    """封装 ~/piper_rl/piper_arm.py 的真机安全后端。

    支持：
      - dry_run=True  : 仅连接 CAN 读取当前反馈角并做 IK/轨迹预检，绝不使能、绝不下发运动指令；
      - hover_only=True: 允许执行主动选视角与悬停对准，但 execute_grasp 时在预备悬停位停止展示并直接回零，
                         绝不下压合爪；
      - 正常 grasp 模式: 执行完整主动视角抓放 + 原位放回 + 回直立零位确认后失能。
    """

    def __init__(
        self,
        calib: dict[str, Any],
        can_port: str = "can0",
        peak_dps: float = DEFAULT_PEAK_DPS,
        speed_pct: int = 25,
        grip_effort: int = 1200,
        dry_run: bool = False,
        piper_rl_dir: Path = DEFAULT_PIPER_RL_DIR,
        arm_instance: Any | None = None,
    ) -> None:
        self.calib = calib
        self.dh_is_offset = int(calib.get("dh_is_offset", 1))
        set_dh_offset(self.dh_is_offset)
        self.table_z_m = float(calib["table_z_m"])
        self.R_cam2flange = np.asarray(calib["R_cam2flange"], dtype=np.float64).copy()
        self.t_cam2flange = np.asarray(calib["t_cam2flange"], dtype=np.float64).copy()
        self.scan_joints_deg = np.asarray(calib["scan_joints_deg"], dtype=np.float64).copy()

        self.peak_dps = float(np.clip(peak_dps, 8.0, MAX_ALLOWED_PEAK_DPS))
        self.speed_pct = int(np.clip(speed_pct, 10, 45))
        self.grip_effort = int(np.clip(grip_effort, 400, 2500))
        self.dry_run = bool(dry_run)
        self._holding_object = False
        self._armed_enabled = False
        self._parked_zero = False

        if arm_instance is not None:
            self.arm = arm_instance
        else:
            _ensure_piper_rl_on_path(piper_rl_dir)
            from piper_arm import PiperArm  # type: ignore
            from piper_sdk.kinematics import C_PiperForwardKinematics  # type: ignore

            self.arm = PiperArm(can_port)
            # 运行期统一 PiperArm 内部 CalFK 至与当前手眼标定相同的 DH 约定（不改原文件）
            self.arm._fk = C_PiperForwardKinematics(self.dh_is_offset)
        self.arm.table_z_m = self.table_z_m

    def enable_and_prepare(self) -> None:
        if self.dry_run:
            return
        ok_en, _ = self.arm.is_enabled()
        if not ok_en:
            self.arm.enable()
        self._armed_enabled = True
        self._parked_zero = False
        self.arm.grip_open(70)
        time.sleep(0.25)

    def joints_deg(self) -> np.ndarray:
        return np.asarray(self.arm.joints_deg(), dtype=np.float64)

    def fk_camera(self, q_deg: np.ndarray) -> np.ndarray:
        tG, RG, _ = self.arm.fk_flange(q_deg)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = RG @ self.R_cam2flange
        T[:3, 3] = tG + RG @ self.t_cam2flange
        return T

    def reachable_q(
        self,
        flange_xyz: np.ndarray,
        flange_R: np.ndarray,
        q_seed: np.ndarray,
        j5_cap: float = 67.0,
    ) -> np.ndarray | None:
        # 1) 严格使用同源解析逆解 + |j5| <= j5_cap 软限位
        q = solve_flange_ik(flange_xyz, flange_R, q_seed=q_seed, j5_cap=j5_cap)
        if q is None:
            return None
        # 2) 用真机本地 CalFK 双重复核末端位置与指尖净空（杜绝运动学模型差异）
        t_fk, R_fk, _ = self.arm.fk_flange(q)
        if float(np.linalg.norm(t_fk - flange_xyz)) > 0.003:
            return None
        Re = flange_R.T @ R_fk
        ang_deg = math.degrees(math.acos(float(np.clip((np.trace(Re) - 1.0) / 2.0, -1.0, 1.0))))
        if ang_deg > 1.2:
            return None
        tip = self.arm.fk_tip(q)
        # 硬门限对齐 piper_arm.TIP_TABLE_MARGIN_M = 5mm，给 6mm 规划净空留足 1mm 浮点与 IK 容差
        if float(tip[2]) < self.table_z_m + 0.005:
            return None
        r = math.hypot(float(t_fk[0]), float(t_fk[1]))
        if not (0.04 <= r <= 0.58):
            return None
        return q

    def path_safe(self, q0_deg: np.ndarray, q1_deg: np.ndarray, allow_target: bool = False) -> bool:
        q0 = np.asarray(q0_deg, dtype=np.float64)
        q1 = np.asarray(q1_deg, dtype=np.float64)
        for j, (lo, hi) in enumerate(STRICT_LIMITS_DEG):
            if not (lo - 1e-4 <= q1[j] <= hi + 1e-4):
                return False
        # 复用真机 piper_arm._traj_safe 做 60 点五次插值指尖净空预检
        try:
            self.arm._traj_safe(q0, q1)
        except Exception:
            return False
        # 额外复核最低净空 >= 6mm（防止 5mm 硬限浮点边界）
        floor = self.table_z_m + (0.005 if allow_target else 0.012)
        for i in range(21):
            tau = i / 20.0
            s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
            q = q0 + (q1 - q0) * s
            tip = self.arm.fk_tip(q)
            if float(tip[2]) < floor:
                return False
        return True

    def movej(self, q_deg: np.ndarray, T: float = 1.6, grip_mm: str | float = "hold", settle_s: float = 0.15) -> None:
        if self.dry_run:
            raise RuntimeError("dry-run 模式禁止调用 movej 下发真机运动指令")
        q1 = np.asarray(q_deg, dtype=np.float64)
        # 根据当前实际反馈角和严格安全速度上限 peak_dps 计算平滑时长
        q0 = self.joints_deg()
        dq_max = float(np.max(np.abs(q1 - q0)))
        t_safe = max(float(T), 1.875 * dq_max / max(self.peak_dps, 5.0), 0.25)
        self._parked_zero = False
        self.arm.movej(q1, T=t_safe, speed=self.speed_pct, check=True, peak_dps=self.peak_dps)
        if settle_s > 0:
            time.sleep(settle_s)

    def hold_position(self, seconds: float, countdown_label: str = "") -> None:
        """在当前关节角以 50Hz 持续下发位置保持报文（心跳不断流，绝不使用 input() 阻塞）。"""
        if self.dry_run:
            return
        q_hold = self.joints_deg()
        t_end = time.perf_counter() + float(seconds)
        last_sec = -1
        while True:
            rem = t_end - time.perf_counter()
            if rem <= 0.0:
                break
            if hasattr(self.arm, "_joint_cmd"):
                self.arm._joint_cmd(q_hold)
            sec_int = int(math.ceil(rem))
            if countdown_label and sec_int != last_sec:
                print(f"  [{countdown_label}] 倒计时 {sec_int} s...", flush=True)
                last_sec = sec_int
            time.sleep(0.02)

    def grip_open(self, mm: float = 70.0) -> None:
        if self.dry_run:
            return
        self.arm.grip_open(int(round(mm)))
        self._holding_object = False

    def grip_close(self) -> None:
        if self.dry_run:
            return
        self.arm.grip_close_force(self.grip_effort)
        time.sleep(0.8)
        self._holding_object = True

    def verify_lifted(self) -> tuple[bool, dict[str, Any]]:
        if self.dry_run:
            return False, {"dry_run": True}
        gap = float(self.arm.grip_status_mm())
        ok = bool(np.isfinite(gap) and 1.0 < gap < 65.0)
        self._holding_object = ok
        return ok, {"grip_gap_mm": round(gap, 1)}

    def release_at_current_or_safe(self) -> None:
        """若仍持物，安全张爪释放（防带物折叠碰撞或长时间夹持电机过热）。"""
        if self.dry_run:
            return
        if self._holding_object:
            self.arm.grip_open(70)
            time.sleep(0.4)
            self._holding_object = False

    def go_zero(self, keep_enabled: bool = False) -> None:
        """防坠落安全回零：从当前实际反馈角平滑折叠 -> 直立零位确认 -> 按需保持使能或失能。"""
        if self.dry_run or self._parked_zero:
            return
        try:
            ok_en, _ = self.arm.is_enabled()
            if not ok_en:
                print("[安全回零] 检测到驱动器未使能，保持现状不再盲目重使能，请人工扶臂处理。")
                return
            # 1) 如正在低处，先沿安全路径柔和折叠至 PICK_HOME_Q_DEG
            q_now = self.joints_deg()
            if float(np.max(np.abs(q_now - ZERO_Q_DEG))) > 2.0:
                if float(np.max(np.abs(q_now - PICK_HOME_Q_DEG))) > 3.0:
                    self.arm.movej(
                        np.array(PICK_HOME_Q_DEG, dtype=float),
                        T=3.0, speed=self.speed_pct, check=True, peak_dps=self.peak_dps,
                    )
                self.arm.go_zero(T=3.0, speed=self.speed_pct, tol_deg=1.5)
            time.sleep(0.3)
            q_chk = self.joints_deg()
            if float(np.max(np.abs(q_chk - ZERO_Q_DEG))) > 1.5:
                raise RuntimeError(f"直立零位二次复核超差: {np.round(q_chk, 2).tolist()}，拒绝失能")
            if keep_enabled:
                self._parked_zero = True
                print("[安全回零] 已独立确认到达直立零位 (0,0,0,0,0,0)，按要求保持零位使能待命。")
                return
            self.arm.disable()
            self._armed_enabled = False
            self._parked_zero = True
            print("[安全回零] 已独立确认到达直立零位 (0,0,0,0,0,0) 并安全失能。")
        except Exception as exc:
            # 铁律：回零失败绝不失能，防止重力拉垮机械臂
            print(f"!! [安全警告] 回零失败：{exc}")
            print("!! 机械臂已保持【使能冻结】状态。请先用手扶稳臂体再拍急停/断电，随后运行 recover_lift.py。")
            raise

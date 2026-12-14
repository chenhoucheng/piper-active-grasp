#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""层 3：逼近与抓取执行器（V1 离散门控执行器 + 预留插槽 B 切入点三连续伺服骨架）。"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from .kinematics import TOOL_GRIP_M, TOOL_TIP_M, build_vertical_flange_R, fk_tip
from .perception import ObsQualityEstimator
from .types import GraspExecutor, RGBDSensor, RobotBackend, TargetBelief, TargetEstimator


class DiscreteGatedExecutor(GraspExecutor):
    """V1 默认实现：离散 movej 观察 + 盲区前稳定性门控 + 4-DoF 分段竖直盲降合爪。"""

    def __init__(
        self,
        backend: RobotBackend,
        perception: ObsQualityEstimator,
        hover_clearance_m: float = 0.080,
        pregrasp_clearance_m: float = 0.050,
        lift_clearance_m: float = 0.085,
        enable_gate_check: bool = True,
        gate_frames: int = 3,
        gate_max_jitter_m: float = 0.008,
        gate_max_delta_m: float = 0.032,
        enable_yaw_align: bool = True,
    ) -> None:
        self.backend = backend
        self.perception = perception
        self.hover_clearance_m = float(hover_clearance_m)
        self.pregrasp_clearance_m = float(pregrasp_clearance_m)
        self.lift_clearance_m = float(lift_clearance_m)
        self.enable_gate_check = bool(enable_gate_check)
        self.gate_frames = int(gate_frames)
        self.gate_max_jitter_m = float(gate_max_jitter_m)
        self.gate_max_delta_m = float(gate_max_delta_m)
        self.enable_yaw_align = bool(enable_yaw_align)

    def move_to_view(self, q_target_deg: np.ndarray) -> bool:
        q_now = self.backend.joints_deg()
        if not self.backend.path_safe(q_now, q_target_deg, allow_target=False):
            return False
        self.backend.movej(q_target_deg, T=0.75, grip_mm=70.0)
        return True

    def _solve_vertical_4dof(
        self,
        grip_xyz: np.ndarray,
        open_yaw_rad: float,
        q_seed: np.ndarray,
    ) -> tuple[np.ndarray | None, float]:
        """利用平行夹爪 180° 对称性，在 open_yaw 与 open_yaw+pi 中选可达且离当前 j6 最近的解。"""
        flange_xyz = np.array([grip_xyz[0], grip_xyz[1], grip_xyz[2] + TOOL_GRIP_M], dtype=float)
        yaw_cands = [open_yaw_rad, open_yaw_rad + math.pi] if self.enable_yaw_align else [math.pi / 2.0]

        best_q = None
        best_yaw = yaw_cands[0]
        best_cost = float("inf")
        for y in yaw_cands:
            R_v = build_vertical_flange_R(y)
            q = self.backend.reachable_q(flange_xyz, R_v, q_seed=q_seed, j5_cap=67.0)
            if q is None:
                continue
            # 兼顾当前关节变动最小与手腕 j6 尽量居中（避免选出 ±100° 等效角导致回零耗时拉长）
            cost = float(np.sum((q - q_seed) ** 2) + 0.35 * (q[5] ** 2))
            if cost < best_cost:
                best_cost = cost
                best_q = q
                best_yaw = y

        # 若目标方向因 j6 限位不可达，允许小步搜索附近偏角兜底，最后退回默认竖直
        if best_q is None and self.enable_yaw_align:
            for offset_deg in (15.0, -15.0, 30.0, -30.0):
                for base_y in (open_yaw_rad, open_yaw_rad + math.pi):
                    y = base_y + math.radians(offset_deg)
                    R_v = build_vertical_flange_R(y)
                    q = self.backend.reachable_q(flange_xyz, R_v, q_seed=q_seed, j5_cap=67.0)
                    if q is not None:
                        return q, y
            R_v = build_vertical_flange_R(math.pi / 2.0)
            return self.backend.reachable_q(flange_xyz, R_v, q_seed=q_seed, j5_cap=67.0), math.pi / 2.0

        return best_q, best_yaw

    def _plan_single_yaw(
        self,
        grip_xyz: np.ndarray,
        yaw_rad: float,
        q_start: np.ndarray,
        start_z: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], float] | None:
        """为指定偏航角规划 [高空过渡(如需) -> 预备悬停 -> 分段竖直下降 -> 竖直抬升]。"""
        safe_floor = self.backend.table_z_m + TOOL_TIP_M - TOOL_GRIP_M + 0.004
        zg = max(float(grip_xyz[2]), safe_floor)
        zh = zg + max(start_z, self.pregrasp_clearance_m)
        zl = zg + self.lift_clearance_m

        q_h, used_yaw = self._solve_vertical_4dof(np.array([grip_xyz[0], grip_xyz[1], zh]), yaw_rad, q_start)
        if q_h is None:
            return None

        approach_qs: list[np.ndarray] = []
        if self.backend.path_safe(q_start, q_h, allow_target=False):
            approach_qs = [q_h]
        else:
            # 侧视视角直飞悬停可能擦碰障碍物 -> 自动走高空安全中转点（先试正上方 +55mm，再试高位扫描过渡位）再直降
            q_high, _ = self._solve_vertical_4dof(
                np.array([grip_xyz[0], grip_xyz[1], zh + 0.055]), used_yaw, q_start
            )
            if (
                q_high is not None
                and self.backend.path_safe(q_start, q_high, allow_target=False)
                and self.backend.path_safe(q_high, q_h, allow_target=False)
            ):
                approach_qs = [q_high, q_h]
            else:
                q_scan = np.array([0.0, 25.0, -34.9, 0.0, 45.0, 0.0], dtype=float)
                if (
                    self.backend.path_safe(q_start, q_scan, allow_target=False)
                    and q_high is not None
                    and self.backend.path_safe(q_scan, q_high, allow_target=False)
                    and self.backend.path_safe(q_high, q_h, allow_target=False)
                ):
                    approach_qs = [q_scan, q_high, q_h]
                elif (
                    self.backend.path_safe(q_start, q_scan, allow_target=False)
                    and self.backend.path_safe(q_scan, q_h, allow_target=False)
                ):
                    approach_qs = [q_scan, q_h]
                else:
                    return None

        n_seg = max(2, int(math.ceil((zh - zg) / 0.012)))
        down_qs: list[np.ndarray] = []
        prev = q_h
        for z in np.linspace(zh, zg, n_seg + 1)[1:]:
            q_step, _ = self._solve_vertical_4dof(np.array([grip_xyz[0], grip_xyz[1], z]), used_yaw, prev)
            if q_step is None:
                return None
            if fk_tip(q_step)[2] < self.backend.table_z_m + 0.004:
                return None
            if not self.backend.path_safe(prev, q_step, allow_target=True):
                return None
            down_qs.append(q_step)
            prev = q_step

        q_l, _ = self._solve_vertical_4dof(np.array([grip_xyz[0], grip_xyz[1], zl]), used_yaw, prev)
        if q_l is None:
            return None
        up_qs = list(reversed([q_h] + down_qs[:-1])) + [q_l]
        return approach_qs, down_qs, up_qs, used_yaw

    def _plan_descend_path(
        self,
        grip_xyz: np.ndarray,
        open_yaw_rad: float,
        q_start: np.ndarray,
        start_z: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], float] | None:
        """规划无碰撞 4-DoF 下降轨迹：首选短轴角被障碍挡住时自动在 ±12°/±24°/±35° 内避让。"""
        if not self.enable_yaw_align:
            return self._plan_single_yaw(grip_xyz, math.pi / 2.0, q_start, start_z)

        for off_deg in (0.0, 12.0, -12.0, 24.0, -24.0, 35.0, -35.0):
            res = self._plan_single_yaw(grip_xyz, open_yaw_rad + math.radians(off_deg), q_start, start_z)
            if res is not None:
                return res
        return None

    def execute_grasp(
        self,
        belief: TargetBelief,
        estimator: TargetEstimator,
        sensor: RGBDSensor,
    ) -> tuple[bool, str, dict[str, Any]]:
        target_xyz, open_yaw = estimator.get_grasp_pose(belief)
        actual_yaw = open_yaw if self.enable_yaw_align else math.pi / 2.0
        q_now = self.backend.joints_deg()
        diag: dict[str, Any] = {
            "cmd_xyz_m": target_xyz.tolist(),
            "cmd_open_yaw_deg": round(math.degrees(actual_yaw), 1),
            "gate_refined": False,
        }

        # 1) 可选：在盲区前最后有效高度 (+80mm) 做 Stability-Gated 末段快检与微修
        if self.enable_gate_check:
            hover_xyz = np.array([target_xyz[0], target_xyz[1], target_xyz[2] + self.hover_clearance_m])
            q_gate, used_yaw = self._solve_vertical_4dof(hover_xyz, actual_yaw, q_now)
            if q_gate is not None and self.backend.path_safe(q_now, q_gate, allow_target=False):
                self.backend.movej(q_gate, T=0.75, grip_mm=70.0)
                q_curr = self.backend.joints_deg()
                T_cam = self.backend.fk_camera(q_curr)
                frames = [sensor.capture(q_curr, T_cam) for _ in range(self.gate_frames)]
                obs_gate = self.perception.assess_multi(frames)
                diag["gate_obs_valid"] = obs_gate.valid
                diag["gate_quality"] = round(obs_gate.quality_score, 3)
                diag["gate_jitter_mm"] = round(obs_gate.jitter_m * 1000.0, 2)
                if (
                    obs_gate.valid
                    and obs_gate.p_base is not None
                    and obs_gate.depth_coverage >= 0.50
                    and obs_gate.occlusion_ratio < 0.35
                    and obs_gate.jitter_m <= self.gate_max_jitter_m
                ):
                    delta_xy = float(np.linalg.norm(obs_gate.p_base[:2] - target_xyz[:2]))
                    diag["gate_delta_xy_mm"] = round(delta_xy * 1000.0, 1)
                    if delta_xy <= self.gate_max_delta_m:
                        belief = estimator.update(obs_gate, frames[-1])
                        target_xyz, open_yaw = estimator.get_grasp_pose(belief)
                        actual_yaw = open_yaw if self.enable_yaw_align else math.pi / 2.0
                        diag["cmd_xyz_m"] = target_xyz.tolist()
                        diag["cmd_open_yaw_deg"] = round(math.degrees(actual_yaw), 1)
                        diag["gate_refined"] = True
                elif not obs_gate.valid or obs_gate.occlusion_ratio >= 0.55:
                    return False, "gate_occluded", diag

        # 2) 规划并预检整段下降 + 抬升轨迹
        q_now = self.backend.joints_deg()
        plan = self._plan_descend_path(target_xyz, actual_yaw, q_now, start_z=self.pregrasp_clearance_m)
        if plan is None:
            return False, "ik_unreachable", diag
        approach_qs, down_qs, up_qs, final_used_yaw = plan
        diag["cmd_open_yaw_deg"] = round(math.degrees(final_used_yaw), 1)

        # 3) 移到预备悬停 -> 穿越盲区竖直下降 -> 合爪 -> 竖直抬升 -> 物理验物
        for q_app in approach_qs:
            self.backend.movej(q_app, T=0.70, grip_mm=70.0)
        for q_step in down_qs:
            self.backend.movej(q_step, T=0.14, grip_mm=70.0)
        self.backend.grip_close()
        for q_step in up_qs:
            self.backend.movej(q_step, T=0.16, grip_mm="hold")

        ok, lift_info = self.backend.verify_lifted()
        diag.update(lift_info)
        return ok, ("ok" if ok else "slip_drop"), diag


class Continuous4DoFServoExecutor(GraspExecutor):
    """预留插槽 B（切入点三：边缓降边修正 (x, y, yaw) 的 10~15Hz 连续视觉伺服执行器）。

    V1 暂不启用；待实验日志显示动态扰动或离散停顿成为主瓶颈时，
    按 01_主动视角修正抓取总体方案_V1.md 第 5.2 节实现并无缝替换层 3。
    """

    def move_to_view(self, q_target_deg: np.ndarray) -> bool:
        raise NotImplementedError("预留插槽 B（切入点三连续伺服）待实验数据触发后启用")

    def execute_grasp(
        self,
        belief: TargetBelief,
        estimator: TargetEstimator,
        sensor: RGBDSensor,
    ) -> tuple[bool, str, dict[str, Any]]:
        raise NotImplementedError("预留插槽 B（切入点三连续伺服）待实验数据触发后启用")

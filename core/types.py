#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三层解耦架构的统一数据结构与抽象接口（预留切入点二/三扩展插槽）。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class RGBDFrame:
    bgr: np.ndarray            # (H, W, 3) uint8
    depth_m: np.ndarray        # (H, W) float32，米；无效/盲区像素为 NaN
    K: np.ndarray              # (3, 3) float64，相机内参
    T_cam2base: np.ndarray     # (4, 4) float64，OpenCV 相机系 -> 基座系
    q_deg: np.ndarray          # (6,) float64，当前关节反馈角（度）
    timestamp: float = 0.0


@dataclass
class ObsAssessment:
    valid: bool
    quality_score: float                           # S_obs in [0, 1]
    depth_coverage: float                          # eta_d in [0, 1]
    occlusion_ratio: float                         # eta_occ in [0, 1]
    jitter_m: float = 0.0                          # 多帧位置跨度（米）
    occluder_dir_base: np.ndarray | None = None    # (3,) 基座系水平遮挡方向（目标->遮挡物）
    occluder_points_base: np.ndarray | None = None # (M, 3) 近景障碍物表面点（供射线遮挡预检）
    p_cam: np.ndarray | None = None                # (3,) 相机系观测位置
    p_base: np.ndarray | None = None               # (3,) 基座系观测位置
    cov_base: np.ndarray | None = None             # (3, 3) 基座系各向异性协方差
    points_base: np.ndarray | None = None          # (N, 3) 目标基座系点云
    table_z_est: float | None = None               # 本帧估测桌面高度
    cam_ray_base: np.ndarray | None = None         # (3,) 相机->目标单位视线向量
    duck_pixels: int = 0
    reason: str = ""


@dataclass
class TargetBelief:
    mean_xyz: np.ndarray                           # (3,) 融合后基座系目标中心
    cov_xyz: np.ndarray                            # (3, 3) 融合后后验协方差
    yaw_cos2: float = 1.0                          # cos(2*phi) 平滑（夹爪开合方向）
    yaw_sin2: float = 0.0                          # sin(2*phi) 平滑
    yaw_valid: bool = False                        # 是否已估出可靠主轴方向
    n_views: int = 0                               # 已融合视角数
    visited_rays: list[np.ndarray] = field(default_factory=list)
    history_xyz: list[np.ndarray] = field(default_factory=list)
    history_yaw: list[float] = field(default_factory=list)
    merged_points: np.ndarray | None = None        # 累积体素去重后的目标点云
    occluder_points: np.ndarray | None = None      # 累积近景障碍物点云
    last_occluder_dir: np.ndarray | None = None
    last_quality: float = 0.0
    last_occlusion: float = 0.0
    # --- 预留插槽 A（切入点二：单臂自参考 RSE）扩展字段，V1 置 None ---
    rse_delta_cam: np.ndarray | None = None

    @property
    def yaw_rad(self) -> float:
        return 0.5 * float(np.arctan2(self.yaw_sin2, self.yaw_cos2))

    @property
    def xy_std_max_m(self) -> float:
        eigvals = np.linalg.eigvalsh(self.cov_xyz[:2, :2])
        return float(np.sqrt(max(float(np.max(eigvals)), 0.0)))


@dataclass
class CandidateView:
    q_deg: np.ndarray          # (6,) 合法可达关节解
    cam_pos: np.ndarray        # (3,) 基座系相机光心位置
    ray_base: np.ndarray       # (3,) 相机->目标单位视线向量
    dist_m: float
    beta_deg: float
    theta_deg: float
    score: float = 0.0
    info_gain: float = 0.0
    vis_clear: float = 0.0
    move_cost: float = 0.0


@dataclass
class GraspResult:
    success: bool
    failure_mode: str          # ok | detect_fail | occlusion_abort | ik_unreachable | xy_miss | yaw_miss | slip_drop | collision | gate_reject
    method: str
    scenario: str
    seed: int
    n_views: int = 0
    n_recoveries: int = 0
    pos_err_mm: float = -1.0
    yaw_err_deg: float = -1.0
    final_xy_std_mm: float = -1.0
    cycle_time_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class RGBDSensor(ABC):
    """相机传感器抽象（仿真 OSMesa 与真机 Orbbec Gemini 2 共用）。"""

    @abstractmethod
    def capture(self, q_deg: np.ndarray, T_cam2base: np.ndarray) -> RGBDFrame:
        raise NotImplementedError


class RobotBackend(ABC):
    """机械臂统一后端抽象（MuJoCo 仿真与真机 piper_arm.py 共用）。"""

    table_z_m: float
    R_cam2flange: np.ndarray
    t_cam2flange: np.ndarray

    @abstractmethod
    def joints_deg(self) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def fk_camera(self, q_deg: np.ndarray) -> np.ndarray:
        """返回 4x4 T_cam2base（OpenCV 相机约定：+Z 向前）。"""
        raise NotImplementedError

    @abstractmethod
    def reachable_q(
        self,
        flange_xyz: np.ndarray,
        flange_R: np.ndarray,
        q_seed: np.ndarray,
        j5_cap: float = 67.0,
    ) -> np.ndarray | None:
        raise NotImplementedError

    @abstractmethod
    def path_safe(self, q0_deg: np.ndarray, q1_deg: np.ndarray, allow_target: bool = False) -> bool:
        raise NotImplementedError

    @abstractmethod
    def movej(self, q_deg: np.ndarray, T: float = 2.0, grip_mm: str | float = "hold") -> None:
        raise NotImplementedError

    @abstractmethod
    def grip_open(self, mm: float = 70.0) -> None:
        raise NotImplementedError

    @abstractmethod
    def grip_close(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def verify_lifted(self) -> tuple[bool, dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def go_zero(self) -> None:
        raise NotImplementedError


class TargetEstimator(ABC):
    """层 2 抽象接口（预留插槽 A：V1 为 BaseFrameFusionEstimator，V2 可插拔切入点二 RSE）。"""

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def update(self, obs: ObsAssessment, frame: RGBDFrame) -> TargetBelief:
        raise NotImplementedError

    @abstractmethod
    def get_grasp_pose(self, belief: TargetBelief) -> tuple[np.ndarray, float]:
        """返回 (夹持中心 target_xyz_m, 期望夹爪开合方向角 open_yaw_rad)。"""
        raise NotImplementedError


class GraspExecutor(ABC):
    """层 3 抽象接口（预留插槽 B：V1 为离散门控执行器，V2 可插拔切入点三 4-DoF 连续伺服）。"""

    @abstractmethod
    def move_to_view(self, q_target_deg: np.ndarray) -> bool:
        raise NotImplementedError

    @abstractmethod
    def execute_grasp(
        self,
        belief: TargetBelief,
        estimator: TargetEstimator,
        sensor: RGBDSensor,
    ) -> tuple[bool, str, dict[str, Any]]:
        raise NotImplementedError

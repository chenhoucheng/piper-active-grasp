#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""层 2：目标估计与多视角信息融合（V1 默认实现 + 预留插槽 A 切入点二 RSE）。"""
from __future__ import annotations

import math
import numpy as np

from .kinematics import TOOL_GRIP_M, TOOL_TIP_M
from .types import ObsAssessment, RGBDFrame, TargetBelief, TargetEstimator


def _voxel_downsample(pts: np.ndarray, voxel_m: float = 0.003) -> np.ndarray:
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / voxel_m).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


class BaseFrameFusionEstimator(TargetEstimator):
    """V1 默认实现：基座系各向异性逆协方差融合 + 多视角点云 2D PCA 短轴偏航估计。"""

    def __init__(
        self,
        table_z_m: float = 0.0,
        yaw_ema: float = 0.6,
        min_pca_ratio: float = 1.25,
    ) -> None:
        self.table_z_m = float(table_z_m)
        self.yaw_ema = float(yaw_ema)
        self.min_pca_ratio = float(min_pca_ratio)
        self._belief: TargetBelief | None = None

    def reset(self) -> None:
        self._belief = None

    def update(self, obs: ObsAssessment, frame: RGBDFrame) -> TargetBelief:
        assert obs.valid and obs.p_base is not None and obs.cov_base is not None
        p_obs = np.asarray(obs.p_base, dtype=np.float64)
        cov_obs = np.asarray(obs.cov_base, dtype=np.float64) + 1e-8 * np.eye(3)

        if self._belief is None:
            b = TargetBelief(
                mean_xyz=p_obs.copy(),
                cov_xyz=cov_obs.copy(),
                n_views=1,
            )
            if obs.cam_ray_base is not None:
                b.visited_rays.append(obs.cam_ray_base.copy())
            b.history_xyz.append(p_obs.copy())
            if obs.points_base is not None and len(obs.points_base) > 0:
                b.merged_points = _voxel_downsample(obs.points_base, 0.003)
            b.occluder_points = obs.occluder_points_base
            b.last_occluder_dir = obs.occluder_dir_base
            b.last_quality = obs.quality_score
            b.last_occlusion = obs.occlusion_ratio
            self._belief = b
        else:
            b = self._belief
            # 1) Information Filter 逆协方差融合（自动采信每个视角的高精度横向维度）
            inv_cur = np.linalg.inv(b.cov_xyz + 1e-9 * np.eye(3))
            inv_obs = np.linalg.inv(cov_obs)
            cov_new = np.linalg.inv(inv_cur + inv_obs)
            mean_new = cov_new @ (inv_cur @ b.mean_xyz + inv_obs @ p_obs)

            b.mean_xyz = mean_new
            b.cov_xyz = cov_new
            b.n_views += 1
            if obs.cam_ray_base is not None:
                b.visited_rays.append(obs.cam_ray_base.copy())
            b.history_xyz.append(p_obs.copy())

            # 2) 累积体素去重后的多视角点云：
            #    若此前仅靠严重被遮挡的残缺视角建点，而当前拿到了低遮挡清晰视角，
            #    直接用干净视角重置点云，防止残缺边缘污染质心和 2D PCA 主轴！
            if obs.points_base is not None and len(obs.points_base) > 0:
                if b.last_occlusion > 0.32 and obs.occlusion_ratio < 0.18 and obs.quality_score > 0.55:
                    b.merged_points = _voxel_downsample(obs.points_base, 0.003)
                    # 同时给干净视角更高信任度，摆脱被遮挡初帧的偏置拉扯
                    b.mean_xyz[:2] = 0.25 * b.mean_xyz[:2] + 0.75 * p_obs[:2]
                    b.yaw_valid = False
                else:
                    near = np.linalg.norm(obs.points_base[:, :2] - b.mean_xyz[:2], axis=1) < 0.095
                    clean_pts = obs.points_base[near]
                    if len(clean_pts) > 0:
                        if b.merged_points is None or len(b.merged_points) == 0:
                            b.merged_points = _voxel_downsample(clean_pts, 0.003)
                        else:
                            b.merged_points = _voxel_downsample(
                                np.vstack([b.merged_points, clean_pts]), 0.003
                            )
                # 多视角互补后，融合点云的 XY 包围盒几何中心比单面中位数更接近真实质心
                if b.merged_points is not None and b.n_views >= 2 and len(b.merged_points) >= 40 and obs.occlusion_ratio < 0.25:
                    lo_xy = np.percentile(b.merged_points[:, :2], 5, axis=0)
                    hi_xy = np.percentile(b.merged_points[:, :2], 95, axis=0)
                    bbox_xy = 0.5 * (lo_xy + hi_xy)
                    b.mean_xyz[:2] = 0.50 * b.mean_xyz[:2] + 0.50 * bbox_xy

            # 3) 累积障碍物点云
            if obs.occluder_points_base is not None and len(obs.occluder_points_base) > 0:
                if b.occluder_points is None or len(b.occluder_points) == 0:
                    b.occluder_points = _voxel_downsample(obs.occluder_points_base, 0.006)
                else:
                    b.occluder_points = _voxel_downsample(
                        np.vstack([b.occluder_points, obs.occluder_points_base]), 0.006
                    )
            if obs.occluder_dir_base is not None:
                b.last_occluder_dir = obs.occluder_dir_base
            b.last_quality = obs.quality_score
            b.last_occlusion = obs.occlusion_ratio

        # 4) 在累积点云的水平面做 2D PCA，求夹爪开合方向（垂直于物体长轴）
        self._update_yaw_pca(self._belief)
        return self._belief

    def _update_yaw_pca(self, b: TargetBelief) -> None:
        if b.merged_points is None or len(b.merged_points) < 35:
            return
        pts = b.merged_points
        # 取主体中上段点云（排除极低噪点）做水平面 PCA
        xy = pts[:, :2]
        mu = np.mean(xy, axis=0)
        cov = np.cov((xy - mu).T)
        eigvals, eigvecs = np.linalg.eigh(cov)  # 升序：[短轴, 长轴]
        l_short, l_long = float(max(eigvals[0], 1e-9)), float(max(eigvals[1], 1e-9))
        if l_long / l_short < self.min_pca_ratio:
            return
        # 短轴特征向量 = 夹爪两指应沿该方向开合以夹住窄腰
        short_vec = eigvecs[:, 0]
        phi = math.atan2(float(short_vec[1]), float(short_vec[0]))
        c2, s2 = math.cos(2.0 * phi), math.sin(2.0 * phi)
        if not b.yaw_valid:
            b.yaw_cos2, b.yaw_sin2 = c2, s2
            b.yaw_valid = True
        else:
            a = self.yaw_ema
            b.yaw_cos2 = (1.0 - a) * b.yaw_cos2 + a * c2
            b.yaw_sin2 = (1.0 - a) * b.yaw_sin2 + a * s2
        b.history_yaw.append(b.yaw_rad)

    def get_grasp_pose(self, belief: TargetBelief) -> tuple[np.ndarray, float]:
        """返回安全的夹持中心 xyz 与期望夹爪开合方向角（rad）。"""
        xyz = belief.mean_xyz.copy()
        # 与真机 pick_duck_real.py 保持一致的指尖净空安全下限（≥6mm）
        safe_grip_z = self.table_z_m + (TOOL_TIP_M - TOOL_GRIP_M) + 0.006
        # 小黄鸭抓点优先落于安全下限（~51mm），夹爪指腹覆盖桌面 6~36mm 稳抱鸭身
        xyz[2] = max(safe_grip_z, min(float(xyz[2]), self.table_z_m + 0.056))
        open_yaw = belief.yaw_rad if belief.yaw_valid else math.pi / 2.0
        return xyz, open_yaw


class SelfRefRSEEstimator(TargetEstimator):
    """预留插槽 A（切入点二：利用画面底部自带夹爪入镜的单臂相对视觉伺服 RSE）。

    V1 暂不启用；待 Step 2/3 实验日志若暴露系统性标定/下垂残差（5~15mm）时，
    按 01_主动视角修正抓取总体方案_V1.md 第 5.1 节实现并无缝替换层 2。
    """

    def __init__(self, finger_ref_cam: np.ndarray | None = None) -> None:
        self.finger_ref_cam = finger_ref_cam

    def reset(self) -> None:
        raise NotImplementedError("预留插槽 A（切入点二 RSE）待实验数据触发后启用")

    def update(self, obs: ObsAssessment, frame: RGBDFrame) -> TargetBelief:
        raise NotImplementedError("预留插槽 A（切入点二 RSE）待实验数据触发后启用")

    def get_grasp_pose(self, belief: TargetBelief) -> tuple[np.ndarray, float]:
        raise NotImplementedError("预留插槽 A（切入点二 RSE）待实验数据触发后启用")

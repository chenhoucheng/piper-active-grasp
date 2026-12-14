#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 规划与控制模块：边靠近边在线自标定规划器（ApproachCalibPlanner）与三档盲判自适应状态机。

核心设计：
  1. 消除 V1 的“大幅侧摆 -> 折返悬停”冗余动作，将视角采样约束在“朝目标递减距离的靠近走廊”内；
  2. 未知外参误差下的三档盲判自适应切换（基于前 2 步小角度顺路观察的静态背景重投影一致性残差 e_cons）：
     - 档位 1 Fast-Track（极小误差，e_cons < 4.5px）：冻结外参，仅 2 步小角度顺路观察即直接下落抓取；
     - 档位 2 Mid-Confirm（中等误差，4.5px <= e_cons < 10.0px）：仅补 1 步小角度确认（<=22°），
       若残差收敛则 3 步直接抓取，若暴露出隐藏大误差则自动升级至档位 3；
     - 档位 3 Active Self-Calib（较大误差，e_cons >= 10.0px 或匹配不足）：自动扩容至 3~4 步并放宽角度上限，
       通过舒尔补 D-最优信息增益主动叠加正交微旋激励（防纯平移 AX=XB 退化），在线修正手眼外参并持久化。
  3. 硬件无关：复用 core/types.py 的 RobotBackend / RGBDSensor 接口，仿真与真机零改动共用。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .estimator import BaseFrameFusionEstimator
from .executor import DiscreteGatedExecutor
from .fsm import BACKUP_SCAN_QS_DEG, DEFAULT_SCAN_Q_DEG, _finalize_failure_mode
from .kinematics import TOOL_GRIP_M, build_camera_R_cv, build_vertical_flange_R, fk_flange, fk_tip
from .online_calib import (
    OnlineHandEyeCalibrator,
    ViewMeasurement,
    backproject_ray_to_plane,
    extract_static_orb_features,
    make_T,
    so3_log_angle_deg,
)
from .perception import ObsQualityEstimator
from .rse_servo import HoverRSECalibration, SelfRefRSEEstimator
from .types import GraspResult, RGBDFrame, RGBDSensor, RobotBackend, TargetBelief


@dataclass
class ApproachViewCandidate:
    q_deg: np.ndarray
    cam_pos: np.ndarray
    dist_m: float
    beta_deg: float
    theta_deg: float
    roll_deg: float
    score: float
    calib_ig: float
    approach_progress: float
    move_norm_deg: float


def _extract_rgb_centroid(bgr: np.ndarray, perception: ObsQualityEstimator) -> tuple[np.ndarray | None, int]:
    """纯 RGB 目标质心提取（深度全空洞时依然可靠，取最大连通域避免噪点干扰）。"""
    mask = perception.target_mask(bgr)
    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_lbl <= 1:
        return None, 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_i = int(np.argmax(areas)) + 1
    area = int(stats[best_i, cv2.CC_STAT_AREA])
    if area < 40:
        return None, area
    cx, cy = float(centroids[best_i, 0]), float(centroids[best_i, 1])
    return np.array([cx, cy], dtype=np.float64), area


def _backend_flange_T(backend: RobotBackend, q_deg: np.ndarray) -> np.ndarray:
    """统一获取后端法兰位姿：若后端提供精确 fk_flange_pose（如仿真 link6）则优先使用，否则走 DH fk_flange。"""
    fn = getattr(backend, "fk_flange_pose", None)
    if callable(fn):
        return np.asarray(fn(q_deg), dtype=np.float64).reshape(4, 4)
    t_f, R_f = fk_flange(q_deg)
    return make_T(R_f, t_f)


def _capture_view_measurement(
    backend: RobotBackend,
    sensor: RGBDSensor,
    perception: ObsQualityEstimator,
    calibrator: OnlineHandEyeCalibrator,
    n_frames: int = 3,
    force_rgb_only: bool = False,
    frame_hook: Callable[[str, RGBDFrame], None] | None = None,
    tag: str = "",
) -> tuple[ViewMeasurement | None, object, RGBDFrame]:
    """停稳后采集多帧并构造与外参解耦的 ViewMeasurement（仅存法兰 FK + 原始相机观测）。"""
    q_now = backend.joints_deg()
    T_flange = _backend_flange_T(backend, q_now)
    T_cam_est = calibrator.fk_camera_est(T_flange)

    frames = [sensor.capture(q_now, T_cam_est) for _ in range(n_frames)]
    if frame_hook is not None and frames:
        frame_hook(tag, frames[-1])

    # 注意：用当前估计外参覆盖 frame.T_cam2base 以供 perception 做一致的基座系评估
    for fr in frames:
        fr.T_cam2base = T_cam_est.copy()
        if force_rgb_only:
            fr.depth_m = np.full_like(fr.depth_m, np.nan)

    obs = perception.assess_multi(frames)
    uv_obs, n_px = _extract_rgb_centroid(frames[-1].bgr, perception)
    if uv_obs is None:
        return None, obs, frames[-1]

    depth_valid = (
        (not force_rgb_only)
        and bool(obs.valid)
        and (obs.p_cam is not None)
        and (float(obs.depth_coverage) >= 0.30)
        and (float(obs.p_cam[2]) >= 0.115)
    )
    quality = float(obs.quality_score) if depth_valid else min(0.85, max(0.35, n_px / 2000.0))
    kp_uv, kp_desc, kp_p3d = extract_static_orb_features(
        frames[-1].bgr,
        None if force_rgb_only else frames[-1].depth_m,
        frames[-1].K,
    )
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
        depth_map=None if force_rgb_only else frames[-1].depth_m.copy(),
        kp_uv=kp_uv,
        kp_desc=kp_desc,
        kp_p3d_cam=kp_p3d,
    )
    return meas, obs, frames[-1]


class ApproachCalibPlanner:
    """边靠近边在线自标定规划器：按当前模式动态调节探索幅度与主动激励权重。"""

    def __init__(
        self,
        image_wh: tuple[int, int] = (640, 480),
        min_tip_clearance_m: float = 0.015,
        real_anti_glare_band: bool = False,
    ) -> None:
        self.image_wh = (int(image_wh[0]), int(image_wh[1]))
        self.min_tip_clearance_m = float(min_tip_clearance_m)
        self.real_anti_glare_band = bool(real_anti_glare_band)

    def _target_in_safe_fov(
        self,
        T_cam2base: np.ndarray,
        K: np.ndarray,
        target_xyz: np.ndarray,
    ) -> bool:
        W, H = self.image_wh
        R = T_cam2base[:3, :3]
        t = T_cam2base[:3, 3]
        p_c = R.T @ (target_xyz - t)
        if not (0.14 <= p_c[2] <= 0.55):
            return False
        u = float(K[0, 0] * p_c[0] / p_c[2] + K[0, 2])
        v = float(K[1, 1] * p_c[1] / p_c[2] + K[1, 2])
        return (75.0 <= u <= W - 75.0) and (55.0 <= v <= H - 85.0)

    def select_next_approach_view(
        self,
        mode: str,
        step_idx: int,
        p_obj_est: np.ndarray,
        calibrator: OnlineHandEyeCalibrator,
        backend: RobotBackend,
        K: np.ndarray,
        q_now: np.ndarray,
        visited_cam_dirs: list[np.ndarray],
        include_depth_in_ig: bool = True,
        occluder_pts_base: np.ndarray | None = None,
        occluder_dir_base: np.ndarray | None = None,
    ) -> ApproachViewCandidate | None:
        """在朝目标靠近的走廊中挑选下一个观察位。

        mode:
          - 'fast_track'      : 极小角度、沿途顺路推进（最小化关节行程，单步 <= 22°~25°）
          - 'mid_confirm'     : 中等误差 1 步小角度确认与轻度正交激励（单步 <= 22°~26°）
          - 'self_calib'      : 主动正交微旋激励（最大化舒尔补 D-最优外参信息增益，单步 <= 38°~42°）
          - 'linear_ablation' : 纯直线靠近对照组（固定 theta=0, roll=0，无主动微旋激励）
        """
        target = np.asarray(p_obj_est, dtype=np.float64).copy()
        target[2] = max(target[2], backend.table_z_m + 0.028)

        T_f_now = _backend_flange_T(backend, q_now)
        R_f_now = T_f_now[:3, :3]
        T_cam_now = calibrator.fk_camera_est(T_f_now)
        cam_now = T_cam_now[:3, 3]
        cur_dist = float(np.linalg.norm(cam_now - target))

        rad_xy = np.array([target[0], target[1], 0.0], dtype=np.float64)
        rn = float(np.linalg.norm(rad_xy))
        rad_xy = rad_xy / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        tan_xy = np.array([-rad_xy[1], rad_xy[0], 0.0], dtype=np.float64)

        if mode == "fast_track":
            if self.real_anti_glare_band:
                # 真机 Gemini 2 黄金无盲区/无顶光反光带（d=300~360mm, β=32~44°）
                dists = [0.33, 0.30, 0.36]
                betas = [32.0, 38.0, 44.0]
                thetas = [-16.0, 16.0, 0.0]
                rolls = [12.0, -12.0, 0.0]
                max_step_deg = 28.0
                max_arm_step_deg = 26.0
                min_step_deg = 12.0
            else:
                # 顺路靠近：距离明显拉近至抓前区，倾角与偏角极小，追求最小动作幅度
                dists = [max(0.20, min(0.27, cur_dist - 0.07)), 0.24, 0.28]
                betas = [12.0, 18.0, 24.0, 30.0]
                thetas = [-15.0, 0.0, 15.0]
                rolls = [0.0, 10.0, -10.0]
                max_step_deg = 26.0
                max_arm_step_deg = 26.0
                min_step_deg = 0.0
            w_calib, w_prog, w_move = 0.08, 2.4, 0.065
            min_dir_sep_deg = 6.0
        elif mode == "mid_confirm":
            # 中等误差档位：仅补 1 步小角度正交确认，严格停留在黄金无反光带（d>=300mm, β>=32°）
            if self.real_anti_glare_band:
                dists = [0.36, 0.33, 0.30]
                betas = [32.0, 38.0, 44.0]
                thetas = [-22.0, -12.0, 0.0, 12.0, 22.0]
                rolls = [-18.0, -10.0, 0.0, 10.0, 18.0]
                max_step_deg = 34.0
                max_arm_step_deg = 24.0
                min_step_deg = 10.0
            else:
                dists = [max(0.20, min(0.26, cur_dist - 0.05)), 0.22, 0.26]
                betas = [14.0, 20.0, 26.0]
                thetas = [-20.0, 20.0, -10.0, 10.0]
                rolls = [14.0, -14.0, 0.0]
                max_step_deg = 26.0
                max_arm_step_deg = 26.0
                min_step_deg = 8.0
            w_calib, w_prog, w_move = 0.95, 1.6, 0.040
            min_dir_sep_deg = 4.0
        elif mode == "linear_ablation":
            # 纯直线靠近（消融对照）：固定同一方位与零滚转，仅沿近乎直线逼近，暴露平移退化
            d_next = max(0.17, cur_dist - 0.065)
            dists = [d_next, max(0.16, d_next - 0.02)]
            betas = [20.0, 24.0]
            thetas = [0.0]
            rolls = [0.0]
            max_step_deg = 30.0
            max_arm_step_deg = 30.0
            min_step_deg = 0.0
            w_calib, w_prog, w_move = 0.0, 2.5, 0.03
            min_dir_sep_deg = 0.0
        else:
            # Active Self-Calib：外参不准时自动扩容角度与正交滚转，真机严格避开 <32° 顶光反光区
            if self.real_anti_glare_band:
                dists = [0.36, 0.33, 0.30]
                betas = [32.0, 38.0, 44.0]
                thetas = [-30.0, -18.0, 0.0, 18.0, 30.0]
                rolls = [-28.0, -18.0, 0.0, 18.0, 28.0]
                max_step_deg = 48.0
                max_arm_step_deg = 30.0
                min_step_deg = 12.0
            else:
                d_mid = max(0.19, min(0.28, cur_dist - 0.045 * max(step_idx - 1, 0)))
                dists = [d_mid, max(0.18, d_mid - 0.04)]
                betas = [6.0, 18.0, 30.0]
                thetas = [-36.0, -18.0, 0.0, 18.0, 36.0]
                rolls = [0.0, 24.0, -24.0, 38.0, -38.0]
                max_step_deg = 42.0
                max_arm_step_deg = 42.0
                min_step_deg = 0.0
            w_calib, w_prog, w_move = 2.6, 1.0, 0.015
            min_dir_sep_deg = 5.0

        R_c2f = calibrator.R_cur
        t_c2f = calibrator.t_cur

        best: ApproachViewCandidate | None = None
        for dist_m in dists:
            for beta_deg in betas:
                th_list = [0.0] if beta_deg <= 2.0 else thetas
                b_rad = math.radians(beta_deg)
                for theta_deg in th_list:
                    th_rad = math.radians(theta_deg)
                    horiz = -math.cos(th_rad) * rad_xy + math.sin(th_rad) * tan_xy
                    cam_offset = dist_m * (
                        math.cos(b_rad) * np.array([0.0, 0.0, 1.0]) + math.sin(b_rad) * horiz
                    )
                    cam_pos = target + cam_offset
                    cam_dir = (cam_pos - target) / max(dist_m, 1e-6)

                    if min_dir_sep_deg > 0.0 and visited_cam_dirs:
                        min_ang = min(
                            math.degrees(math.acos(float(np.clip(np.dot(cam_dir, d_old), -1.0, 1.0))))
                            for d_old in visited_cam_dirs
                        )
                        if min_ang < min_dir_sep_deg:
                            continue

                    for roll_deg in rolls:
                        R_c2b = build_camera_R_cv(cam_pos, target, roll_deg=roll_deg)
                        R_flange = R_c2b @ R_c2f.T
                        t_flange = cam_pos - R_flange @ t_c2f
                        q_cand = backend.reachable_q(t_flange, R_flange, q_seed=q_now, j5_cap=67.0)
                        if q_cand is None:
                            continue
                        dq = q_cand - q_now
                        dq_max = float(np.max(np.abs(dq)))
                        dq_arm_max = float(np.max(np.abs(dq[:3])))
                        if dq_max > max_step_deg or dq_arm_max > max_arm_step_deg or dq_max < min_step_deg:
                            continue
                        tip = fk_tip(q_cand)
                        if tip[2] < backend.table_z_m + self.min_tip_clearance_m:
                            continue
                        if not backend.path_safe(q_now, q_cand, allow_target=False):
                            continue

                        T_f_cand = _backend_flange_T(backend, q_cand)
                        Rf_c = T_f_cand[:3, :3]
                        T_cam_cand = calibrator.fk_camera_est(T_f_cand)
                        if not self._target_in_safe_fov(T_cam_cand, K, target):
                            continue

                        calib_ig = (
                            calibrator.expected_calib_info_gain(
                                T_f_cand, K, target, include_depth=include_depth_in_ig
                            )
                            if w_calib > 0.0
                            else 0.0
                        )
                        # 靠近进度：距离越接近抓前悬停区（~0.19m），正向奖励越高
                        approach_prog = float(np.clip((cur_dist - dist_m) / 0.12, -0.5, 1.2))
                        move_norm = float(np.linalg.norm(dq))

                        # 在 self_calib 模式下额外鼓励旋转变化（防纯平移退化），fast_track/mid_confirm 下鼓励低拧腕
                        rot_bonus = 0.0
                        if mode == "self_calib":
                            d_rot_f = so3_log_angle_deg(R_f_now, Rf_c)
                            rot_bonus = 0.04 * min(d_rot_f, 35.0)
                        elif mode == "mid_confirm":
                            d_rot_f = so3_log_angle_deg(R_f_now, Rf_c)
                            rot_bonus = 0.015 * min(d_rot_f, 18.0)
                            move_norm += 0.20 * (abs(float(dq[3])) + abs(float(dq[5])))
                        elif mode == "fast_track":
                            move_norm += 0.35 * (abs(float(dq[3])) + abs(float(dq[5])))

                        # 反遮挡射线避让与遮挡反侧偏好（融入 V1 NBV 遮挡感知能力）
                        occ_term = 0.0
                        if occluder_pts_base is not None and len(occluder_pts_base) > 0:
                            seg = target - cam_pos
                            seg_len2 = float(np.dot(seg, seg))
                            if seg_len2 > 1e-6:
                                diff_o = occluder_pts_base - cam_pos[None, :]
                                t_proj = np.clip((diff_o @ seg) / seg_len2, 0.05, 0.92)
                                closest = cam_pos[None, :] + t_proj[:, None] * seg[None, :]
                                min_ray_dist = float(np.min(np.linalg.norm(occluder_pts_base - closest, axis=1)))
                                if min_ray_dist < 0.036:
                                    occ_term -= 3.5 * (1.0 - min_ray_dist / 0.036)
                        if occluder_dir_base is not None:
                            # 鼓励相机位于遮挡物反侧（cam_dir 与目标->遮挡物方向夹角越大越好）
                            cam_xy = cam_pos[:2] - target[:2]
                            cn = float(np.linalg.norm(cam_xy))
                            if cn > 1e-5:
                                dot_occ = float(np.dot(cam_xy / cn, occluder_dir_base[:2]))
                                occ_term -= 0.9 * dot_occ

                        score = w_calib * calib_ig + w_prog * approach_prog + rot_bonus + occ_term - w_move * move_norm
                        if best is None or score > best.score:
                            best = ApproachViewCandidate(
                                q_deg=q_cand,
                                cam_pos=cam_pos,
                                dist_m=float(dist_m),
                                beta_deg=float(beta_deg),
                                theta_deg=float(theta_deg),
                                roll_deg=float(roll_deg),
                                score=float(score),
                                calib_ig=float(calib_ig),
                                approach_progress=approach_prog,
                                move_norm_deg=move_norm,
                            )

        # 关节空间正交微旋补充候选（在真机黄金无反光带内直接参与择优，避免 6-DoF 腕部 IK 奇异与顶光反光）
        if (best is None or self.real_anti_glare_band) and mode in ("mid_confirm", "self_calib"):
            if mode == "mid_confirm":
                j_offsets = [
                    (0.0, -4.0, 4.0, 14.0, -6.0, -18.0),
                    (0.0, -4.0, 4.0, -14.0, -6.0, 18.0),
                    (10.0, -3.0, 3.0, 10.0, -5.0, -12.0),
                    (-10.0, -3.0, 3.0, -10.0, -5.0, 12.0),
                    (0.0, 0.0, 0.0, 16.0, -8.0, -16.0),
                    (0.0, 0.0, 0.0, -16.0, -8.0, 16.0),
                    (8.0, -5.0, 6.0, 0.0, -6.0, 15.0),
                    (-8.0, -5.0, 6.0, 0.0, -6.0, -15.0),
                ]
            else:
                j_offsets = [
                    # 含俯仰(j2/j3/j5) + 滚转(j4/j6) + 方位(j1) 双正交旋转轴激励，锁定 6-DoF R 与 t
                    (12.0, -8.0, 12.0, 20.0, -14.0, -24.0),
                    (-12.0, -8.0, 12.0, -20.0, -14.0, 24.0),
                    (16.0, 6.0, -8.0, -18.0, 10.0, 24.0),
                    (-16.0, 6.0, -8.0, 18.0, 10.0, -24.0),
                    (0.0, -8.0, 12.0, 22.0, -14.0, -26.0),
                    (0.0, -8.0, 12.0, -22.0, -14.0, 26.0),
                    (14.0, 4.0, -6.0, 20.0, 8.0, -22.0),
                    (-14.0, 4.0, -6.0, -20.0, 8.0, 22.0),
                    (8.0, -6.0, 8.0, 16.0, -10.0, -20.0),
                    (-8.0, -6.0, 8.0, -16.0, -10.0, 20.0),
                ]
            for off in j_offsets:
                q_cand = np.asarray(q_now, dtype=np.float64) + np.asarray(off, dtype=np.float64)
                if q_cand[4] > 67.0 or q_cand[4] < -65.0:
                    continue
                if abs(q_cand[0]) > 140.0 or abs(q_cand[3]) > 95.0 or abs(q_cand[5]) > 110.0:
                    continue
                tip = fk_tip(q_cand)
                if tip[2] < backend.table_z_m + self.min_tip_clearance_m:
                    continue
                if not backend.path_safe(q_now, q_cand, allow_target=False):
                    continue
                T_f_cand = _backend_flange_T(backend, q_cand)
                Rf_c = T_f_cand[:3, :3]
                T_cam_cand = calibrator.fk_camera_est(T_f_cand)
                if not self._target_in_safe_fov(T_cam_cand, K, target):
                    continue
                cam_pos = T_cam_cand[:3, 3]
                dist_m = float(np.linalg.norm(cam_pos - target))
                beta_val = float(
                    math.degrees(math.acos(float(np.clip((cam_pos[2] - target[2]) / max(dist_m, 1e-6), -1.0, 1.0))))
                )
                if self.real_anti_glare_band and (dist_m < 0.29 or beta_val < 30.0):
                    continue
                calib_ig = calibrator.expected_calib_info_gain(
                    T_f_cand, K, target, include_depth=include_depth_in_ig
                )
                d_rot_f = so3_log_angle_deg(R_f_now, Rf_c)
                dq = q_cand - q_now
                move_norm = float(np.linalg.norm(dq))
                score = w_calib * calib_ig + 0.05 * min(d_rot_f, 35.0) - w_move * move_norm
                if best is None or score > best.score:
                    best = ApproachViewCandidate(
                        q_deg=q_cand,
                        cam_pos=cam_pos,
                        dist_m=dist_m,
                        beta_deg=beta_val,
                        theta_deg=float(off[0]),
                        roll_deg=float(off[5]),
                        score=float(score),
                        calib_ig=float(calib_ig),
                        approach_progress=0.0,
                        move_norm_deg=move_norm,
                    )
        return best


def run_approach_calib_policy(
    method: str,
    scenario: str,
    seed: int,
    backend: RobotBackend,
    sensor: RGBDSensor,
    calibrator: OnlineHandEyeCalibrator,
    gt_pos: np.ndarray | None = None,
    gt_yaw_deg: float | None = None,
    gt_R_c2f: np.ndarray | None = None,
    gt_t_c2f: np.ndarray | None = None,
    force_rgb_only: bool = False,
    cons_px_thresh: float = 4.5,
    cons_mm_thresh: float = 10.0,
    large_px_thresh: float = 10.0,
    large_mm_thresh: float = 18.0,
    max_calib_views: int = 4,
    rse_calib: HoverRSECalibration | None = None,
    frame_hook: Callable[[str, RGBDFrame], None] | None = None,
    segmenter: object | None = None,
    target_prompt: str = "",
) -> GraspResult:
    """运行 V2 边靠近边在线自标定策略。

    支持 method:
      - 'V2_ApproachCalib'   : 未知误差三档盲判自适应（极小误差 2 步快抓 / 中等误差 1 步小角确认 / 大误差 3~4 步正交微旋自标定）
      - 'V2_LinearNoExcite'  : 消融对照（纯直线靠近不加微旋激励，用于对比退化效应）
    """
    t0 = time.perf_counter()
    perception = ObsQualityEstimator(
        table_z_m=backend.table_z_m,
        segmenter=segmenter,
        target_prompt=target_prompt,
    )
    estimator = BaseFrameFusionEstimator(table_z_m=backend.table_z_m)
    planner = ApproachCalibPlanner()

    calib_rot_before = so3_log_angle_deg(calibrator.R_cur, gt_R_c2f) if gt_R_c2f is not None else -1.0
    calib_tr_before = (
        float(np.linalg.norm(calibrator.t_cur - gt_t_c2f) * 1000.0) if gt_t_c2f is not None else -1.0
    )

    n_views = 0
    n_recoveries = 0
    total_joint_l1_deg = 0.0
    max_step_deg = 0.0
    visited_dirs: list[np.ndarray] = []
    mode_used = "fast_track"
    e_cons_px = 0.0
    e_cons_mm = -1.0

    def tracked_movej(q_target: np.ndarray, T: float = 0.70) -> None:
        nonlocal total_joint_l1_deg, max_step_deg
        q_prev = backend.joints_deg()
        dq = np.abs(np.asarray(q_target, dtype=float) - q_prev)
        total_joint_l1_deg += float(np.sum(dq))
        max_step_deg = max(max_step_deg, float(np.max(dq)))
        backend.movej(q_target, T=T, grip_mm=70.0)

    try:
        backend.grip_open(70.0)

        # -------------------- Step 1：起始高位观测 --------------------
        tracked_movej(DEFAULT_SCAN_Q_DEG, T=0.75)
        meas0, obs0, f0 = _capture_view_measurement(
            backend, sensor, perception, calibrator, n_frames=3,
            force_rgb_only=force_rgb_only, frame_hook=frame_hook, tag="01_scan",
        )
        n_views += 1

        if meas0 is None:
            for idx, q_bk in enumerate(BACKUP_SCAN_QS_DEG, 1):
                if backend.path_safe(backend.joints_deg(), q_bk, allow_target=False):
                    tracked_movej(q_bk, T=0.75)
                    n_recoveries += 1
                    meas0, obs0, f0 = _capture_view_measurement(
                        backend, sensor, perception, calibrator, n_frames=3,
                        force_rgb_only=force_rgb_only, frame_hook=frame_hook, tag=f"01_scan_rec{idx}",
                    )
                    n_views += 1
                    if meas0 is not None:
                        break
            if meas0 is None:
                backend.go_zero()
                return GraspResult(
                    success=False, failure_mode="detect_fail",
                    method=method, scenario=scenario, seed=seed,
                    n_views=n_views, n_recoveries=n_recoveries,
                    cycle_time_s=round(time.perf_counter() - t0, 2),
                )

        calibrator.add_measurement(meas0)
        p_init, _ = calibrator.estimate_target_with_current_extrinsics()
        T_cam0 = calibrator.fk_camera_est(meas0.T_flange2base)
        d0 = T_cam0[:3, 3] - p_init
        if np.linalg.norm(d0) > 1e-6:
            visited_dirs.append(d0 / np.linalg.norm(d0))

        # 维护一份 belief 供偏航角与执行器使用
        belief = TargetBelief(
            mean_xyz=p_init.copy(),
            cov_xyz=np.diag([0.015**2, 0.015**2, 0.015**2]),
            n_views=1,
        )
        if obs0.valid:
            belief = estimator.update(obs0, f0)

        # -------------------- Step 2：边靠近第 1 个小步（顺路测试外参一致性） --------------------
        skip_multi_view = (method == "V2_AlwaysRSE")
        n_static_inliers = 0
        if not skip_multi_view:
            step2_mode = "linear_ablation" if method == "V2_LinearNoExcite" else "fast_track"
            cand2 = planner.select_next_approach_view(
                mode=step2_mode,
                step_idx=2,
                p_obj_est=p_init,
                calibrator=calibrator,
                backend=backend,
                K=f0.K,
                q_now=backend.joints_deg(),
                visited_cam_dirs=visited_dirs,
                include_depth_in_ig=not force_rgb_only,
                occluder_pts_base=belief.occluder_points,
                occluder_dir_base=belief.last_occluder_dir,
            )
            if cand2 is not None:
                tracked_movej(cand2.q_deg, T=0.65)
                meas2, obs2, f2 = _capture_view_measurement(
                    backend, sensor, perception, calibrator, n_frames=3,
                    force_rgb_only=force_rgb_only, frame_hook=frame_hook, tag="02_approach_check",
                )
                n_views += 1
                if meas2 is not None:
                    # 核心在线判别：用旧外参检查静态刚性背景特征的跨视角重投影一致性（零目标视差！）
                    e_cons_px, e_cons_mm, n_static_inliers = calibrator.check_static_consistency(meas0, meas2)
                    calibrator.add_measurement(meas2)
                    T_cam2 = calibrator.fk_camera_est(meas2.T_flange2base)
                    d2 = T_cam2[:3, 3] - p_init
                    if np.linalg.norm(d2) > 1e-6:
                        visited_dirs.append(d2 / np.linalg.norm(d2))
                    if obs2.valid:
                        belief = estimator.update(obs2, f2)

        # -------------------- Step 3：三档盲判自适应（Fast-Track / Mid-Confirm / Active Self-Calib / 全深度失效直通 RSE） --------------------
        all_depth_invalid = all(not m.depth_valid for m in calibrator.measurements)
        is_fast_ok = (
            calibrator.enable_gates
            and (not all_depth_invalid)
            and (len(calibrator.measurements) >= 2)
            and (e_cons_px >= 0.0)
            and (e_cons_px < cons_px_thresh)
            and (e_cons_mm < 0.0 or e_cons_mm < cons_mm_thresh)
        )
        is_mid_tier = (
            (not all_depth_invalid)
            and (not is_fast_ok)
            and (len(calibrator.measurements) >= 2)
            and (e_cons_px >= 0.0)
            and (e_cons_px < large_px_thresh)
            and (e_cons_mm < 0.0 or e_cons_mm < large_mm_thresh)
        )

        if skip_multi_view:
            # 消融对照：跳过多视角靠近与在线 BA，直接用高位初始粗估奔向悬停纯 RGB RSE
            mode_used = "always_rse"
            solve_res = calibrator.solve(optimize_extrinsics=False)
            p_final = p_init.copy()
        elif all_depth_invalid:
            # 强光/反光导致深度全失效：跳过易产生尺度漂移的无深度 3D 外参优化，直接由悬停纯 RGB RSE 闭环接管
            mode_used = "rgb_rse_fallback"
            solve_res = calibrator.solve(optimize_extrinsics=False)
            p_final = solve_res.p_obj_base
        elif is_fast_ok:
            # 档位 1 Fast-Track：外参已确认极准！冻结外参直接融合目标并下落抓取，零冗余动作
            mode_used = "fast_track"
            solve_res = calibrator.solve(optimize_extrinsics=False)
            p_final = solve_res.p_obj_base
        else:
            # 档位 2（中等误差先补 1 步小角确认）或 档位 3（大误差直接正交微旋自标定）
            solve_res = calibrator.solve(optimize_extrinsics=True)
            p_est = solve_res.p_obj_base
            escalated = False

            if is_mid_tier and method != "V2_LinearNoExcite":
                mode_used = "mid_confirm"
                cand_mid = planner.select_next_approach_view(
                    mode="mid_confirm",
                    step_idx=3,
                    p_obj_est=p_est,
                    calibrator=calibrator,
                    backend=backend,
                    K=f0.K,
                    q_now=backend.joints_deg(),
                    visited_cam_dirs=visited_dirs,
                    include_depth_in_ig=not force_rgb_only,
                    occluder_pts_base=belief.occluder_points,
                    occluder_dir_base=belief.last_occluder_dir,
                )
                if cand_mid is not None:
                    tracked_movej(cand_mid.q_deg, T=0.68)
                    meas_m, obs_m, fm = _capture_view_measurement(
                        backend, sensor, perception, calibrator, n_frames=3,
                        force_rgb_only=force_rgb_only, frame_hook=frame_hook, tag="03_mid_confirm",
                    )
                    n_views += 1
                    if meas_m is not None:
                        calibrator.add_measurement(meas_m)
                        solve_res = calibrator.solve(optimize_extrinsics=True)
                        p_est = solve_res.p_obj_base
                        T_cam_m = calibrator.fk_camera_est(meas_m.T_flange2base)
                        dm = T_cam_m[:3, 3] - p_est
                        if np.linalg.norm(dm) > 1e-6:
                            visited_dirs.append(dm / np.linalg.norm(dm))
                        if obs_m.valid:
                            fm.T_cam2base = T_cam_m.copy()
                            obs_ref = perception.assess_single(fm)
                            if obs_ref.valid:
                                belief = estimator.update(obs_ref, fm)
                # 若小角度确认后残差仍显著偏大且未收敛，则自动升级至档位 3 补 1 步大角度正交微旋
                if (not solve_res.accepted_update) and solve_res.reproj_rms_px >= 6.0:
                    escalated = True
                    mode_used = "self_calib"
                    start_step_k = 4
                else:
                    start_step_k = max_calib_views + 1
            else:
                mode_used = "linear_calib" if method == "V2_LinearNoExcite" else "self_calib"
                start_step_k = 3

            extra_mode = "linear_ablation" if method == "V2_LinearNoExcite" else "self_calib"
            for step_k in range(start_step_k, max_calib_views + 1):
                cand_k = planner.select_next_approach_view(
                    mode=extra_mode,
                    step_idx=step_k,
                    p_obj_est=p_est,
                    calibrator=calibrator,
                    backend=backend,
                    K=f0.K,
                    q_now=backend.joints_deg(),
                    visited_cam_dirs=visited_dirs,
                    include_depth_in_ig=not force_rgb_only,
                    occluder_pts_base=belief.occluder_points,
                    occluder_dir_base=belief.last_occluder_dir,
                )
                if cand_k is None:
                    break
                tracked_movej(cand_k.q_deg, T=0.70)
                meas_k, obs_k, fk = _capture_view_measurement(
                    backend, sensor, perception, calibrator, n_frames=3,
                    force_rgb_only=force_rgb_only, frame_hook=frame_hook, tag=f"0{step_k}_calib_excite",
                )
                n_views += 1
                if meas_k is None:
                    continue
                calibrator.add_measurement(meas_k)
                solve_res = calibrator.solve(optimize_extrinsics=True)
                p_est = solve_res.p_obj_base
                T_cam_k = calibrator.fk_camera_est(meas_k.T_flange2base)
                dk = T_cam_k[:3, 3] - p_est
                if np.linalg.norm(dk) > 1e-6:
                    visited_dirs.append(dk / np.linalg.norm(dk))
                if obs_k.valid:
                    fk.T_cam2base = T_cam_k.copy()
                    obs_ref = perception.assess_single(fk)
                    if obs_ref.valid:
                        belief = estimator.update(obs_ref, fk)

                # 若已达到 3 步以上且静态特征重投影残差与 3D 残差均已收敛，提前早停
                if step_k >= 3 and solve_res.reproj_rms_px < 1.8 and (solve_res.pos3d_rms_mm < 0 or solve_res.pos3d_rms_mm < 3.5):
                    break

            p_final = solve_res.p_obj_base

        # -------------------- Step 3.5 (Level 3): 强光/深度失效或大外参未收敛时的悬停纯 RGB RSE 兜底 --------------------
        rse_triggered = False
        rse_final_err_mm = -1.0
        rse_steps_done = 0
        need_rse_fallback = (
            (rse_calib is not None)
            and (
                (method == "V2_AlwaysRSE")
                or (
                    (method == "V2_ApproachCalib")
                    and (
                        all_depth_invalid
                        or (not belief.yaw_valid)
                        or (
                            mode_used in ("self_calib", "mid_confirm")
                            and (not solve_res.accepted_update)
                            and (e_cons_px < 0.0 or e_cons_px >= 4.5)
                        )
                    )
                )
            )
        )
        if need_rse_fallback and rse_calib is not None:
            rse_triggered = True
            if not all_depth_invalid:
                mode_used = f"{mode_used}+rse"
            rse = SelfRefRSEEstimator(
                rse_calib=rse_calib,
                pos_tol_mm=1.8,
                px_tol=5.0,
                gain=0.88,
                max_step_m=0.035,
                max_search_radius_px=300.0,
                segmenter=perception.segmenter,
                target_prompt=target_prompt,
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
                if q_hov is None:
                    break
                q_cur_rse = backend.joints_deg()
                if not backend.path_safe(q_cur_rse, q_hov, allow_target=False):
                    # 近场存在遮挡障碍物时，自动经高空安全中转位（+65mm 或高位扫描位）过障再落至悬停位
                    flange_hi = np.array([hover_xy[0], hover_xy[1], hover_z_grip + 0.065 + TOOL_GRIP_M], dtype=np.float64)
                    q_hi = backend.reachable_q(flange_hi, R_vert, q_seed=q_cur_rse, j5_cap=67.0)
                    if (
                        q_hi is not None
                        and backend.path_safe(q_cur_rse, q_hi, allow_target=False)
                        and backend.path_safe(q_hi, q_hov, allow_target=False)
                    ):
                        tracked_movej(q_hi, T=0.55)
                    elif (
                        backend.path_safe(q_cur_rse, DEFAULT_SCAN_Q_DEG, allow_target=False)
                        and backend.path_safe(DEFAULT_SCAN_Q_DEG, q_hov, allow_target=False)
                    ):
                        tracked_movej(DEFAULT_SCAN_Q_DEG, T=0.60)
                    else:
                        break
                tracked_movej(q_hov, T=0.55)
                q_now_rse = backend.joints_deg()
                T_f_now = _backend_flange_T(backend, q_now_rse)
                fr_rse = sensor.capture(q_now_rse, calibrator.fk_camera_est(T_f_now))
                n_views += 1
                rse_steps_done += 1
                if frame_hook is not None:
                    frame_hook(f"05_rse_s{rse_i}", fr_rse)

                step_res = rse.compute_step(fr_rse.bgr, T_f_now[:3, :3])
                if not step_res.valid:
                    # 若因大初偏贴边，仍按检测到的质心方向温和拉回半步（让目标完全进入视野中心）
                    if step_res.uv_det is not None:
                        duv_fb = step_res.uv_det - rse_calib.uv_ref
                        df_fb = rse_calib.J_inv_m_per_px @ duv_fb
                        sn = float(np.linalg.norm(df_fb))
                        if sn > 1e-4:
                            df_fb = df_fb * (min(0.028, 0.7 * sn) / sn)
                            step_b = T_f_now[:3, :3] @ np.array([df_fb[0], df_fb[1], 0.0])
                            hover_xy = hover_xy + step_b[:2]
                            continue
                    break
                rse_final_err_mm = float(step_res.err_mm)
                rgb_yaw, _ = rse.estimate_open_yaw_from_rgb(fr_rse.bgr, T_f_now[:3, :3], uv_prior=step_res.uv_det)
                if rgb_yaw is not None:
                    belief.yaw_cos2 = math.cos(2.0 * rgb_yaw)
                    belief.yaw_sin2 = math.sin(2.0 * rgb_yaw)
                    belief.yaw_valid = True
                if step_res.converged:
                    break
                hover_xy = hover_xy + step_res.delta_base_xy_m

            p_final = np.array([hover_xy[0], hover_xy[1], backend.table_z_m + 0.030], dtype=np.float64)

        # -------------------- Step 4：用收敛后的外参与目标位置执行精准抓取 --------------------
        # 同步更新 backend 的估计外参（使后续可能调用的 fk_camera 保持一致）
        backend.R_cam2flange = calibrator.R_cur.copy()
        backend.t_cam2flange = calibrator.t_cur.copy()

        belief.mean_xyz = p_final.copy()
        belief.cov_xyz = np.diag([
            max(solve_res.obj_xy_std_m, 0.002) ** 2,
            max(solve_res.obj_xy_std_m, 0.002) ** 2,
            0.005 ** 2,
        ])
        belief.n_views = n_views
        belief.last_quality = 0.90
        belief.last_occlusion = 0.0

        # 直接基于收敛结果落抓（不依赖额外悬停停顿，纯粹检验边靠近自标定精度）
        executor = DiscreteGatedExecutor(
            backend, perception, enable_gate_check=False, enable_yaw_align=True
        )
        ok, raw_mode, diag = executor.execute_grasp(belief, estimator, sensor)
        fmode, pos_err_mm, yaw_err_deg = _finalize_failure_mode(ok, raw_mode, diag, gt_pos, gt_yaw_deg)

        calib_rot_after = so3_log_angle_deg(calibrator.R_cur, gt_R_c2f) if gt_R_c2f is not None else -1.0
        calib_tr_after = (
            float(np.linalg.norm(calibrator.t_cur - gt_t_c2f) * 1000.0) if gt_t_c2f is not None else -1.0
        )
        H_xi = solve_res.info_H_xi
        eig_rot = np.linalg.eigvalsh(0.5 * (H_xi[:3, :3] + H_xi[:3, :3].T))
        eig_tr = np.linalg.eigvalsh(0.5 * (H_xi[3:6, 3:6] + H_xi[3:6, 3:6].T))
        sigma_min_rot = float(math.sqrt(max(float(eig_rot[0]), 0.0)))
        sigma_min_tr = float(math.sqrt(max(float(eig_tr[0]), 0.0)))
        cond_rot = float(math.sqrt(max(float(eig_rot[-1]), 1e-12) / max(float(eig_rot[0]), 1e-12)))
        cond_tr = float(math.sqrt(max(float(eig_tr[-1]), 1e-12) / max(float(eig_tr[0]), 1e-12)))

        backend.go_zero()
        return GraspResult(
            success=bool(ok),
            failure_mode=fmode,
            method=method,
            scenario=scenario,
            seed=seed,
            n_views=n_views,
            n_recoveries=n_recoveries,
            pos_err_mm=round(pos_err_mm, 2),
            yaw_err_deg=round(yaw_err_deg, 2),
            final_xy_std_mm=round(belief.xy_std_max_m * 1000.0, 2),
            cycle_time_s=round(time.perf_counter() - t0, 2),
            extra={
                "mode_used": mode_used,
                "e_cons_px": round(e_cons_px, 2),
                "e_cons_mm": round(e_cons_mm, 2),
                "reproj_rms_px": round(solve_res.reproj_rms_px, 2),
                "total_joint_l1_deg": round(total_joint_l1_deg, 1),
                "max_step_deg": round(max_step_deg, 1),
                "calib_rot_before_deg": round(calib_rot_before, 2),
                "calib_rot_after_deg": round(calib_rot_after, 2),
                "calib_tr_before_mm": round(calib_tr_before, 2),
                "calib_tr_after_mm": round(calib_tr_after, 2),
                "delta_rot_deg": round(solve_res.delta_rot_deg, 2),
                "delta_trans_mm": round(solve_res.delta_trans_mm, 2),
                "accepted_update": bool(solve_res.accepted_update),
                "reject_reason": solve_res.reject_reason,
                "rse_triggered": bool(rse_triggered),
                "rse_steps": int(rse_steps_done),
                "rse_final_err_mm": round(rse_final_err_mm, 2),
                "sigma_min_rot": round(sigma_min_rot, 2),
                "sigma_min_tr": round(sigma_min_tr, 2),
                "cond_rot": round(cond_rot, 2),
                "cond_tr": round(cond_tr, 2),
            },
        )
    except Exception as exc:
        try:
            backend.go_zero()
        except Exception:
            pass
        return GraspResult(
            success=False,
            failure_mode="exception",
            method=method,
            scenario=scenario,
            seed=seed,
            n_views=n_views,
            n_recoveries=n_recoveries,
            cycle_time_s=round(time.perf_counter() - t0, 2),
            extra={
                "error": str(exc),
                "mode_used": "exception",
                "calib_rot_before_deg": round(calib_rot_before, 2),
                "calib_rot_after_deg": round(calib_rot_before, 2),
                "calib_tr_before_mm": round(calib_tr_before, 2),
                "calib_tr_after_mm": round(calib_tr_before, 2),
            },
        )

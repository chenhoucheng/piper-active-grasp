#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模块 2：受 Piper j5 ±67° 限位约束的主动视角选择器（Constrained NBV）。"""
from __future__ import annotations

import math
import numpy as np

from .kinematics import STRICT_LIMITS_DEG, build_camera_R_cv, fk_tip
from .types import CandidateView, RobotBackend, TargetBelief


class ConstrainedNBVPlanner:
    """基于 Step 1 实测黄金采样带，按 D-最优信息增益 + 反遮挡可见性 + 运动代价选择下一最佳视角。"""

    def __init__(
        self,
        w_info: float = 1.0,
        w_vis: float = 2.4,
        w_move: float = 0.25,
        alpha_lat: float = 0.004,
        beta_lat: float = 0.0015,
        alpha_dep: float = 0.12,
        beta_dep: float = 0.006,
        min_ray_sep_deg: float = 12.0,
        min_tip_clearance_m: float = 0.015,
        layer_specs: list[tuple[float, list[float]]] | None = None,
        recovery_specs: list[tuple[float, list[float]]] | None = None,
        thetas_deg: list[float] | None = None,
        max_joint_step_deg: float | None = None,
        prefer_low_wrist_twist: bool = False,
        camera_K: np.ndarray | None = None,
        image_wh: tuple[int, int] = (640, 480),
        enforce_fov_guard: bool = False,
    ) -> None:
        self.w_info = float(w_info)
        self.w_vis = float(w_vis)
        self.w_move = float(w_move)
        self.alpha_lat = float(alpha_lat)
        self.beta_lat = float(beta_lat)
        self.alpha_dep = float(alpha_dep)
        self.beta_dep = float(beta_dep)
        self.min_ray_sep_deg = float(min_ray_sep_deg)
        self.min_tip_clearance_m = float(min_tip_clearance_m)
        self.layer_specs = layer_specs or [
            (0.18, [0.0, 18.0, 30.0]),
            (0.22, [0.0, 15.0, 24.0]),
        ]
        self.recovery_specs = recovery_specs or [
            (0.22, [0.0, 18.0, 28.0]),
            (0.26, [0.0, 15.0, 25.0]),
        ]
        self.thetas_deg = thetas_deg or [-50.0, -25.0, 0.0, 25.0, 50.0]
        self.max_joint_step_deg = max_joint_step_deg
        self.prefer_low_wrist_twist = bool(prefer_low_wrist_twist)
        self.camera_K = None if camera_K is None else np.asarray(camera_K, dtype=np.float64).reshape(3, 3)
        self.image_wh = (int(image_wh[0]), int(image_wh[1]))
        self.enforce_fov_guard = bool(enforce_fov_guard)

    def _target_clearly_visible(self, T_cam2base: np.ndarray, target_xyz: np.ndarray) -> bool:
        """硬校验：保证候选观察位中，目标及其 ±25mm 包围盒完整落入安全视野且远离底部黑色夹爪手指区。"""
        if not self.enforce_fov_guard or self.camera_K is None:
            return True
        W, H = self.image_wh
        R = T_cam2base[:3, :3]
        t = T_cam2base[:3, 3]
        # 1) 目标中心投影必须落在安全内框内（避开四边裁切与底部 v > 330 的夹爪手指遮挡区）
        p_c = R.T @ (target_xyz - t)
        if p_c[2] < 0.22 or p_c[2] > 0.55:
            return False
        uv0 = self.camera_K @ (p_c / p_c[2])
        u0, v0 = float(uv0[0]), float(uv0[1])
        if not (90.0 <= u0 <= W - 90.0 and 65.0 <= v0 <= min(325.0, H - 140.0)):
            return False
        # 2) 目标周围 ±25mm 水平安全包络全部完整入画且不落入底部指尖区
        offsets = (
            np.array([0.025, 0.0, 0.0]),
            np.array([-0.025, 0.0, 0.0]),
            np.array([0.0, 0.025, 0.0]),
            np.array([0.0, -0.025, 0.0]),
        )
        for off in offsets:
            pc_i = R.T @ ((target_xyz + off) - t)
            if pc_i[2] <= 0.12:
                return False
            uvi = self.camera_K @ (pc_i / pc_i[2])
            ui, vi = float(uvi[0]), float(uvi[1])
            if not (25.0 <= ui <= W - 25.0 and 20.0 <= vi <= min(355.0, H - 110.0)):
                return False
        return True

    def _prior_cov_base(self, R_cam2base: np.ndarray, dist_m: float) -> np.ndarray:
        sl = self.alpha_lat * dist_m + self.beta_lat
        sd = self.alpha_dep * (dist_m ** 2) + self.beta_dep
        cov_c = np.diag([sl * sl, sl * sl, sd * sd])
        return R_cam2base @ cov_c @ R_cam2base.T

    @staticmethod
    def _ray_clearance_score(
        cam_pos: np.ndarray,
        target_pos: np.ndarray,
        belief: TargetBelief,
    ) -> float:
        """评估候选射线 cam_pos -> target_pos 是否被已知障碍物点云阻挡，以及是否避开上一帧遮挡方向。"""
        score = 1.0
        seg = target_pos - cam_pos
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-6:
            return 0.0
        ray = seg / seg_len

        # 1) 已知障碍物点云射线走廊检查（走廊半径 24mm，在目标前方 20mm 之外阻挡视线即扣分）
        if belief.occluder_points is not None and len(belief.occluder_points) > 0:
            rel = belief.occluder_points - cam_pos
            proj = rel @ ray
            # 只检查在相机与目标之间的遮挡段（留 22mm 目标自身半径余量）
            in_between = (proj > 0.04) & (proj < seg_len - 0.024)
            if np.any(in_between):
                perp = rel[in_between] - np.outer(proj[in_between], ray)
                perp_d = np.linalg.norm(perp, axis=1)
                hits = int(np.count_nonzero(perp_d < 0.026))
                if hits > 0:
                    # 射线走廊命中障碍点越多，扣分越狠
                    score -= min(1.2, 0.25 + 0.03 * hits)

        # 2) 反遮挡方向先验：上一帧发现遮挡物在 target -> occluder 方向，则相机应尽量远离该方向
        if belief.last_occluder_dir is not None and belief.last_occlusion > 0.12:
            cam_dir_xy = cam_pos[:2] - target_pos[:2]
            cn = float(np.linalg.norm(cam_dir_xy))
            if cn > 1e-4:
                cam_dir_xy = cam_dir_xy / cn
                align = float(np.dot(cam_dir_xy, belief.last_occluder_dir[:2]))
                # align > 0 表示相机和遮挡物在同侧（不好）；align < 0 表示绕到了反侧（很好）
                score -= 0.75 * align * min(1.0, belief.last_occlusion * 2.0)

        return float(np.clip(score, -1.0, 1.5))

    def select_next_view(
        self,
        belief: TargetBelief,
        backend: RobotBackend,
        q_now: np.ndarray,
        recovery_mode: bool = False,
    ) -> CandidateView | None:
        """在 Step 1 黄金采样带内枚举候选视角，经 IK + 碰撞硬过滤后按信息增益+反遮挡打分。"""
        target = belief.mean_xyz.copy()
        target[2] = max(target[2], backend.table_z_m + 0.028)

        rad_xy = np.array([target[0], target[1], 0.0])
        rn = float(np.linalg.norm(rad_xy))
        rad_xy = rad_xy / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
        tan_xy = np.array([-rad_xy[1], rad_xy[0], 0.0])

        if recovery_mode:
            layer_specs = self.recovery_specs
            thetas_deg = [-60.0, -35.0, 0.0, 35.0, 60.0]
        else:
            layer_specs = self.layer_specs
            thetas_deg = self.thetas_deg

        roll_trials = (
            (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0)
            if self.prefer_low_wrist_twist
            else (0.0, 15.0, -15.0, 30.0, -30.0)
        )

        inv_cur = np.linalg.inv(belief.cov_xyz + 1e-9 * np.eye(3))
        sign_cur, logdet_cur = np.linalg.slogdet(belief.cov_xyz + 1e-9 * np.eye(3))
        if sign_cur <= 0:
            logdet_cur = 0.0

        best: CandidateView | None = None

        for dist_m, betas in layer_specs:
            for beta_deg in betas:
                th_list = [0.0] if beta_deg == 0.0 else thetas_deg
                b_rad = math.radians(beta_deg)
                for theta_deg in th_list:
                    th_rad = math.radians(theta_deg)
                    horiz_dir = -math.cos(th_rad) * rad_xy + math.sin(th_rad) * tan_xy
                    cam_offset = dist_m * (
                        math.cos(b_rad) * np.array([0.0, 0.0, 1.0])
                        + math.sin(b_rad) * horiz_dir
                    )
                    cam_pos = target + cam_offset
                    ray = (target - cam_pos) / dist_m

                    # 与已访问视角夹角太近（无新视差）则跳过
                    if belief.visited_rays:
                        min_ang = min(
                            math.degrees(math.acos(float(np.clip(np.dot(ray, r_old), -1.0, 1.0))))
                            for r_old in belief.visited_rays
                        )
                        if min_ang < self.min_ray_sep_deg:
                            continue

                    # 尝试合理 roll，经真机同源 IK + 指尖净空 + 路径碰撞硬过滤
                    q_sol = None
                    R_c2b_sol = None
                    best_roll_cost = float("inf")
                    for roll_deg in roll_trials:
                        R_c2b = build_camera_R_cv(cam_pos, target, roll_deg=roll_deg)
                        R_flange = R_c2b @ backend.R_cam2flange.T
                        t_flange = cam_pos - R_flange @ backend.t_cam2flange
                        q_cand = backend.reachable_q(t_flange, R_flange, q_seed=q_now, j5_cap=67.0)
                        if q_cand is None:
                            continue
                        if (not recovery_mode) and (self.max_joint_step_deg is not None):
                            if float(np.max(np.abs(q_cand - q_now))) > self.max_joint_step_deg:
                                continue
                        tip = fk_tip(q_cand)
                        if tip[2] < backend.table_z_m + self.min_tip_clearance_m:
                            continue
                        if not backend.path_safe(q_now, q_cand, allow_target=False):
                            continue
                        if not self._target_clearly_visible(backend.fk_camera(q_cand), target):
                            continue
                        # 优先选关节变动最小（尤其是少拧 j4/j6 手腕）的 roll 解
                        dq = q_cand - q_now
                        rcost = float(np.linalg.norm(dq) + (0.8 * (abs(dq[3]) + abs(dq[5])) if self.prefer_low_wrist_twist else 0.0))
                        if rcost < best_roll_cost:
                            best_roll_cost = rcost
                            q_sol = q_cand
                            R_c2b_sol = R_c2b

                    if q_sol is None or R_c2b_sol is None:
                        continue

                    # 1) D-最优信息增益
                    cov_prior = self._prior_cov_base(R_c2b_sol, dist_m)
                    cov_pred = np.linalg.inv(inv_cur + np.linalg.inv(cov_prior + 1e-9 * np.eye(3)))
                    sign_p, logdet_p = np.linalg.slogdet(cov_pred + 1e-9 * np.eye(3))
                    info_gain = float(logdet_cur - logdet_p) if sign_p > 0 else 0.0

                    # 2) 反遮挡可见性先验 + 水平方位角互补奖励（避免只在同侧点头无法消除单侧可见面偏移）
                    vis_clear = self._ray_clearance_score(cam_pos, target, belief)
                    azim_bonus = 0.0
                    if self.prefer_low_wrist_twist and belief.visited_rays:
                        h_new = ray[:2]
                        hn = float(np.linalg.norm(h_new))
                        if hn > 1e-4:
                            h_new = h_new / hn
                            daz_list = []
                            for r_old in belief.visited_rays:
                                h_old = r_old[:2]
                                ho = float(np.linalg.norm(h_old))
                                if ho > 1e-4:
                                    daz_list.append(
                                        math.degrees(math.acos(float(np.clip(np.dot(h_new, h_old / ho), -1.0, 1.0))))
                                    )
                            if daz_list:
                                azim_bonus = 1.1 * min(1.0, min(daz_list) / 20.0)

                    # 3) 关节运动代价（开启低拧腕模式时额外惩罚 j4/j6 大幅旋转）
                    dq_vec = q_sol - q_now
                    wrist_pen = 0.012 * (abs(dq_vec[3]) + abs(dq_vec[5])) if self.prefer_low_wrist_twist else 0.0
                    move_cost = float(np.linalg.norm(dq_vec) / 60.0 + wrist_pen)

                    total = self.w_info * info_gain + self.w_vis * vis_clear + azim_bonus - self.w_move * move_cost
                    cand = CandidateView(
                        q_deg=q_sol,
                        cam_pos=cam_pos,
                        ray_base=ray,
                        dist_m=dist_m,
                        beta_deg=beta_deg,
                        theta_deg=theta_deg,
                        score=total,
                        info_gain=info_gain,
                        vis_clear=vis_clear,
                        move_cost=move_cost,
                    )
                    if best is None or cand.score > best.score:
                        best = cand

        # 若小步幅侧向球面视角均不可达，再用低拧腕关节微摆候选兜底（确保永不退化回单帧）
        if self.prefer_low_wrist_twist and not recovery_mode and best is None:
            micro_deltas = [
                np.array([+8.0, -14.0, +12.0, -8.0, +5.0, +6.0]),
                np.array([-8.0, -14.0, +12.0, +8.0, +5.0, -6.0]),
                np.array([+12.0, -14.0, +12.0, -12.0, +5.0, +8.0]),
                np.array([-12.0, -14.0, +12.0, +12.0, +5.0, -8.0]),
                np.array([0.0, -16.0, +14.0, 0.0, +6.0, 0.0]),
            ]
            for dq_m in micro_deltas:
                if self.max_joint_step_deg is not None and float(np.max(np.abs(dq_m))) > self.max_joint_step_deg:
                    continue
                q_cand = q_now + dq_m
                if any(
                    q_cand[j] < STRICT_LIMITS_DEG[j][0] or q_cand[j] > STRICT_LIMITS_DEG[j][1]
                    for j in range(6)
                ):
                    continue
                tip = fk_tip(q_cand)
                if tip[2] < backend.table_z_m + self.min_tip_clearance_m:
                    continue
                if not backend.path_safe(q_now, q_cand, allow_target=False):
                    continue
                T_cam = backend.fk_camera(q_cand)
                if not self._target_clearly_visible(T_cam, target):
                    continue
                cam_pos = T_cam[:3, 3]
                R_c2b = T_cam[:3, :3]
                # 确认目标仍在相机前方防红外过曝清晰景深内（>=300mm 避开 240~280mm 白桌红外饱和黑洞），且偏离光轴 <= 15°
                v_cam = R_c2b.T @ (target - cam_pos)
                dist_m = float(np.linalg.norm(v_cam))
                if v_cam[2] < 0.30 or v_cam[2] > 0.46:
                    continue
                off_axis_deg = math.degrees(math.acos(float(np.clip(v_cam[2] / max(dist_m, 1e-6), -1.0, 1.0))))
                if off_axis_deg > 15.0:
                    continue
                ray = (target - cam_pos) / max(dist_m, 1e-6)
                if belief.visited_rays:
                    min_ang = min(
                        math.degrees(math.acos(float(np.clip(np.dot(ray, r_old), -1.0, 1.0))))
                        for r_old in belief.visited_rays
                    )
                    if min_ang < max(8.0, self.min_ray_sep_deg * 0.85):
                        continue
                # 天顶角 beta >= 32° 即可完全避开白桌红外过曝黑洞（01_scan 实测 33° 时 cov>=0.96）
                beta_deg = math.degrees(math.acos(float(np.clip(-ray[2], -1.0, 1.0))))
                if beta_deg < 32.0:
                    continue

                cov_prior = self._prior_cov_base(R_c2b, dist_m)
                cov_pred = np.linalg.inv(inv_cur + np.linalg.inv(cov_prior + 1e-9 * np.eye(3)))
                sign_p, logdet_p = np.linalg.slogdet(cov_pred + 1e-9 * np.eye(3))
                info_gain = float(logdet_cur - logdet_p) if sign_p > 0 else 0.0
                vis_clear = self._ray_clearance_score(cam_pos, target, belief)
                azim_bonus = 0.0
                if belief.visited_rays:
                    h_new = ray[:2]
                    hn = float(np.linalg.norm(h_new))
                    if hn > 1e-4:
                        h_new = h_new / hn
                        daz_list = [
                            math.degrees(math.acos(float(np.clip(np.dot(h_new, r_old[:2] / np.linalg.norm(r_old[:2])), -1.0, 1.0))))
                            for r_old in belief.visited_rays if np.linalg.norm(r_old[:2]) > 1e-4
                        ]
                        if daz_list:
                            azim_bonus = 1.1 * min(1.0, min(daz_list) / 20.0)
                wrist_pen = 0.012 * (abs(dq_m[3]) + abs(dq_m[5]))
                move_cost = float(np.linalg.norm(dq_m) / 60.0 + wrist_pen)
                total = self.w_info * info_gain + self.w_vis * vis_clear + azim_bonus - self.w_move * move_cost
                cand = CandidateView(
                    q_deg=q_cand,
                    cam_pos=cam_pos,
                    ray_base=ray,
                    dist_m=dist_m,
                    beta_deg=round(beta_deg, 1),
                    theta_deg=round(float(dq_m[0]), 1),
                    score=total,
                    info_gain=info_gain,
                    vis_clear=vis_clear,
                    move_cost=move_cost,
                )
                if best is None or cand.score > best.score:
                    best = cand

        return best

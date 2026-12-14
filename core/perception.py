#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模块 1：单臂观测质量评估与各向异性不确定性建模（不依赖 MuJoCo/SDK）。"""
from __future__ import annotations

import math
import cv2
import numpy as np

from .segmenter import HSVColorSegmenter, TargetSegmenter
from .types import ObsAssessment, RGBDFrame


class ObsQualityEstimator:
    """从单帧或多帧 RGB-D 评估目标位置、遮挡程度、遮挡方向与各向异性协方差。"""

    def __init__(
        self,
        table_z_m: float = 0.0,
        min_depth_m: float = 0.10,
        max_depth_m: float = 1.50,
        alpha_lat: float = 0.004,
        beta_lat: float = 0.0015,
        alpha_dep: float = 0.12,
        beta_dep: float = 0.006,
        min_duck_px: int = 80,
        segmenter: TargetSegmenter | None = None,
        target_prompt: str = "",
    ) -> None:
        self.table_z_m = float(table_z_m)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.alpha_lat = float(alpha_lat)
        self.beta_lat = float(beta_lat)
        self.alpha_dep = float(alpha_dep)
        self.beta_dep = float(beta_dep)
        self.min_duck_px = int(min_duck_px)
        self.segmenter: TargetSegmenter = segmenter if segmenter is not None else HSVColorSegmenter("yellow")
        self.target_prompt = str(target_prompt or "")

    @staticmethod
    def yellow_mask(bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (16, 75, 80), (40, 255, 255))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        return m

    def target_mask(
        self,
        bgr: np.ndarray,
        uv_prior: tuple[float, float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """统一目标前景掩码接口：支持 HSV / 桌面显著性 / 远程 GPU 开放词汇分割。"""
        return self.segmenter.segment(bgr, prompt=self.target_prompt, uv_prior=uv_prior)

    @staticmethod
    def _backproject_mask(
        depth_m: np.ndarray,
        mask: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        min_d: float,
        max_d: float,
        max_pts: int = 2500,
    ) -> tuple[np.ndarray, np.ndarray]:
        valid = (mask > 0) & np.isfinite(depth_m) & (depth_m > min_d) & (depth_m < max_d)
        rows, cols = np.nonzero(valid)
        if len(rows) == 0:
            return np.empty((0, 3)), np.empty((0, 3))
        if len(rows) > max_pts:
            step = int(math.ceil(len(rows) / max_pts))
            rows, cols = rows[::step], cols[::step]
        z = depth_m[rows, cols].astype(np.float64)
        x = (cols - K[0, 2]) * z / K[0, 0]
        y = (rows - K[1, 2]) * z / K[1, 1]
        pc = np.column_stack([x, y, z])
        R = T_cam2base[:3, :3]
        t = T_cam2base[:3, 3]
        pb = pc @ R.T + t
        return pc, pb

    def assess_single(
        self,
        frame: RGBDFrame,
        expected_base_xyz: np.ndarray | None = None,
    ) -> ObsAssessment:
        H, W = frame.bgr.shape[:2]
        uv_exp_prior: np.ndarray | None = None
        if expected_base_xyz is not None:
            R_c2b = frame.T_cam2base[:3, :3]
            t_c2b = frame.T_cam2base[:3, 3]
            p_c_exp = R_c2b.T @ (np.asarray(expected_base_xyz, dtype=np.float64) - t_c2b)
            if p_c_exp[2] > 0.05:
                uv_exp = frame.K @ (p_c_exp / p_c_exp[2])
                uv_exp_prior = np.array([float(uv_exp[0]), float(uv_exp[1])], dtype=np.float64)

        mask_all = self.target_mask(frame.bgr, uv_prior=uv_exp_prior)
        cnts, _ = cv2.findContours(mask_all, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) >= self.min_duck_px]
        if not cnts:
            return ObsAssessment(
                valid=False,
                quality_score=0.0,
                depth_coverage=0.0,
                occlusion_ratio=1.0,
                reason="no_target_mask",
            )

        # 若已知上一帧三维先验位置，将其投影到本帧图像，优先锁定离投影点最近的黄色轮廓（防桌边黄球等杂物抢目标）
        c = None
        if expected_base_xyz is not None and len(cnts) >= 1:
            R_c2b = frame.T_cam2base[:3, :3]
            t_c2b = frame.T_cam2base[:3, 3]
            p_c_exp = R_c2b.T @ (np.asarray(expected_base_xyz, dtype=np.float64) - t_c2b)
            if p_c_exp[2] > 0.05:
                uv_exp = frame.K @ (p_c_exp / p_c_exp[2])
                u_e, v_e = float(uv_exp[0]), float(uv_exp[1])
                near_cands = []
                for cnt in cnts:
                    M = cv2.moments(cnt)
                    if M["m00"] <= 1e-6:
                        continue
                    cu, cv_ = M["m10"] / M["m00"], M["m01"] / M["m00"]
                    dist_px = math.hypot(cu - u_e, cv_ - v_e)
                    if dist_px <= 150.0:
                        near_cands.append((dist_px, cnt))
                if near_cands:
                    near_cands.sort(key=lambda x: x[0])
                    c = near_cands[0][1]

        if c is None:
            # 无先验或均远离先验时退回取面积最大的目标轮廓
            c = max(cnts, key=cv2.contourArea)
        duck_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(duck_mask, [c], -1, 255, -1)
        duck_px = int(cv2.countNonZero(duck_mask))

        # 1) 目标内部深度点反投影（略微腐蚀 2px 减少边界混合深度）
        inner_mask = cv2.erode(duck_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        if cv2.countNonZero(inner_mask) < 30:
            inner_mask = duck_mask
        pc, pb = self._backproject_mask(
            frame.depth_m, inner_mask, frame.K, frame.T_cam2base,
            self.min_depth_m, self.max_depth_m,
        )
        inner_px = max(int(cv2.countNonZero(inner_mask)), 1)
        depth_cov = float(
            np.count_nonzero(
                (inner_mask > 0)
                & np.isfinite(frame.depth_m)
                & (frame.depth_m > self.min_depth_m)
                & (frame.depth_m < self.max_depth_m)
            )
            / inner_px
        )
        if len(pb) < 20 or depth_cov < 0.16:
            return ObsAssessment(
                valid=False,
                quality_score=0.0,
                depth_coverage=depth_cov,
                occlusion_ratio=1.0,
                duck_pixels=duck_px,
                reason=f"low_depth_cov({depth_cov:.2f})",
            )

        # 先按物理桌面高度范围剔除明显属于空中夹爪手指的假深度点（目标必在桌面附近 -20mm ~ +150mm）
        z_ok = (pb[:, 2] >= self.table_z_m - 0.025) & (pb[:, 2] <= self.table_z_m + 0.150)
        if np.count_nonzero(z_ok) >= 15:
            pc = pc[z_ok]
            pb = pb[z_ok]
        else:
            return ObsAssessment(
                valid=False,
                quality_score=0.0,
                depth_coverage=depth_cov,
                occlusion_ratio=1.0,
                duck_pixels=duck_px,
                reason="finger_or_aerial_depth_only",
            )

        # 过滤出桌面以上的目标主体点（排除偶然渗入的远景背景）
        z_med_cam = float(np.median(pc[:, 2]))
        inlier = np.abs(pc[:, 2] - z_med_cam) < 0.08
        pc = pc[inlier]
        pb = pb[inlier]
        if len(pb) < 20:
            return ObsAssessment(
                valid=False,
                quality_score=0.0,
                depth_coverage=depth_cov,
                occlusion_ratio=1.0,
                duck_pixels=duck_px,
                reason="depth_outliers",
            )

        # 2) 检测外围轮廓的遮挡率（画面截断 + 近景障碍物/黑色夹爪紧邻）
        bnd = cv2.morphologyEx(duck_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        b_rows, b_cols = np.nonzero(bnd)
        n_bnd = max(len(b_rows), 1)

        # 2a) 画面边缘截断
        border_hit = (b_rows < 8) | (b_rows >= H - 8) | (b_cols < 8) | (b_cols >= W - 8)

        # 2b) 外侧环带（6..18 px）内是否存在显著更近的前景物体（遮挡物或夹爪）
        ring_out = cv2.dilate(duck_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37)))
        ring_in = cv2.dilate(duck_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        near_ring = cv2.bitwise_and(ring_out, cv2.bitwise_not(ring_in))

        # 标记比目标表面近 22mm 以上的近景像素（含障碍物和手指）
        dmap = frame.depth_m
        near_occ_px = (
            (near_ring > 0)
            & np.isfinite(dmap)
            & (dmap > 0.04)
            & (dmap < z_med_cam - 0.022)
        )
        # 也纳入暗黑色夹爪像素（防止夹爪进 100mm 盲区无深度时漏检）
        hsv = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2HSV)
        dark_finger = (near_ring > 0) & (hsv[:, :, 2] < 65) & (hsv[:, :, 1] < 90)
        occ_map = cv2.dilate(
            ((near_occ_px | dark_finger).astype(np.uint8) * 255),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        )
        occ_hit = (occ_map[b_rows, b_cols] > 0) | border_hit
        occ_ratio = float(np.mean(occ_hit))

        # 若同时被分割成多片黄色碎片（典型障碍物挡在中间），额外叠加遮挡惩罚
        if len(cnts) >= 2:
            second_area = sorted([cv2.contourArea(x) for x in cnts], reverse=True)[1]
            if second_area > 0.15 * cv2.contourArea(c):
                occ_ratio = min(1.0, occ_ratio + 0.35)

        # 3) 提取近景障碍物 3D 点云（基座系），用于 NBV 射线遮挡预检和反遮挡偏移
        # 仅保留高于桌面 25mm、且不属于夹爪近身 (<140mm) 的桌面静止障碍物
        occ_3d_mask = (
            (near_ring > 0)
            & np.isfinite(dmap)
            & (dmap > max(self.min_depth_m, 0.14))
            & (dmap < z_med_cam - 0.015)
        ).astype(np.uint8) * 255
        _, occ_pts_b = self._backproject_mask(
            dmap, occ_3d_mask, frame.K, frame.T_cam2base, 0.12, self.max_depth_m, max_pts=600
        )
        if len(occ_pts_b) > 0:
            occ_pts_b = occ_pts_b[occ_pts_b[:, 2] > self.table_z_m + 0.025]

        # 同时扩展更大范围背景里高出桌面 35mm 的障碍点（非黄鸭），给 NBV 射线避遮挡
        wide_ring = cv2.bitwise_and(
            cv2.dilate(duck_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141))),
            cv2.bitwise_not(cv2.dilate(duck_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))),
        )
        _, wide_pts_b = self._backproject_mask(
            dmap, wide_ring, frame.K, frame.T_cam2base, self.min_depth_m, self.max_depth_m, max_pts=1200
        )
        if len(wide_pts_b) > 0:
            # 排除太高（机械臂本体 > 0.16m）与桌面 (< table_z + 0.03m)
            obs_sel = (wide_pts_b[:, 2] > self.table_z_m + 0.032) & (wide_pts_b[:, 2] < self.table_z_m + 0.18)
            wide_obs_b = wide_pts_b[obs_sel]
        else:
            wide_obs_b = np.empty((0, 3))

        all_occ_b = (
            np.vstack([occ_pts_b, wide_obs_b])
            if (len(occ_pts_b) > 0 and len(wide_obs_b) > 0)
            else (occ_pts_b if len(occ_pts_b) > 0 else wide_obs_b)
        )

        # 4) 目标中心估计（采用可见表面点云中位数 + 桌面环带锚定高度，真实反映单视角偏置）
        p_cam = np.median(pc, axis=0)
        p_base = np.median(pb, axis=0)

        # 相对桌面高度估计（与真机 pick_duck_real.py 同口径）
        table_z_est = None
        outer_t = cv2.dilate(duck_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
        inner_t = cv2.dilate(duck_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
        table_ring = cv2.bitwise_and(outer_t, cv2.bitwise_not(inner_t))
        _, t_pts = self._backproject_mask(
            dmap, table_ring, frame.K, frame.T_cam2base, self.min_depth_m, self.max_depth_m, max_pts=800
        )
        if len(t_pts) >= 40:
            # 取较低 35% 分位以避开桌面上的障碍物顶面
            table_z_est = float(np.percentile(t_pts[:, 2], 25))
            rel_h = float(np.percentile(pb[:, 2], 85)) - table_z_est
            if 0.015 < rel_h < 0.12:
                p_base[2] = self.table_z_m + rel_h

        # 遮挡方向（基座系 XY：目标 -> 遮挡物）
        occ_dir_base = None
        if len(occ_pts_b) >= 10:
            v = np.median(occ_pts_b[:, :2], axis=0) - p_base[:2]
            vn = float(np.linalg.norm(v))
            if vn > 1e-4:
                occ_dir_base = np.array([v[0] / vn, v[1] / vn, 0.0])

        # 5) 综合观测质量分 S_obs 与各向异性协方差 Σ_i^B
        q_score = float(np.clip(depth_cov * (1.0 - 0.85 * occ_ratio), 0.0, 1.0))
        sigma_l = self.alpha_lat * z_med_cam + self.beta_lat
        sigma_d = self.alpha_dep * (z_med_cam ** 2) + self.beta_dep
        # 若遮挡严重，横向也会因为只看到残缺侧面而偏移，放大横向方差
        occ_lat_inflate = 1.0 + 6.0 * (occ_ratio ** 2)
        scale = 1.0 / max(q_score, 0.12)
        cov_c = scale * np.diag([
            (sigma_l ** 2) * occ_lat_inflate,
            (sigma_l ** 2) * occ_lat_inflate,
            sigma_d ** 2,
        ])
        R_c2b = frame.T_cam2base[:3, :3]
        cov_b = R_c2b @ cov_c @ R_c2b.T

        cam_pos = frame.T_cam2base[:3, 3]
        ray = p_base - cam_pos
        rn = float(np.linalg.norm(ray))
        ray = ray / rn if rn > 1e-6 else np.array([0.0, 0.0, -1.0])

        return ObsAssessment(
            valid=True,
            quality_score=q_score,
            depth_coverage=depth_cov,
            occlusion_ratio=occ_ratio,
            occluder_dir_base=occ_dir_base,
            occluder_points_base=all_occ_b if len(all_occ_b) > 0 else None,
            p_cam=p_cam,
            p_base=p_base,
            cov_base=cov_b,
            points_base=pb,
            table_z_est=table_z_est,
            cam_ray_base=ray,
            duck_pixels=duck_px,
            reason="ok",
        )

    def assess_multi(
        self,
        frames: list[RGBDFrame],
        expected_base_xyz: np.ndarray | None = None,
    ) -> ObsAssessment:
        """多帧聚合（兼顾仿真与真机噪声平滑，计算帧间抖动 jitter_m）。"""
        valid_obs = [self.assess_single(f, expected_base_xyz=expected_base_xyz) for f in frames]
        good = [o for o in valid_obs if o.valid]
        if len(good) < max(1, int(math.ceil(len(frames) * 0.45))):
            best_fail = max(valid_obs, key=lambda o: o.depth_coverage)
            return ObsAssessment(
                valid=False,
                quality_score=0.0,
                depth_coverage=best_fail.depth_coverage,
                occlusion_ratio=best_fail.occlusion_ratio,
                reason=f"insufficient_valid_frames({len(good)}/{len(frames)}):{best_fail.reason}",
            )

        pts = np.array([o.p_base for o in good])
        jitter_m = float(np.max(np.ptp(pts, axis=0))) if len(pts) >= 2 else 0.0
        # 选最后一帧为结构基础，用多帧中位数更新中心与质量
        ref = good[-1]
        p_med = np.median(pts, axis=0)
        q_med = float(np.median([o.quality_score for o in good]))
        q_final = float(q_med * math.exp(-jitter_m / 0.015))
        # 按抖动微调协方差
        cov_med = np.mean([o.cov_base for o in good], axis=0) * (1.0 + (jitter_m / 0.010) ** 2)

        return ObsAssessment(
            valid=True,
            quality_score=q_final,
            depth_coverage=float(np.median([o.depth_coverage for o in good])),
            occlusion_ratio=float(np.median([o.occlusion_ratio for o in good])),
            jitter_m=jitter_m,
            occluder_dir_base=ref.occluder_dir_base,
            occluder_points_base=ref.occluder_points_base,
            p_cam=ref.p_cam,
            p_base=p_med,
            cov_base=cov_med,
            points_base=ref.points_base,
            table_z_est=ref.table_z_est,
            cam_ray_base=ref.cam_ray_base,
            duck_pixels=int(np.median([o.duck_pixels for o in good])),
            reason="ok",
        )

    def estimate_coarse_from_rgb(
        self,
        frame: RGBDFrame,
        obj_half_height_m: float = 0.028,
    ) -> ObsAssessment | None:
        """第一眼 RGB 射线-桌面平面相交粗定位（当强光/反光吃掉深度但 RGB 已清晰看到目标时立即锁定大概位置）。"""
        H, W = frame.bgr.shape[:2]
        mask_all = self.target_mask(frame.bgr)
        cnts, _ = cv2.findContours(mask_all, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) >= self.min_duck_px]
        if not cnts:
            return None

        c = max(cnts, key=cv2.contourArea)
        M = cv2.moments(c)
        if M["m00"] <= 1e-6:
            return None
        u = float(M["m10"] / M["m00"])
        v = float(M["m01"] / M["m00"])
        area = int(cv2.contourArea(c))

        # 从相机光心沿像素 (u, v) 射出单位射线，与桌面以上 obj_half_height_m 平面求交
        ray_cam = np.linalg.inv(frame.K) @ np.array([u, v, 1.0], dtype=np.float64)
        ray_cam = ray_cam / max(float(np.linalg.norm(ray_cam)), 1e-9)
        R_c2b = frame.T_cam2base[:3, :3]
        cam_pos = frame.T_cam2base[:3, 3]
        ray_base = R_c2b @ ray_cam
        if ray_base[2] >= -0.15:
            return None
        z_plane = self.table_z_m + float(obj_half_height_m)
        lam = (z_plane - cam_pos[2]) / ray_base[2]
        if not (0.15 <= lam <= 0.85):
            return None
        p_base = cam_pos + lam * ray_base
        r_xy = float(math.hypot(p_base[0], p_base[1]))
        if not (0.10 <= r_xy <= 0.45):
            return None

        p_cam = ray_cam * lam
        # 粗定位给予较宽协方差，供后续定向观察位与悬停 RSE 进一步拉精
        cov_b = np.diag([0.026 ** 2, 0.026 ** 2, 0.020 ** 2])
        return ObsAssessment(
            valid=True,
            quality_score=0.22,
            depth_coverage=0.0,
            occlusion_ratio=0.0,
            jitter_m=0.0,
            p_cam=p_cam,
            p_base=p_base,
            cov_base=cov_b,
            points_base=None,
            table_z_est=self.table_z_m,
            cam_ray_base=ray_base,
            duck_pixels=area,
            reason="rgb_plane_coarse",
        )

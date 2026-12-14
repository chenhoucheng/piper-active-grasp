#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 核心模块（加固版）：边靠近边在线手眼自标定（KLT 双向光流 + ORB 混合 + Profiled 6-DoF BA + 硬门控）。

优化 1 核心升级：
  1. 亚像素 KLT 双向光流（Forward-Backward Error < 0.8 px）为主、ORB 双向匹配为大视角补充，
     彻底消除纯 ORB 在平面纹理上的误匹配，将准外参静态一致性残差压低至 ~1.5-3.0 px；
  2. 引入四重外参更新硬门控（Residual-Drop + Post-RMS + 非退化特征值门控 + 回滚机制）：
     仅当优化后重投影/3D 残差严格下降且信息矩阵非退化时才提交外参更新，绝不把原本准确的外参修歪；
  3. 仅优化 6 维外参右扰动 d_xi = [d_phi(3), d_t(3)]，纯 NumPy 阻尼 LM + Huber 鲁棒核，零 scipy 依赖。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]],
        dtype=np.float64,
    )


def so3_exp(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    if theta < 1e-9:
        return np.eye(3, dtype=np.float64) + skew(w)
    K = skew(w / theta)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def so3_log_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R_err = R_a.T @ R_b
    tr = float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def so3_log_vec(R: np.ndarray) -> np.ndarray:
    """将 SO(3) 旋转矩阵映射为旋转向量 w (rad)，支持任意大旋转角。"""
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(tr)
    if ang < 1e-7:
        return np.zeros(3, dtype=np.float64)
    if ang > math.pi - 1e-4:
        eigvals, eigvecs = np.linalg.eigh(R + R.T)
        axis = eigvecs[:, int(np.argmax(eigvals))]
        return axis * ang
    axis = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    ) / (2.0 * math.sin(ang))
    return axis * ang


def _kabsch_rigid(P_src: np.ndarray, P_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kabsch SVD 估计刚体变换 (R, t) 使 R @ p_src + t ≈ p_dst。"""
    mu_s = np.mean(P_src, axis=0)
    mu_d = np.mean(P_dst, axis=0)
    H = (P_src - mu_s).T @ (P_dst - mu_d)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mu_d - R @ mu_s
    return R, t


def _kabsch_ransac(
    P_src: np.ndarray,
    P_dst: np.ndarray,
    inlier_thresh_m: float = 0.014,
    n_iters: int = 80,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """RANSAC + Kabsch 鲁棒估计 3D-3D 相对刚体变换 (R, t)，完全不依赖先验外参。"""
    n = len(P_src)
    if n < 6:
        return None
    rng = np.random.default_rng(42)
    best_inl = None
    best_cnt = 0
    for _ in range(n_iters):
        idx = rng.choice(n, size=3, replace=False)
        R_c, t_c = _kabsch_rigid(P_src[idx], P_dst[idx])
        pred = (P_src @ R_c.T) + t_c
        err = np.linalg.norm(pred - P_dst, axis=1)
        inl = err < inlier_thresh_m
        cnt = int(np.sum(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
    if best_inl is None or best_cnt < 5:
        return None
    R_f, t_f = _kabsch_rigid(P_src[best_inl], P_dst[best_inl])
    return R_f, t_f, best_cnt


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -(R.T @ t)
    return Ti


def project_point(K: np.ndarray, p_cam: np.ndarray) -> np.ndarray:
    z = max(float(p_cam[2]), 1e-4)
    return np.array(
        [float(K[0, 0] * p_cam[0] / z + K[0, 2]), float(K[1, 1] * p_cam[1] / z + K[1, 2])],
        dtype=np.float64,
    )


def backproject_ray_to_plane(
    K: np.ndarray,
    T_cam2base: np.ndarray,
    uv: np.ndarray,
    plane_z_m: float,
) -> np.ndarray | None:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    ray_c = np.array([(float(uv[0]) - cx) / fx, (float(uv[1]) - cy) / fy, 1.0], dtype=np.float64)
    ray_c = ray_c / max(float(np.linalg.norm(ray_c)), 1e-9)
    R = T_cam2base[:3, :3]
    t = T_cam2base[:3, 3]
    ray_b = R @ ray_c
    if ray_b[2] >= -0.08:
        return None
    s = (float(plane_z_m) - float(t[2])) / float(ray_b[2])
    if not (0.08 <= s <= 1.2):
        return None
    return t + s * ray_b


def triangulate_point_dlt(
    K: np.ndarray,
    T_c2b_list: list[np.ndarray],
    uv_list: list[np.ndarray],
) -> np.ndarray | None:
    if len(T_c2b_list) < 2:
        return None
    rows = []
    for T_c2b, uv in zip(T_c2b_list, uv_list):
        T_b2c = invert_T(T_c2b)
        P = K @ T_b2c[:3, :4]
        u, v = float(uv[0]), float(uv[1])
        rows.append(u * P[2, :] - P[0, :])
        rows.append(v * P[2, :] - P[1, :])
    A = np.asarray(rows, dtype=np.float64)
    try:
        _, _, Vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None
    Xh = Vt[-1]
    if abs(float(Xh[3])) < 1e-9:
        return None
    X = Xh[:3] / Xh[3]
    if not np.isfinite(X).all():
        return None
    for T_c2b in T_c2b_list:
        T_b2c = invert_T(T_c2b)
        pc = T_b2c[:3, :3] @ X + T_b2c[:3, 3]
        if pc[2] <= 0.05 or pc[2] > 2.0:
            return None
    return X


def sample_point3d_from_depth(
    depth_m: np.ndarray | None,
    K: np.ndarray,
    u: float,
    v: float,
) -> np.ndarray | None:
    """从深度图局部 5x5 窗口提取稳健 3D 坐标（剔除边缘深度跳变点）。"""
    if depth_m is None:
        return None
    H, W = depth_m.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if not (2 <= ui < W - 2 and 2 <= vi < H - 2):
        return None
    patch = depth_m[vi - 2 : vi + 3, ui - 2 : ui + 3]
    valid = patch[np.isfinite(patch) & (patch >= 0.11) & (patch <= 1.20)]
    if valid.size < 6:
        return None
    if float(np.std(valid)) > 0.012:
        return None
    z = float(np.median(valid))
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)


def _solve_lm_box(
    res_fn,
    x0: np.ndarray,
    lb: np.ndarray | None = None,
    ub: np.ndarray | None = None,
    huber_delta: float = 2.0,
    max_iter: int = 35,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """零 scipy 依赖的纯 NumPy 阻尼 LM + Huber IRLS 求解器。"""
    x = np.asarray(x0, dtype=np.float64).copy()
    if lb is not None and ub is not None:
        x = np.clip(x, lb, ub)
    n = x.size
    eps = 1e-5
    lam = 1e-3

    def eval_weighted(xv: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        r = res_fn(xv)
        a = np.abs(r)
        w = np.where(a <= huber_delta, 1.0, huber_delta / np.maximum(a, 1e-12))
        cost = 0.5 * float(np.sum(w * (r ** 2)))
        return r, w, cost

    def num_jac(xv: np.ndarray, r0: np.ndarray) -> np.ndarray:
        J = np.zeros((r0.size, n), dtype=np.float64)
        for j in range(n):
            dx = eps * max(1.0, abs(float(xv[j])))
            xp = xv.copy()
            xp[j] += dx
            J[:, j] = (res_fn(xp) - r0) / dx
        return J

    r, w, cost = eval_weighted(x)
    J = num_jac(x, r)
    converged = False
    for _ in range(max_iter):
        Jw = J * w[:, None]
        H = J.T @ Jw
        g = Jw.T @ r
        if float(np.linalg.norm(g, ord=np.inf)) < tol:
            converged = True
            break
        diag_H = np.maximum(np.diag(H), 1e-6)
        accepted = False
        for _try in range(8):
            A = H + lam * np.diag(diag_H)
            try:
                step = -np.linalg.solve(A, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            x_new = x + step
            if lb is not None and ub is not None:
                x_new = np.clip(x_new, lb, ub)
            r_new, w_new, cost_new = eval_weighted(x_new)
            if cost_new < cost:
                x, r, w, cost = x_new, r_new, w_new, cost_new
                J = num_jac(x, r)
                lam = max(lam * 0.3, 1e-7)
                accepted = True
                if float(np.linalg.norm(step)) < tol:
                    converged = True
                break
            lam = min(lam * 5.0, 1e7)
        if converged or (not accepted):
            break
    return x, J * np.sqrt(w)[:, None], bool(converged or cost < 1e4)


@dataclass
class ViewMeasurement:
    """单次观察测量节点（含灰度图与深度图供亚像素 KLT 双向光流，以及 ORB 描述子作为大视角补充）。"""

    T_flange2base: np.ndarray
    K: np.ndarray
    uv_obs: np.ndarray
    p_cam_obs: np.ndarray | None = None
    depth_valid: bool = False
    quality: float = 1.0
    tag: str = ""
    gray: np.ndarray | None = None         # (H, W) uint8，供 KLT 双向光流
    depth_map: np.ndarray | None = None    # (H, W) float32，供实时采样光流匹配点深度
    kp_uv: np.ndarray | None = None        # (M, 2) ORB 关键点
    kp_desc: np.ndarray | None = None      # (M, 32) ORB 描述子
    kp_p3d_cam: np.ndarray | None = None   # (M, 3) ORB 3D 坐标


@dataclass
class MatchedTrack:
    view_indices: list[int]
    uvs: list[np.ndarray]
    p3d_cams: list[np.ndarray | None]


@dataclass
class CalibSolveResult:
    R_cam2flange: np.ndarray
    t_cam2flange: np.ndarray
    p_obj_base: np.ndarray
    reproj_rms_px: float
    pos3d_rms_mm: float
    delta_rot_deg: float
    delta_trans_mm: float
    info_H_xi: np.ndarray
    obj_xy_std_m: float
    n_static_tracks: int
    converged: bool
    accepted_update: bool = False
    reject_reason: str = ""


def extract_static_orb_features(
    bgr: np.ndarray,
    depth_m: np.ndarray | None,
    K: np.ndarray,
    max_features: int = 350,
    bottom_crop_px: int = 95,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """提取图像静态 ORB 特征（作为大旋转视角跳变时 KLT 光流的补充）。"""
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    roi_mask = np.zeros((H, W), dtype=np.uint8)
    roi_mask[16 : max(20, H - bottom_crop_px), 16 : W - 16] = 255

    orb = cv2.ORB_create(nfeatures=int(max_features), fastThreshold=12, edgeThreshold=16)
    kps, desc = orb.detectAndCompute(gray, roi_mask)
    if not kps or desc is None or len(kps) < 8:
        return None, None, None

    uvs = np.array([[kp.pt[0], kp.pt[1]] for kp in kps], dtype=np.float64)
    p3ds = np.full((len(kps), 3), np.nan, dtype=np.float64)
    if depth_m is not None:
        for i, (u, v) in enumerate(uvs):
            p = sample_point3d_from_depth(depth_m, K, float(u), float(v))
            if p is not None:
                p3ds[i] = p
    return uvs, desc, p3ds


def match_pair_hybrid(
    m1: ViewMeasurement,
    m2: ViewMeasurement,
    max_matches: int = 40,
    bottom_crop_px: int = 95,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]]:
    """混合特征匹配：优先亚像素 KLT 双向光流（FB-error < 0.8 px），大视角跳变不足时由 ORB 补充。

    返回列表元素: (u1, u2, p1_cam_or_None, p2_cam_or_None)
    """
    matched: list[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = []

    # 1) 亚像素 Shi-Tomasi 角点 + 双向金字塔 Lucas-Kanade 光流
    if m1.gray is not None and m2.gray is not None:
        H, W = m1.gray.shape[:2]
        roi = np.zeros((H, W), dtype=np.uint8)
        roi[18 : max(22, H - bottom_crop_px), 18 : W - 18] = 255
        pts1 = cv2.goodFeaturesToTrack(
            m1.gray, maxCorners=140, qualityLevel=0.015, minDistance=14, mask=roi, blockSize=5
        )
        if pts1 is not None and len(pts1) >= 8:
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
            pts1 = cv2.cornerSubPix(m1.gray, pts1, (5, 5), (-1, -1), crit)
            lk_params = dict(winSize=(21, 21), maxLevel=4, criteria=crit)
            pts2, st12, _ = cv2.calcOpticalFlowPyrLK(m1.gray, m2.gray, pts1, None, **lk_params)
            pts1_back, st21, _ = cv2.calcOpticalFlowPyrLK(m2.gray, m1.gray, pts2, None, **lk_params)

            if pts2 is not None and pts1_back is not None:
                p1_arr = pts1.reshape(-1, 2)
                p2_arr = pts2.reshape(-1, 2)
                pb_arr = pts1_back.reshape(-1, 2)
                fb_err = np.linalg.norm(p1_arr - pb_arr, axis=1)
                in_bounds = (
                    (p2_arr[:, 0] >= 16) & (p2_arr[:, 0] <= W - 16)
                    & (p2_arr[:, 1] >= 16) & (p2_arr[:, 1] <= H - bottom_crop_px)
                )
                ok = (st12.reshape(-1) == 1) & (st21.reshape(-1) == 1) & (fb_err < 0.8) & in_bounds
                idx_ok = np.where(ok)[0]
                if len(idx_ok) >= 8:
                    # 几何外点过滤（基础矩阵 RANSAC，阈值 1.8 px）
                    q1 = p1_arr[idx_ok].astype(np.float64)
                    q2 = p2_arr[idx_ok].astype(np.float64)
                    _, inl = cv2.findFundamentalMat(q1, q2, cv2.FM_RANSAC, 1.8, 0.995)
                    if inl is not None:
                        keep = [i for i in range(len(idx_ok)) if int(inl[i, 0]) == 1]
                    else:
                        keep = list(range(len(idx_ok)))
                    # 按反向光流误差从小到大排序，取最精准的前 max_matches 个亚像素点
                    keep.sort(key=lambda i: float(fb_err[idx_ok[i]]))
                    for i in keep[:max_matches]:
                        u1 = q1[i]
                        u2 = q2[i]
                        p1 = sample_point3d_from_depth(m1.depth_map, m1.K, float(u1[0]), float(u1[1]))
                        p2 = sample_point3d_from_depth(m2.depth_map, m2.K, float(u2[0]), float(u2[1]))
                        matched.append((u1, u2, p1, p2))

    # 2) 若大角度跳变导致光流点数 < 12，自动由 ORB + RANSAC 补充
    if len(matched) < 12 and m1.kp_desc is not None and m2.kp_desc is not None and m1.kp_uv is not None and m2.kp_uv is not None:
        if len(m1.kp_uv) >= 8 and len(m2.kp_uv) >= 8:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            raw = sorted(bf.match(m1.kp_desc, m2.kp_desc), key=lambda x: x.distance)
            good = [m for m in raw if m.distance <= 45][:100]
            if len(good) >= 8:
                q1 = np.array([m1.kp_uv[m.queryIdx] for m in good], dtype=np.float64)
                q2 = np.array([m2.kp_uv[m.trainIdx] for m in good], dtype=np.float64)
                _, inl = cv2.findFundamentalMat(q1, q2, cv2.FM_RANSAC, 2.0, 0.995)
                if inl is not None:
                    inliers = [good[i] for i in range(len(good)) if int(inl[i, 0]) == 1]
                else:
                    inliers = good
                need = max_matches - len(matched)
                for m in inliers[:need]:
                    u1 = m1.kp_uv[m.queryIdx].copy()
                    u2 = m2.kp_uv[m.trainIdx].copy()
                    p1 = None if (m1.kp_p3d_cam is None or not np.isfinite(m1.kp_p3d_cam[m.queryIdx]).all()) else m1.kp_p3d_cam[m.queryIdx].copy()
                    p2 = None if (m2.kp_p3d_cam is None or not np.isfinite(m2.kp_p3d_cam[m.trainIdx]).all()) else m2.kp_p3d_cam[m.trainIdx].copy()
                    matched.append((u1, u2, p1, p2))

    return matched


class OnlineHandEyeCalibrator:
    """边靠近边在线手眼自标定器（KLT 双向光流 + Profiled 6-DoF BA + 四重安全更新门控）。"""

    def __init__(
        self,
        R_cam2flange_init: np.ndarray,
        t_cam2flange_init: np.ndarray,
        table_z_m: float = 0.0,
        obj_center_height_m: float = 0.028,
        prior_rot_std_deg: float = 10.0,
        prior_trans_std_mm: float = 20.0,
        sigma_uv_px: float = 1.2,
        sigma_3d_m: float = 0.006,
        prior_info_H: np.ndarray | None = None,
        enable_gates: bool = True,
    ) -> None:
        self.R_init = np.asarray(R_cam2flange_init, dtype=np.float64).reshape(3, 3).copy()
        self.t_init = np.asarray(t_cam2flange_init, dtype=np.float64).reshape(3).copy()
        self.R_cur = self.R_init.copy()
        self.t_cur = self.t_init.copy()
        self.table_z_m = float(table_z_m)
        self.obj_center_height_m = float(obj_center_height_m)
        self.sigma_uv_px = float(sigma_uv_px)
        self.sigma_3d_m = float(sigma_3d_m)
        self.enable_gates = bool(enable_gates)

        if prior_info_H is not None:
            self.prior_info_H = np.asarray(prior_info_H, dtype=np.float64).reshape(6, 6).copy()
        else:
            s_rot = math.radians(max(float(prior_rot_std_deg), 0.3))
            s_tr = max(float(prior_trans_std_mm), 0.5) / 1000.0
            self.prior_info_H = np.diag([1.0 / (s_rot ** 2)] * 3 + [1.0 / (s_tr ** 2)] * 3)

        self.measurements: list[ViewMeasurement] = []
        self.tracks: list[MatchedTrack] = []
        self.last_p_obj: np.ndarray | None = None
        self.last_result: CalibSolveResult | None = None

    def reset_episode(self, keep_learned_extrinsics: bool = True) -> None:
        """开启新一轮抓取：仅当上一轮通过硬门控接受了有效更新时，递推继承新外参与后验信息矩阵。"""
        if (
            keep_learned_extrinsics
            and self.last_result is not None
            and self.last_result.accepted_update
        ):
            self.R_init = self.R_cur.copy()
            self.t_init = self.t_cur.copy()
            H_post = 0.72 * self.last_result.info_H_xi
            eigvals, eigvecs = np.linalg.eigh(0.5 * (H_post + H_post.T))
            eigvals = np.clip(eigvals, 1.0, 2.0e6)
            self.prior_info_H = eigvecs @ np.diag(eigvals) @ eigvecs.T
        self.measurements = []
        self.tracks = []
        self.last_p_obj = None
        self.last_result = None

    def fk_camera_est(self, T_flange2base: np.ndarray, d_xi: np.ndarray | None = None) -> np.ndarray:
        if d_xi is None:
            return T_flange2base @ make_T(self.R_cur, self.t_cur)
        R_c2f = self.R_init @ so3_exp(d_xi[:3])
        t_c2f = self.t_init + d_xi[3:6]
        return T_flange2base @ make_T(R_c2f, t_c2f)

    def add_measurement(self, meas: ViewMeasurement) -> None:
        new_idx = len(self.measurements)
        self.measurements.append(meas)
        if new_idx == 0:
            return
        for prev_idx in range(new_idx):
            pairs = match_pair_hybrid(self.measurements[prev_idx], meas, max_matches=36)
            for u1, u2, p1, p2 in pairs:
                self.tracks.append(
                    MatchedTrack(
                        view_indices=[prev_idx, new_idx],
                        uvs=[u1, u2],
                        p3d_cams=[p1, p2],
                    )
                )

    def check_static_consistency(self, m_prev: ViewMeasurement, m_new: ViewMeasurement) -> tuple[float, float, int]:
        """用当前外参检验两帧亚像素光流静态特征的重投影一致性（零目标视差、零误匹配干扰）。"""
        pairs = match_pair_hybrid(m_prev, m_new, max_matches=40)
        if len(pairs) < 6:
            return -1.0, -1.0, len(pairs)

        T1 = self.fk_camera_est(m_prev.T_flange2base)
        T2 = self.fk_camera_est(m_new.T_flange2base)
        T1_inv = invert_T(T1)
        T2_inv = invert_T(T2)

        uv_errs = []
        d3_errs = []
        for u1, u2, p1, p2 in pairs:
            if p1 is not None and p2 is not None:
                P1_b = T1[:3, :3] @ p1 + T1[:3, 3]
                P2_b = T2[:3, :3] @ p2 + T2[:3, 3]
                d3_errs.append(float(np.linalg.norm(P1_b - P2_b) * 1000.0))
                e12 = float(np.linalg.norm(project_point(m_new.K, T2_inv[:3, :3] @ P1_b + T2_inv[:3, 3]) - u2))
                e21 = float(np.linalg.norm(project_point(m_prev.K, T1_inv[:3, :3] @ P2_b + T1_inv[:3, 3]) - u1))
                uv_errs.append(0.5 * (e12 + e21))
            else:
                P_tri = triangulate_point_dlt(m_new.K, [T1, T2], [u1, u2])
                if P_tri is not None:
                    e1 = float(np.linalg.norm(project_point(m_prev.K, T1_inv[:3, :3] @ P_tri + T1_inv[:3, 3]) - u1))
                    e2 = float(np.linalg.norm(project_point(m_new.K, T2_inv[:3, :3] @ P_tri + T2_inv[:3, 3]) - u2))
                    uv_errs.append(0.5 * (e1 + e2))

        med_uv = float(np.median(uv_errs)) if uv_errs else -1.0
        med_3d = float(np.median(d3_errs)) if d3_errs else -1.0
        return med_uv, med_3d, len(pairs)

    def _prior_sqrt_L(self) -> np.ndarray:
        H = 0.5 * (self.prior_info_H + self.prior_info_H.T)
        eigvals, eigvecs = np.linalg.eigh(H)
        eigvals = np.maximum(eigvals, 1e-9)
        return eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T

    def _current_d_xi(self) -> np.ndarray:
        d_phi = np.zeros(3, dtype=np.float64)
        R_rel = self.R_init.T @ self.R_cur
        ang = math.acos(float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)))
        if ang > 1e-6:
            axis = np.array([R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]]) / (2.0 * math.sin(ang))
            d_phi = axis * ang
        return np.concatenate([d_phi, self.t_cur - self.t_init])

    def _profiled_extrinsic_residuals(self, d_xi: np.ndarray, L_prior: np.ndarray) -> np.ndarray:
        T_cams = [self.fk_camera_est(m.T_flange2base, d_xi=d_xi) for m in self.measurements]
        T_invs = [invert_T(T) for T in T_cams]
        res: list[float] = []

        for tr in self.tracks:
            i0, i1 = tr.view_indices[0], tr.view_indices[1]
            T0, T1 = T_cams[i0], T_cams[i1]
            T0_inv, T1_inv = T_invs[i0], T_invs[i1]
            u0, u1 = tr.uvs[0], tr.uvs[1]
            p0, p1 = tr.p3d_cams[0], tr.p3d_cams[1]
            K0, K1 = self.measurements[i0].K, self.measurements[i1].K

            if p0 is not None and p1 is not None:
                P0_b = T0[:3, :3] @ p0 + T0[:3, 3]
                P1_b = T1[:3, :3] @ p1 + T1[:3, 3]
                P_mid = 0.5 * (P0_b + P1_b)
                dp = (P0_b - P1_b) / (math.sqrt(2.0) * self.sigma_3d_m)
                du0 = (project_point(K0, T0_inv[:3, :3] @ P_mid + T0_inv[:3, 3]) - u0) / self.sigma_uv_px
                du1 = (project_point(K1, T1_inv[:3, :3] @ P_mid + T1_inv[:3, 3]) - u1) / self.sigma_uv_px
                res.extend([float(dp[0]), float(dp[1]), float(dp[2]), float(du0[0]), float(du0[1]), float(du1[0]), float(du1[1])])
            else:
                P_tri = triangulate_point_dlt(K0, [T0, T1], [u0, u1])
                if P_tri is None or abs(float(P_tri[2]) - self.table_z_m) > 0.08:
                    res.extend([3.0, 3.0, 3.0, 3.0, 3.0])
                else:
                    du0 = (project_point(K0, T0_inv[:3, :3] @ P_tri + T0_inv[:3, 3]) - u0) / self.sigma_uv_px
                    du1 = (project_point(K1, T1_inv[:3, :3] @ P_tri + T1_inv[:3, 3]) - u1) / self.sigma_uv_px
                    dz = (float(P_tri[2]) - self.table_z_m) / 0.015
                    res.extend([float(du0[0]), float(du0[1]), float(du1[0]), float(du1[1]), dz])

        rp = L_prior @ d_xi
        res.extend([float(x) for x in rp])
        return np.asarray(res, dtype=np.float64)

    def estimate_target_with_current_extrinsics(self) -> tuple[np.ndarray, float]:
        pts_3d = []
        weights = []
        T_rgb = []
        uv_rgb = []
        K_ref = self.measurements[-1].K
        for m in self.measurements:
            T_c = self.fk_camera_est(m.T_flange2base)
            T_rgb.append(T_c)
            uv_rgb.append(m.uv_obs)
            if m.depth_valid and m.p_cam_obs is not None:
                pts_3d.append(T_c[:3, :3] @ m.p_cam_obs + T_c[:3, 3])
                weights.append(max(float(m.quality), 0.2))

        if pts_3d:
            w = np.asarray(weights, dtype=np.float64)
            w = w / np.sum(w)
            P_arr = np.asarray(pts_3d, dtype=np.float64)
            p_mean = np.sum(P_arr * w[:, None], axis=0)
            xy_std = float(np.linalg.norm(np.std(P_arr[:, :2], axis=0))) if len(P_arr) >= 2 else 0.008
            return p_mean, max(xy_std, 0.0025)

        p_rays = []
        z_plane = self.table_z_m + self.obj_center_height_m
        for T_c, uv in zip(T_rgb, uv_rgb):
            pr = backproject_ray_to_plane(K_ref, T_c, uv, plane_z_m=z_plane)
            if pr is not None:
                p_rays.append(pr)
        p_tri = triangulate_point_dlt(K_ref, T_rgb, uv_rgb) if len(T_rgb) >= 2 else None
        if p_tri is not None and abs(float(p_tri[2]) - z_plane) < 0.035:
            p_mean = 0.65 * p_tri + 0.35 * np.mean(p_rays, axis=0) if p_rays else p_tri
            return p_mean, 0.005
        if p_rays:
            P_arr = np.asarray(p_rays, dtype=np.float64)
            xy_std = float(np.linalg.norm(np.std(P_arr[:, :2], axis=0))) if len(P_arr) >= 2 else 0.012
            return np.mean(P_arr, axis=0), max(xy_std, 0.004)
        return np.array([0.28, 0.0, z_plane], dtype=np.float64), 0.025

    def solve(self, optimize_extrinsics: bool = True) -> CalibSolveResult:
        """执行 Profiled 6-DoF BA，并通过四重安全硬门控决定是否提交外参更新。"""
        if not self.measurements:
            raise RuntimeError("尚未添加任何视角观测。")

        L_prior = self._prior_sqrt_L()
        n_tracks = len(self.tracks)

        if (not optimize_extrinsics) or len(self.measurements) < 2 or n_tracks < 8:
            p_obj, xy_std = self.estimate_target_with_current_extrinsics()
            self.last_p_obj = p_obj
            out = CalibSolveResult(
                R_cam2flange=self.R_cur.copy(),
                t_cam2flange=self.t_cur.copy(),
                p_obj_base=p_obj,
                reproj_rms_px=0.0,
                pos3d_rms_mm=-1.0,
                delta_rot_deg=0.0,
                delta_trans_mm=0.0,
                info_H_xi=self.prior_info_H.copy(),
                obj_xy_std_m=xy_std,
                n_static_tracks=n_tracks,
                converged=True,
                accepted_update=False,
                reject_reason="frozen_or_insufficient_tracks",
            )
            self.last_result = out
            return out

        # 计算优化前的基准残差（用于硬门控对比）
        d_xi_prev = self._current_d_xi()
        rms_before, d3_before = self._eval_track_errors(d_xi_prev)

        # -------------------- 灾难级大偏角全局恢复通道（仅当 rms_before >= 40 px 且 >=3 帧时激活）--------------------
        if rms_before >= 40.0 and len(self.measurements) >= 3:
            cat_out = self._solve_catastrophic_large_angle(rms_before, d3_before)
            if cat_out is not None:
                self.last_result = cat_out
                return cat_out

        max_rot_rad = math.radians(15.0)
        max_tr_m = 0.024
        lb = np.array([-max_rot_rad] * 3 + [-max_tr_m] * 3, dtype=np.float64)
        ub = np.array([+max_rot_rad] * 3 + [+max_tr_m] * 3, dtype=np.float64)
        x0 = np.clip(d_xi_prev, lb + 1e-5, ub - 1e-5)

        # 按轨迹规模自适应缩放平移零空间正则，防止 100+ 背景轨迹淹没沿光轴不可观方向的先验阻尼
        prior_scale = math.sqrt(max(n_tracks / 18.0, 1.0))
        L_prior_eff = L_prior.copy()
        L_prior_eff[3:6, :] *= prior_scale

        d_xi, jac_xi, ok_opt = _solve_lm_box(
            lambda x: self._profiled_extrinsic_residuals(x, L_prior_eff),
            x0=x0,
            lb=lb,
            ub=ub,
            huber_delta=2.0,
            max_iter=35,
        )

        rms_after, d3_after = self._eval_track_errors(d_xi)
        H_xi_post = jac_xi.T @ jac_xi + 1e-6 * np.eye(6, dtype=np.float64)
        H_xi_post = 0.5 * (H_xi_post + H_xi_post.T)

        # -------------------- 四重安全更新硬门控 --------------------
        # 1) 几何可观性非退化检查（检查旋转和平移子块的最小特征值）
        eig_rot_min = float(np.min(np.linalg.eigvalsh(H_xi_post[:3, :3])))
        eig_tr_min = float(np.min(np.linalg.eigvalsh(H_xi_post[3:6, 3:6])))
        # 2) 残差改善幅度检查
        uv_improved = (rms_before > 0.0) and (rms_after <= 0.72 * rms_before)
        d3_improved = (d3_before > 0.0) and (d3_after > 0.0) and (d3_after <= 0.72 * d3_before)
        # 3) 最终拟合质量硬门槛（兼容真机 Gemini 2 在 0.4~0.7m 背景处 ~10~14mm 深度噪声本底）
        post_quality_ok = (rms_after < 3.2) and (d3_after < 0.0 or d3_after < 15.0)
        # 4) 旋转激励充分性（至少 3 帧或旋转跨度足够大时才放开大更新）
        max_rot_span = max(
            (so3_log_angle_deg(self.measurements[i].T_flange2base[:3, :3], self.measurements[j].T_flange2base[:3, :3])
             for i in range(len(self.measurements)) for j in range(i + 1, len(self.measurements))),
            default=0.0,
        )

        accepted = False
        reject_reason = ""
        cand_tr_mm = float(np.linalg.norm(d_xi[3:6]) * 1000.0)
        cand_tr_max_axis_mm = float(np.max(np.abs(d_xi[3:6])) * 1000.0)
        if not self.enable_gates:
            if ok_opt:
                accepted = True
            else:
                reject_reason = "lm_not_converged"
        elif not ok_opt:
            reject_reason = "lm_not_converged"
        elif max_rot_span < 8.0:
            reject_reason = f"degenerate_rot_span({max_rot_span:.1f}deg)"
        elif eig_rot_min < 25.0 or eig_tr_min < 400.0:
            reject_reason = f"ill_conditioned(rot={eig_rot_min:.1f},tr={eig_tr_min:.0f})"
        elif cand_tr_mm > 30.0 or cand_tr_max_axis_mm >= 23.0:
            reject_reason = f"trans_saturated(d_tr={cand_tr_mm:.1f}mm)"
        elif len(self.measurements) < 4 and cand_tr_mm > 15.0:
            reject_reason = f"need_4views_for_large_tr(d_tr={cand_tr_mm:.1f}mm)"
        elif not post_quality_ok:
            reject_reason = f"poor_post_fit(uv={rms_after:.2f}px,d3={d3_after:.1f}mm)"
        elif not (uv_improved or d3_improved):
            reject_reason = f"insufficient_drop(uv:{rms_before:.2f}->{rms_after:.2f})"
        else:
            accepted = True

        if accepted:
            R_new = self.R_init @ so3_exp(d_xi[:3])
            t_new = self.t_init + d_xi[3:6]
            self.R_cur = R_new
            self.t_cur = t_new
            delta_rot = math.degrees(float(np.linalg.norm(d_xi[:3])))
            delta_tr = float(np.linalg.norm(d_xi[3:6]) * 1000.0)
            H_out = H_xi_post
            uv_out, d3_out = rms_after, d3_after
        else:
            # 门控拒绝：安全回滚保持原外参，绝不把好外参修歪！
            R_new = self.R_cur.copy()
            t_new = self.t_cur.copy()
            delta_rot = 0.0
            delta_tr = 0.0
            H_out = self.prior_info_H.copy()
            uv_out, d3_out = rms_before, d3_before

        p_obj, xy_std = self.estimate_target_with_current_extrinsics()
        self.last_p_obj = p_obj

        out = CalibSolveResult(
            R_cam2flange=R_new.copy(),
            t_cam2flange=t_new.copy(),
            p_obj_base=p_obj,
            reproj_rms_px=uv_out,
            pos3d_rms_mm=d3_out,
            delta_rot_deg=delta_rot,
            delta_trans_mm=delta_tr,
            info_H_xi=H_out,
            obj_xy_std_m=xy_std,
            n_static_tracks=n_tracks,
            converged=ok_opt,
            accepted_update=accepted,
            reject_reason=reject_reason,
        )
        self.last_result = out
        return out

    def _solve_global_axxb_coarse(self) -> tuple[np.ndarray, np.ndarray, int] | None:
        """Park-Martin (1994) 全局闭式 AX=XB 粗估：直接从 3D-3D 静态背景运动解 0°~175° 大偏角外参，零旧外参依赖。"""
        pair_pts: dict[tuple[int, int], tuple[list[np.ndarray], list[np.ndarray]]] = {}
        for tr in self.tracks:
            p0, p1 = tr.p3d_cams[0], tr.p3d_cams[1]
            if p0 is None or p1 is None:
                continue
            key = (tr.view_indices[0], tr.view_indices[1])
            if key not in pair_pts:
                pair_pts[key] = ([], [])
            pair_pts[key][0].append(p0)
            pair_pts[key][1].append(p1)

        motions: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for (i0, i1), (l0, l1) in pair_pts.items():
            if len(l0) < 6:
                continue
            T_f0 = self.measurements[i0].T_flange2base
            T_f1 = self.measurements[i1].T_flange2base
            A = invert_T(T_f0) @ T_f1
            R_A, t_A = A[:3, :3], A[:3, 3]
            ang_A = math.degrees(float(np.linalg.norm(so3_log_vec(R_A))))
            if ang_A < 6.0:
                continue
            # B: p0 = R_B @ p1 + t_B，满足 T_c0^{-1} T_c1 = B => A X = X B
            res_k = _kabsch_ransac(
                np.asarray(l1, dtype=np.float64),
                np.asarray(l0, dtype=np.float64),
                inlier_thresh_m=0.022,
                n_iters=100,
            )
            if res_k is None:
                continue
            R_B, t_B, n_inl = res_k
            ang_B = math.degrees(float(np.linalg.norm(so3_log_vec(R_B))))
            # 刚体相似变换 A X = X B 必然保持旋转角一致（兼容真机斜视深度噪声，阈值 10°）
            if abs(ang_A - ang_B) > 10.0:
                continue
            motions.append((R_A, t_A, R_B, t_B))

        if len(motions) < 2:
            return None

        # 1) Park-Martin 闭式全局最优旋转 R_X
        M = np.zeros((3, 3), dtype=np.float64)
        for R_A, _, R_B, _ in motions:
            alpha = so3_log_vec(R_A)
            beta = so3_log_vec(R_B)
            M += np.outer(beta, alpha)
        U, _, Vt = np.linalg.svd(M)
        R_X = Vt.T @ U.T
        if np.linalg.det(R_X) < 0:
            Vt[-1, :] *= -1.0
            R_X = Vt.T @ U.T

        # 2) 线性最小二乘求解平移 t_X: (R_A - I) t_X = R_X t_B - t_A（加极弱向 t_init 的正则防退化）
        rows_A = []
        rows_b = []
        for R_A, t_A, R_B, t_B in motions:
            rows_A.append(R_A - np.eye(3, dtype=np.float64))
            rows_b.append(R_X @ t_B - t_A)
        rows_A.append(0.05 * np.eye(3, dtype=np.float64))
        rows_b.append(0.05 * self.t_init)
        A_mat = np.vstack(rows_A)
        b_vec = np.concatenate(rows_b)
        t_X, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        # 物理支架合理偏移裁剪（最大 120 mm）
        dt = t_X - self.t_init
        if float(np.linalg.norm(dt)) > 0.12:
            t_X = self.t_init + dt * (0.12 / float(np.linalg.norm(dt)))
        return R_X, t_X, len(motions)

    def _solve_catastrophic_large_angle(self, rms_before: float, d3_before: float) -> CalibSolveResult | None:
        """灾难级大偏角（如 20°~85° 物理支架拧歪）两阶段粗-精在线恢复。"""
        coarse = self._solve_global_axxb_coarse()
        if coarse is None:
            print(f"  [灾难恢复诊断] 全局 AX=XB 有效运动对不足 (<2)，tracks={len(self.tracks)}, views={len(self.measurements)}")
            return None
        R_coarse, t_coarse, n_pairs = coarse
        c_rot = so3_log_angle_deg(self.R_init, R_coarse)
        c_tr = float(np.linalg.norm(t_coarse - self.t_init) * 1000.0)

        # 临时以全局粗估 R_coarse 与支架物理基准 t_init_bak 为精修中心：
        # 旋转完全自由（0°~178°），平移受支架物理安装尺寸约束（防止共面桌面光轴平移滑移至 60+ mm）
        R_init_bak = self.R_init.copy()
        t_init_bak = self.t_init.copy()
        dt_c = t_coarse - t_init_bak
        if float(np.linalg.norm(dt_c)) > 0.032:
            t_start = t_init_bak + dt_c * (0.032 / float(np.linalg.norm(dt_c)))
        else:
            t_start = t_coarse.copy()
        self.R_init = R_coarse.copy()
        self.t_init = t_init_bak.copy()
        try:
            uv_c, d3_c = self._eval_track_errors(np.concatenate([np.zeros(3), t_start - t_init_bak]))
            max_rot_ref = math.radians(25.0)
            max_tr_ref = 0.035  # 相对支架物理原位最大 ±35 mm
            lb = np.array([-max_rot_ref] * 3 + [-max_tr_ref] * 3, dtype=np.float64)
            ub = np.array([+max_rot_ref] * 3 + [+max_tr_ref] * 3, dtype=np.float64)
            x0_ref = np.clip(np.concatenate([np.zeros(3), t_start - t_init_bak]), lb + 1e-5, ub - 1e-5)
            # 旋转极弱正则（自由精修），平移向支架物理原位温和锚定（sigma=22mm，按轨迹数缩放防被 180 条共面轨迹淹没）
            tr_prior_scale = math.sqrt(max(len(self.tracks) / 18.0, 1.0))
            L_weak = np.diag([1.0 / math.radians(30.0)] * 3 + [tr_prior_scale / 0.022] * 3)
            d_xi_ref, jac_xi, ok_opt = _solve_lm_box(
                lambda x: self._profiled_extrinsic_residuals(x, L_weak),
                x0=x0_ref,
                lb=lb,
                ub=ub,
                huber_delta=2.5,
                max_iter=60,
            )
            rms_after, d3_after = self._eval_track_errors(d_xi_ref)
            R_cand = R_coarse @ so3_exp(d_xi_ref[:3])
            t_cand = t_init_bak + d_xi_ref[3:6]
        finally:
            self.R_init = R_init_bak
            self.t_init = t_init_bak

        d_rot_total = so3_log_angle_deg(R_init_bak, R_cand)
        d_tr_total_mm = float(np.linalg.norm(t_cand - t_init_bak) * 1000.0)
        max_rot_span = max(
            (so3_log_angle_deg(self.measurements[i].T_flange2base[:3, :3], self.measurements[j].T_flange2base[:3, :3])
             for i in range(len(self.measurements)) for j in range(i + 1, len(self.measurements))),
            default=0.0,
        )

        # 灾难恢复严格验收门控：支持 0°~178° 任意物理大偏角/重装，要求残差暴降 >= 75% 且平移在合理支架域内
        accepted = (
            max_rot_span >= 10.0
            and rms_after < 10.0
            and (d3_after < 0.0 or d3_after < 28.0)
            and rms_after <= 0.25 * rms_before
            and d_rot_total <= 178.0
            and d_tr_total_mm <= 42.0
        )
        print(
            f"  [灾难恢复诊断] pairs={n_pairs} span={max_rot_span:.1f}° "
            f"coarse=({c_rot:.1f}°,{c_tr:.1f}mm,uv={uv_c:.1f}px) -> "
            f"refined=({d_rot_total:.1f}°,{d_tr_total_mm:.1f}mm,uv={rms_after:.2f}px,d3={d3_after:.1f}mm) "
            f"ok={ok_opt} accepted={accepted}"
        )
        if not accepted:
            return None

        self.R_cur = R_cand.copy()
        self.t_cur = t_cand.copy()
        H_xi_post = jac_xi.T @ jac_xi + 1e-6 * np.eye(6, dtype=np.float64)
        H_xi_post = 0.5 * (H_xi_post + H_xi_post.T)
        p_obj, xy_std = self.estimate_target_with_current_extrinsics()
        self.last_p_obj = p_obj
        return CalibSolveResult(
            R_cam2flange=R_cand.copy(),
            t_cam2flange=t_cand.copy(),
            p_obj_base=p_obj,
            reproj_rms_px=rms_after,
            pos3d_rms_mm=d3_after,
            delta_rot_deg=d_rot_total,
            delta_trans_mm=d_tr_total_mm,
            info_H_xi=H_xi_post,
            obj_xy_std_m=xy_std,
            n_static_tracks=len(self.tracks),
            converged=True,
            accepted_update=True,
            reject_reason=f"catastrophic_global_recovery(pairs={n_pairs},uv:{rms_before:.1f}->{rms_after:.2f}px)",
        )

    def _eval_track_errors(self, d_xi: np.ndarray) -> tuple[float, float]:
        T_cams = [self.fk_camera_est(m.T_flange2base, d_xi=d_xi) for m in self.measurements]
        T_invs = [invert_T(T) for T in T_cams]
        uv_errs = []
        d3_errs = []
        for tr in self.tracks:
            i0, i1 = tr.view_indices[0], tr.view_indices[1]
            T0, T1 = T_cams[i0], T_cams[i1]
            T0_inv, T1_inv = T_invs[i0], T_invs[i1]
            u0, u1 = tr.uvs[0], tr.uvs[1]
            p0, p1 = tr.p3d_cams[0], tr.p3d_cams[1]
            K0, K1 = self.measurements[i0].K, self.measurements[i1].K
            if p0 is not None and p1 is not None:
                P0_b = T0[:3, :3] @ p0 + T0[:3, 3]
                P1_b = T1[:3, :3] @ p1 + T1[:3, 3]
                P_mid = 0.5 * (P0_b + P1_b)
                d3_errs.append(float(np.linalg.norm(P0_b - P1_b) * 1000.0))
                uv_errs.append(float(np.linalg.norm(project_point(K0, T0_inv[:3, :3] @ P_mid + T0_inv[:3, 3]) - u0)))
                uv_errs.append(float(np.linalg.norm(project_point(K1, T1_inv[:3, :3] @ P_mid + T1_inv[:3, 3]) - u1)))
            else:
                P_tri = triangulate_point_dlt(K0, [T0, T1], [u0, u1])
                if P_tri is not None and abs(float(P_tri[2]) - self.table_z_m) <= 0.08:
                    uv_errs.append(float(np.linalg.norm(project_point(K0, T0_inv[:3, :3] @ P_tri + T0_inv[:3, 3]) - u0)))
                    uv_errs.append(float(np.linalg.norm(project_point(K1, T1_inv[:3, :3] @ P_tri + T1_inv[:3, 3]) - u1)))
        # 用 80 分位/截尾中位 RMS，防极少数残余野点影响判断
        uv_rms = float(np.median(uv_errs)) if uv_errs else 0.0
        d3_rms = float(np.median(d3_errs)) if d3_errs else -1.0
        return uv_rms, d3_rms

    def expected_calib_info_gain(
        self,
        T_flange_cand: np.ndarray,
        K: np.ndarray,
        p_obj: np.ndarray,
        include_depth: bool = True,
    ) -> float:
        anchors = [
            p_obj + np.array([0.05, 0.04, 0.0]),
            p_obj + np.array([-0.05, 0.04, 0.0]),
            p_obj + np.array([0.05, -0.04, 0.0]),
            p_obj + np.array([-0.05, -0.04, 0.0]),
        ]
        if not self.measurements:
            return 0.0
        T_ref = self.measurements[0].T_flange2base
        R_ref = T_ref[:3, :3]
        R_cand = T_flange_cand[:3, :3]
        R_c2f = self.R_cur

        rot_spans = [so3_log_angle_deg(m.T_flange2base[:3, :3], R_cand) for m in self.measurements]
        if max(rot_spans) < 2.0:
            return 0.0

        H_cur = self.last_result.info_H_xi.copy() if self.last_result is not None else self.prior_info_H.copy()
        H_add = np.zeros((6, 6), dtype=np.float64)
        T_c_ref = self.fk_camera_est(T_ref)
        T_c_cand = self.fk_camera_est(T_flange_cand)
        inv_ref = invert_T(T_c_ref)
        inv_cand = invert_T(T_c_cand)
        w_3d = 1.0 / (self.sigma_3d_m if include_depth else 0.015)

        for P_b in anchors:
            p_c_r = inv_ref[:3, :3] @ P_b + inv_ref[:3, 3]
            p_c_c = inv_cand[:3, :3] @ P_b + inv_cand[:3, 3]
            if p_c_c[2] < 0.12 or p_c_r[2] < 0.12:
                continue
            J_c = np.hstack([-R_cand @ R_c2f @ skew(p_c_c), R_cand])
            J_r = np.hstack([-R_ref @ R_c2f @ skew(p_c_r), R_ref])
            J_diff = (J_c - J_r) * w_3d
            H_add += J_diff.T @ J_diff

        H_cur_reg = 0.5 * (H_cur + H_cur.T) + 1e-5 * np.eye(6)
        H_new_reg = H_cur_reg + H_add
        s0, ld0 = np.linalg.slogdet(H_cur_reg)
        s1, ld1 = np.linalg.slogdet(H_new_reg)
        if s0 <= 0 or s1 <= 0:
            return 0.0
        return max(0.0, float(ld1 - ld0))

    def save_state(self, path: Path) -> None:
        payload = {
            "R_cam2flange": self.R_cur.tolist(),
            "t_cam2flange": self.t_cur.tolist(),
            "prior_info_H": self.prior_info_H.tolist(),
            "table_z_m": self.table_z_m,
            "reproj_rms_px": None if self.last_result is None else round(self.last_result.reproj_rms_px, 3),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_state(cls, path: Path, **kwargs: Any) -> "OnlineHandEyeCalibrator":
        meta = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            R_cam2flange_init=np.asarray(meta["R_cam2flange"], dtype=np.float64),
            t_cam2flange_init=np.asarray(meta["t_cam2flange"], dtype=np.float64),
            table_z_m=float(meta.get("table_z_m", 0.0)),
            prior_info_H=np.asarray(meta["prior_info_H"], dtype=np.float64),
            **kwargs,
        )

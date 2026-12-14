#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预留插槽 A（切入点二）：单臂眼在手悬停 RGB 自参考相对误差闭环拉中（SelfRefRSEEstimator）。

核心原理：
  1. 在目标正上方悬停高度（默认 +80 mm，指尖离物体清晰无遮挡、分辨率 ~3.5 px/mm）仅使用 RGB 图像，
     完全不依赖易受白桌反光/近距盲区影响的深度图；
  2. 将画面中小黄鸭质心 (u_obj, v_obj) 与“夹爪两指中心在该悬停高度的参考像素 (u_ref, v_ref)”做差，
     经法兰平面局部图像雅可比逆矩阵 J_inv 换算为基座平面微调量 (dx_base, dy_base)；
  3. 通过 1~3 步安全限幅闭环微移，直接消除手眼标定残差、DH 运动学漂移与装配偏心，
     使夹爪中心精确收敛至目标正上方（误差 < 1.8 mm）后再竖直下降合爪。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .kinematics import TOOL_GRIP_M, build_vertical_flange_R, fk_flange
from .segmenter import TargetSegmenter


@dataclass
class HoverRSECalibration:
    """悬停 RGB 自参考标定参数（支持实测自标定 JSON，也支持由手眼外参解析推导默认初值）。"""

    hover_z_m: float
    uv_ref: np.ndarray           # (2,) 夹爪中心在该悬停高度对应的 RGB 参考像素 [u, v]
    J_flange_px_per_m: np.ndarray  # (2, 2) 法兰局部水平位移 (m) -> 像素变化 [du, dv] 的雅可比
    calibrated_measured: bool = False
    source: str = "analytic_handeye"

    @property
    def J_inv_m_per_px(self) -> np.ndarray:
        return np.linalg.inv(self.J_flange_px_per_m)

    @classmethod
    def from_handeye(
        cls,
        R_cam2flange: np.ndarray,
        t_cam2flange: np.ndarray,
        K: np.ndarray,
        hover_z_m: float = 0.080,
        tool_grip_m: float = TOOL_GRIP_M,
    ) -> "HoverRSECalibration":
        """由手眼外参与相机内参解析计算该悬停高度下的参考像素与法兰平面雅可比。"""
        R = np.asarray(R_cam2flange, dtype=np.float64).reshape(3, 3)
        t = np.asarray(t_cam2flange, dtype=np.float64).reshape(3)
        K = np.asarray(K, dtype=np.float64).reshape(3, 3)

        def proj(p_f: np.ndarray) -> np.ndarray:
            p_c = R.T @ (p_f - t)
            if p_c[2] <= 1e-4:
                raise ValueError(f"悬停点位于相机后方: p_c={p_c}")
            uv = K @ (p_c / p_c[2])
            return uv[:2]

        p0 = np.array([0.0, 0.0, tool_grip_m + hover_z_m], dtype=np.float64)
        uv0 = proj(p0)
        eps = 0.001  # 1 mm 有限差分
        duv_dx = (proj(p0 + np.array([eps, 0.0, 0.0])) - uv0) / eps
        duv_dy = (proj(p0 + np.array([0.0, eps, 0.0])) - uv0) / eps
        J = np.column_stack([duv_dx, duv_dy])  # (2, 2) px / m
        return cls(
            hover_z_m=float(hover_z_m),
            uv_ref=uv0,
            J_flange_px_per_m=J,
            calibrated_measured=False,
            source="analytic_handeye",
        )

    @classmethod
    def load_json(cls, path: Path) -> "HoverRSECalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            hover_z_m=float(data["hover_z_m"]),
            uv_ref=np.asarray(data["uv_ref_px"], dtype=np.float64).reshape(2),
            J_flange_px_per_m=np.asarray(data["J_flange_px_per_m"], dtype=np.float64).reshape(2, 2),
            calibrated_measured=bool(data.get("calibrated_measured", True)),
            source=str(path),
        )

    def save_json(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "hover_z_m": round(float(self.hover_z_m), 5),
            "uv_ref_px": [round(float(self.uv_ref[0]), 2), round(float(self.uv_ref[1]), 2)],
            "J_flange_px_per_m": np.round(self.J_flange_px_per_m, 3).tolist(),
            "calibrated_measured": bool(self.calibrated_measured),
            "source": self.source,
        }
        if extra:
            payload.update(extra)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass
class RSEDetection:
    valid: bool
    uv: np.ndarray | None = None          # (2,) 检测到的目标 RGB 质心 [u, v]
    area_px: int = 0
    anisotropy: float = 1.0               # 长短轴特征值比（区分圆对称与细长物体）
    touching_border: bool = False
    reason: str = "ok"


@dataclass
class RSEStepResult:
    valid: bool
    converged: bool
    uv_det: np.ndarray | None
    uv_ref: np.ndarray
    err_px: float
    err_mm: float
    delta_base_xy_m: np.ndarray           # (2,) 建议机械臂末端在基座 XY 平面移动量（米）
    anisotropy: float = 1.0
    reason: str = "ok"


class SelfRefRSEEstimator:
    """悬停 RGB 自参考相对误差闭环修正器（插槽 A 正式实现）。"""

    def __init__(
        self,
        rse_calib: HoverRSECalibration,
        hsv_lo: tuple[int, int, int] = (14, 70, 50),
        hsv_hi: tuple[int, int, int] = (42, 255, 255),
        min_area_px: int = 260,
        pos_tol_mm: float = 1.8,
        px_tol: float = 6.0,
        gain: float = 0.85,
        max_step_m: float = 0.025,
        max_search_radius_px: float = 175.0,
        segmenter: TargetSegmenter | None = None,
        target_prompt: str = "",
    ) -> None:
        self.calib = rse_calib
        self.hsv_lo = np.array(hsv_lo, dtype=np.uint8)
        self.hsv_hi = np.array(hsv_hi, dtype=np.uint8)
        self.min_area_px = int(min_area_px)
        self.pos_tol_mm = float(pos_tol_mm)
        self.px_tol = float(px_tol)
        self.gain = float(gain)
        self.max_step_m = float(max_step_m)
        self.max_search_radius_px = float(max_search_radius_px)
        self.segmenter = segmenter
        self.target_prompt = str(target_prompt or "")

    def _get_mask(self, bgr: np.ndarray, uv_prior: np.ndarray | None = None) -> np.ndarray:
        """获取目标掩码：若注入统一 TargetSegmenter 则使用开放词汇/多物体分割，否则沿用默认 HSV。"""
        if self.segmenter is not None:
            return self.segmenter.segment(bgr, prompt=self.target_prompt, uv_prior=uv_prior)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lo, self.hsv_hi)
        k3 = np.ones((3, 3), np.uint8)
        k5 = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
        return mask

    def detect_target_rgb(
        self,
        bgr: np.ndarray,
        uv_prior: np.ndarray | None = None,
        max_radius_px: float | None = None,
    ) -> RSEDetection:
        """纯 RGB 目标质心提取：按先验像素就近锁定，支持任意物体分割器并忽略边缘杂物。"""
        h, w = bgr.shape[:2]
        prior = self.calib.uv_ref if uv_prior is None else np.asarray(uv_prior, dtype=np.float64).reshape(2)
        mask = self._get_mask(bgr, uv_prior=prior)

        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if n_lbl <= 1:
            return RSEDetection(valid=False, reason="no_target_mask")

        rad_lim = self.max_search_radius_px if max_radius_px is None else float(max_radius_px)

        best_idx = -1
        best_dist = float("inf")
        for idx in range(1, n_lbl):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < self.min_area_px:
                continue
            cx, cy = float(centroids[idx, 0]), float(centroids[idx, 1])
            # 排除底部紧贴底边 < 15px 的边缘杂物
            if cy > h - 15:
                continue
            d = float(math.hypot(cx - prior[0], cy - prior[1]))
            if d <= rad_lim and d < best_dist:
                best_dist = d
                best_idx = idx

        if best_idx < 0:
            return RSEDetection(valid=False, reason=f"no_target_within_{int(rad_lim)}px")

        comp = (labels == best_idx).astype(np.uint8)
        ys, xs = np.where(comp > 0)
        area = int(len(xs))
        uv = np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64)

        # 检查是否贴边截断（visual-servoing 协议要求贴边绝不盲目外推）
        x0 = int(stats[best_idx, cv2.CC_STAT_LEFT])
        y0 = int(stats[best_idx, cv2.CC_STAT_TOP])
        bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        border_hit = (x0 <= 4) or (y0 <= 4) or (x0 + bw >= w - 4) or (y0 + bh >= h - 4)

        # 计算像素轮廓长短轴各向异性比
        aniso = 1.0
        if area >= 30:
            pts = np.column_stack([xs - uv[0], ys - uv[1]])
            cov = (pts.T @ pts) / max(area, 1)
            eigvals = np.linalg.eigvalsh(cov)
            if eigvals[0] > 1e-6:
                aniso = float(math.sqrt(eigvals[1] / eigvals[0]))

        # 紧凑物体贴边截断时不盲目外推；细长管状物（aniso >= 2.2，如 135mm 塑料管）允许跨边继续拉中与 PCA 定向
        if border_hit and aniso < 2.2:
            return RSEDetection(
                valid=False, uv=uv, area_px=area, anisotropy=aniso,
                touching_border=True, reason="target_touching_border",
            )
        return RSEDetection(valid=True, uv=uv, area_px=area, anisotropy=aniso, reason="ok")

    def compute_step(
        self,
        bgr: np.ndarray,
        R_flange: np.ndarray,
        uv_prior: np.ndarray | None = None,
    ) -> RSEStepResult:
        """由单帧悬停 RGB 与实测法兰姿态 R_flange 计算基座平面修正位移 (dx, dy)。"""
        det = self.detect_target_rgb(bgr, uv_prior=uv_prior)
        if not det.valid or det.uv is None:
            return RSEStepResult(
                valid=False,
                converged=False,
                uv_det=det.uv,
                uv_ref=self.calib.uv_ref.copy(),
                err_px=float("inf"),
                err_mm=float("inf"),
                delta_base_xy_m=np.zeros(2, dtype=np.float64),
                anisotropy=det.anisotropy,
                reason=det.reason,
            )

        duv = det.uv - self.calib.uv_ref
        err_px = float(np.linalg.norm(duv))
        # 物体相对夹爪中心在法兰局部平面内的位置 [fx, fy] (m)
        df_xy = self.calib.J_inv_m_per_px @ duv
        err_mm = float(np.linalg.norm(df_xy) * 1000.0)

        converged = (err_mm <= self.pos_tol_mm) or (err_px <= self.px_tol)
        if converged:
            return RSEStepResult(
                valid=True,
                converged=True,
                uv_det=det.uv,
                uv_ref=self.calib.uv_ref.copy(),
                err_px=err_px,
                err_mm=err_mm,
                delta_base_xy_m=np.zeros(2, dtype=np.float64),
                anisotropy=det.anisotropy,
                reason="converged",
            )

        # 阻尼步长 + 单步硬限幅（安全防过冲）
        step_f_xy = self.gain * df_xy
        step_norm = float(np.linalg.norm(step_f_xy))
        if step_norm > self.max_step_m:
            step_f_xy = step_f_xy * (self.max_step_m / step_norm)

        # 变换到基座水平面（当法兰竖直向下时，法兰 XY 平面严格平行于基座 XY 平面）
        step_base_3 = np.asarray(R_flange, dtype=np.float64) @ np.array([step_f_xy[0], step_f_xy[1], 0.0])
        return RSEStepResult(
            valid=True,
            converged=False,
            uv_det=det.uv,
            uv_ref=self.calib.uv_ref.copy(),
            err_px=err_px,
            err_mm=err_mm,
            delta_base_xy_m=step_base_3[:2].copy(),
            anisotropy=det.anisotropy,
            reason="step",
        )

    def estimate_open_yaw_from_rgb(
        self,
        bgr: np.ndarray,
        R_flange: np.ndarray,
        uv_prior: np.ndarray | None = None,
        min_anisotropy: float = 1.15,
    ) -> tuple[float | None, float]:
        """纯 RGB 悬停俯拍 2D 掩码 PCA 偏航估计（完全免深度图！）。

        通过局部图像雅可比逆矩阵 J_inv 将像素长轴向量映射回法兰 XY 平面，再转到基座平面并旋转 90°，
        直接输出垂直于物体长轴的最优夹爪开合角 open_yaw_rad。
        """
        h, w = bgr.shape[:2]
        prior = self.calib.uv_ref if uv_prior is None else np.asarray(uv_prior, dtype=np.float64).reshape(2)
        mask = self._get_mask(bgr, uv_prior=prior)

        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if n_lbl <= 1:
            return None, 1.0
        best_idx = -1
        best_d = float("inf")
        for idx in range(1, n_lbl):
            if int(stats[idx, cv2.CC_STAT_AREA]) < self.min_area_px:
                continue
            cx, cy = float(centroids[idx, 0]), float(centroids[idx, 1])
            if cy > h - 15:
                continue
            d = math.hypot(cx - prior[0], cy - prior[1])
            if d <= self.max_search_radius_px and d < best_d:
                best_d = d
                best_idx = idx
        if best_idx < 0:
            return None, 1.0

        ys, xs = np.where(labels == best_idx)
        if len(xs) < 40:
            return None, 1.0
        pts = np.column_stack([xs - float(np.mean(xs)), ys - float(np.mean(ys))])
        cov = (pts.T @ pts) / max(len(xs), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        if eigvals[0] <= 1e-6:
            return None, 1.0
        aniso = float(math.sqrt(eigvals[1] / eigvals[0]))
        if aniso < min_anisotropy:
            return None, aniso

        # 像素长轴单位向量 -> 经 J_inv 映射回法兰 XY 平面 -> 经 R_flange 映射回基座 XY 平面
        v_long_px = eigvecs[:, 1]
        v_long_flange = self.calib.J_inv_m_per_px @ v_long_px
        v_long_base = np.asarray(R_flange, dtype=np.float64) @ np.array([v_long_flange[0], v_long_flange[1], 0.0])
        if float(np.linalg.norm(v_long_base[:2])) < 1e-9:
            return None, aniso
        long_yaw = math.atan2(float(v_long_base[1]), float(v_long_base[0]))
        # 夹爪开合方向垂直于长轴
        open_yaw = long_yaw + 0.5 * math.pi
        return float(open_yaw), aniso

    @staticmethod
    def draw_overlay(bgr: np.ndarray, step: RSEStepResult, tag: str = "") -> np.ndarray:
        """在悬停 RGB 上绘制绿色夹爪中心十字 + 红色目标中心 + 偏差数值，便于肉眼验收。"""
        vis = bgr.copy()
        ur, vr = int(round(step.uv_ref[0])), int(round(step.uv_ref[1]))
        # 绿色十字 = 夹爪两指合拢中心参考点
        cv2.drawMarker(vis, (ur, vr), (0, 255, 0), cv2.MARKER_CROSS, 26, 2)
        cv2.circle(vis, (ur, vr), 12, (0, 255, 0), 1)
        if step.uv_det is not None:
            ud, vd = int(round(step.uv_det[0])), int(round(step.uv_det[1]))
            cv2.circle(vis, (ud, vd), 6, (0, 0, 255), -1)
            cv2.arrowedLine(vis, (ur, vr), (ud, vd), (0, 255, 255), 2, tipLength=0.25)
        status = "OK" if step.converged else step.reason
        txt = f"{tag} err={step.err_mm:.1f}mm ({step.err_px:.1f}px) [{status}]"
        cv2.putText(vis, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)
        cv2.putText(vis, "GREEN+=GripperCenter  RED=Target", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 1)
        return vis

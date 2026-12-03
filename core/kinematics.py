#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Piper 6-DoF 运动学核心（真机 piper_arm.py 同源 DH + 解析 IK + 安全限位）。"""
from __future__ import annotations

import math
import numpy as np

# 真机 SDK DH 参数（支持 dh_is_offset=0 与 dh_is_offset=1；默认 1 保持仿真向后兼容，真机自动切到与固件误差 0.004mm 的 DH0）
D1 = 0.123
A2 = 0.28503
U, V = -0.02198, 0.25075
LW = math.hypot(abs(U), V)
D6 = 0.091

_DH_IS_OFFSET = 1
OFF2 = math.radians(172.22)
OFF3 = math.radians(102.78)

_ALPHA = np.radians([0.0, -90.0, 0.0, 90.0, -90.0, 90.0])
_A = np.array([0.0, 0.0, 0.28503, -0.02198, 0.0, 0.0])
_D = np.array([0.123, 0.0, 0.0, 250.75 / 1000.0, 0.0, 0.091])
_TH_OFF = np.radians([0.0, -172.22, -102.78, 0.0, 0.0, 0.0])


def set_dh_offset(dh_is_offset: int) -> None:
    """切换 Piper DH 零位偏置约定：0 -> (174.22°, 100.78°) 匹配真机固件；1 -> (172.22°, 102.78°) 兼容旧标定/仿真。"""
    global _DH_IS_OFFSET, OFF2, OFF3, _TH_OFF
    val = int(dh_is_offset)
    if val not in (0, 1):
        raise ValueError(f"dh_is_offset 仅支持 0 或 1，收到 {dh_is_offset}")
    _DH_IS_OFFSET = val
    if val == 0:
        OFF2 = math.radians(174.22)
        OFF3 = math.radians(100.78)
        _TH_OFF = np.radians([0.0, -174.22, -100.78, 0.0, 0.0, 0.0])
    else:
        OFF2 = math.radians(172.22)
        OFF3 = math.radians(102.78)
        _TH_OFF = np.radians([0.0, -172.22, -102.78, 0.0, 0.0, 0.0])


def get_dh_offset() -> int:
    return _DH_IS_OFFSET

# 真机 ∩ 仿真 严格限位（度）
STRICT_LIMITS_DEG: tuple[tuple[float, float], ...] = (
    (-150.0, 150.0),   # j1
    (0.0, 180.0),      # j2
    (-154.5, 0.0),     # j3
    (-100.0, 100.0),   # j4
    (-67.0, 67.0),     # j5（固件硬限 ±70°，规划留 3° 余量）
    (-120.0, 120.0),   # j6
)

# 夹爪几何（相对法兰 +Z，米）
TOOL_GRIP_M = 0.084     # 法兰 -> 指腹夹持中心
TOOL_TIP_M = 0.130      # 法兰 -> 指尖最低端
ZERO_Q_DEG = np.zeros(6, dtype=float)
PICK_HOME_Q_DEG = np.array([-2.0, 20.0, -20.0, 0.0, 20.0, -2.0], dtype=float)


def _dh_T(alpha: float, a: float, theta: float, d: float) -> np.ndarray:
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = math.cos(theta), math.sin(theta)
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -sa * d],
        [st * sa, ct * sa, ca, ca * d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def fk_flange(q_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    th = np.radians(np.asarray(q_deg, float)) + _TH_OFF
    T = np.eye(4)
    for i in range(6):
        T = T @ _dh_T(_ALPHA[i], _A[i], th[i], _D[i])
    return T[:3, 3], T[:3, :3]


def fk_tip(q_deg: np.ndarray) -> np.ndarray:
    t, R = fk_flange(q_deg)
    return t + R @ np.array([0.0, 0.0, TOOL_TIP_M])


def wrap180(a: np.ndarray | float) -> np.ndarray:
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def ik_analytic_R(xyz_m: np.ndarray, R6: np.ndarray) -> list[np.ndarray]:
    P = np.asarray(xyz_m, float)
    W = P - R6 @ np.array([0.0, 0.0, D6])
    w = W - np.array([0.0, 0.0, D1])
    D = math.hypot(w[0], w[1], w[2])
    sols: list[np.ndarray] = []
    if D > A2 + LW - 1e-5 or D < abs(A2 - LW) + 1e-5:
        return sols

    def rz(a: float) -> np.ndarray:
        ca, sa = math.cos(a), math.sin(a)
        return np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])

    Rxm90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    phi = math.atan2(w[1], w[0])
    r1z = w[2]
    for branch in (0, 1):
        q1 = phi + branch * math.pi
        r1x = math.cos(q1) * w[0] + math.sin(q1) * w[1]
        X2 = (D * D + A2 * A2 - LW * LW) / (2.0 * A2)
        Y2sq = max(0.0, D * D - X2 * X2)
        for sgn in (1.0, -1.0):
            Y2 = sgn * math.sqrt(Y2sq)
            c3 = (U * (X2 - A2) - V * Y2) / (LW * LW)
            s3v = (V * (X2 - A2) + U * Y2) / (LW * LW)
            th3 = math.atan2(s3v, c3)
            c2 = (X2 * r1x - Y2 * r1z) / (D * D)
            s2 = (-Y2 * r1x - X2 * r1z) / (D * D)
            th2 = math.atan2(s2, c2)
            q2, q3 = th2 + OFF2, th3 + OFF3
            R3 = rz(q1) @ Rxm90 @ rz(th2) @ rz(th3)
            M = R3.T @ R6
            c5 = float(np.clip(-M[1, 2], -1.0, 1.0))
            for flip in (1.0, -1.0):
                s5 = flip * math.sqrt(max(0.0, 1.0 - c5 * c5))
                if abs(s5) < 1e-6:
                    continue
                if flip > 0:
                    q4 = math.atan2(M[2, 2], M[0, 2])
                    q6 = math.atan2(-M[1, 1], M[1, 0])
                else:
                    q4 = math.atan2(-M[2, 2], -M[0, 2])
                    q6 = math.atan2(M[1, 1], -M[1, 0])
                q5 = math.atan2(s5, c5)
                sols.append(wrap180(np.degrees([q1, q2, q3, q4, q5, q6])))
    return sols


def _norm_to_limits(
    q: np.ndarray,
    q_seed: np.ndarray | None,
    limits_deg: tuple[tuple[float, float], ...],
) -> np.ndarray | None:
    lo = np.array([lim[0] for lim in limits_deg])
    hi = np.array([lim[1] for lim in limits_deg])
    out = np.asarray(q, float).copy()
    if q_seed is not None:
        out = np.asarray(q_seed, float) + wrap180(q - q_seed)
    for j in range(6):
        if lo[j] <= out[j] <= hi[j]:
            continue
        for k in (-1, 1):
            vv = out[j] + k * 360.0
            if lo[j] <= vv <= hi[j]:
                out[j] = vv
                break
        else:
            return None
    return out


def solve_flange_ik(
    xyz_m: np.ndarray,
    R_target: np.ndarray,
    q_seed: np.ndarray,
    j5_cap: float = 67.0,
) -> np.ndarray | None:
    """解析逆解 + 限位过滤（与真机 piper_arm.py 同源，无翻腕风险）。"""
    limits = list(STRICT_LIMITS_DEG)
    limits[4] = (-abs(j5_cap), abs(j5_cap))
    raw = ik_analytic_R(xyz_m, R_target)
    if not raw:
        return None
    cands = []
    for s in raw:
        qn = _norm_to_limits(s, q_seed, tuple(limits))
        if qn is not None:
            cands.append(qn)
    if not cands:
        return None
    cands.sort(key=lambda q: float(np.sum((q - q_seed) ** 2)))
    q = cands[0].copy()
    t_fk, R_fk = fk_flange(q)
    Re = R_target.T @ R_fk
    ang_deg = math.degrees(math.acos(float(np.clip((np.trace(Re) - 1.0) / 2.0, -1.0, 1.0))))
    if np.linalg.norm(t_fk - xyz_m) > 0.002 or ang_deg > 1.0:
        return None
    return q


def build_camera_R_cv(
    cam_pos: np.ndarray,
    target_pos: np.ndarray,
    roll_deg: float = 0.0,
) -> np.ndarray:
    """构造 OpenCV 相机旋转矩阵（+Z 指向目标，+Y 朝画面下方，+X 向右）。"""
    z_c = target_pos - cam_pos
    z_c = z_c / np.linalg.norm(z_c)
    radial = np.array([target_pos[0], target_pos[1], 0.0])
    rn = np.linalg.norm(radial)
    radial = radial / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])

    world_up = np.array([0.0, 0.0, 1.0])
    up_ref = radial if abs(np.dot(z_c, world_up)) > 0.92 else world_up

    y_c = -up_ref - np.dot(-up_ref, z_c) * z_c
    y_c = y_c / np.linalg.norm(y_c)
    x_c = np.cross(y_c, z_c)
    x_c = x_c / np.linalg.norm(x_c)
    R0 = np.column_stack([x_c, y_c, z_c])

    if abs(roll_deg) > 1e-6:
        cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
        return R0 @ Rz
    return R0


def build_vertical_flange_R(open_yaw_rad: float) -> np.ndarray:
    """构造法兰 +Z 竖直向下、且两指开合轴（法兰 +Y）对齐世界水平角 open_yaw_rad 的旋转矩阵。

    验证约定：
      piper.xml 中 link7/link8 沿 link6 局部 ±Y 滑动（joint7/8 相对 link6 绕 Z ±90° 后沿局部 Z 滑）。
      当 R_vert 默认 VERT_RPY=(179.9, 0, 179.9) ≈ diag(-1, 1, -1) 时，法兰 +Y 指向世界 +Y (open_yaw=pi/2)。
      令法兰 +Z = [0, 0, -1]，法兰 +Y = [cos(a), sin(a), 0]，则法兰 +X = Y × Z = [sin(a), -cos(a), 0]。
    """
    ca, sa = math.cos(open_yaw_rad), math.sin(open_yaw_rad)
    z_ax = np.array([0.0, 0.0, -1.0])
    y_ax = np.array([ca, sa, 0.0])
    x_ax = np.cross(y_ax, z_ax)
    return np.column_stack([x_ax, y_ax, z_ax])

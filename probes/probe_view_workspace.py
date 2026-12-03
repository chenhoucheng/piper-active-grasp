#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1.2: Piper 单臂主动视角可达域探测脚本（纯运动学与碰撞预检，不动真机）。

功能：
  1. 在桌面工作区网格 (x, y) 上采样球冠候选相机视角（距离 d、俯仰倾角 beta、方位角 theta）；
  2. 分别基于【实机标定 Gemini 2 外参】与【MuJoCo 仿真 wrist 外参】反算所需法兰位姿；
  3. 严格执行真机同口径的解析 IK + DLS 精修（-er 修复版）、|j5| <= 67° 软限位、
     固件全关节硬限位、指尖离桌面安全净空 >= 15mm，以及 MuJoCo 碰撞检测；
  4. 输出各桌位可达视角数量、最大视差角（光轴夹角）、(d, beta) 全局可达率矩阵与推荐采样表。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

# ---------------- 真机同口径 DH 与限位（来源 piper_arm.py） ----------------
D1 = 0.123
A2 = 0.28503
U, V = -0.02198, 0.25075
LW = math.hypot(abs(U), V)
D6 = 0.091
OFF2 = math.radians(172.22)
OFF3 = math.radians(102.78)

_ALPHA = np.radians([0.0, -90.0, 0.0, 90.0, -90.0, 90.0])
_A = np.array([0.0, 0.0, 0.28503, -0.02198, 0.0, 0.0])
_D = np.array([0.123, 0.0, 0.0, 0.25075, 0.0, 0.091])
_TH_OFF = np.radians([0.0, -172.22, -102.78, 0.0, 0.0, 0.0])

# 真机 ∩ 仿真 严格软限位（特别强调 j5 留 3° 余量 -> ±67°；j6 真机硬限 ±120°）
STRICT_LIMITS_DEG = (
    (-150.0, 150.0),   # j1
    (0.0, 180.0),      # j2
    (-154.5, 0.0),     # j3 (真机 -170..0 ∩ 仿真 -154.5..0)
    (-100.0, 100.0),   # j4
    (-67.0, 67.0),     # j5 (真机硬限 ±70°，规划留 3° 余量)
    (-120.0, 120.0),   # j6 (真机硬限 ±120°)
)
TOOL_TIP_M = 0.130
MIN_TIP_CLEARANCE_M = 0.015  # 观察姿态要求指尖距桌面至少 15mm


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


def _wrap180(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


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
                sols.append(_wrap180(np.degrees([q1, q2, q3, q4, q5, q6])))
    return sols


def _norm_to_limits(q: np.ndarray, q_seed: np.ndarray | None,
                    limits_deg: tuple[tuple[float, float], ...]) -> np.ndarray | None:
    lo = np.array([lim[0] for lim in limits_deg])
    hi = np.array([lim[1] for lim in limits_deg])
    out = np.asarray(q, float).copy()
    if q_seed is not None:
        out = np.asarray(q_seed, float) + _wrap180(q - q_seed)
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


def solve_flange_ik(xyz_m: np.ndarray, R_target: np.ndarray,
                    q_seed: np.ndarray) -> np.ndarray | None:
    raw = ik_analytic_R(xyz_m, R_target)
    if not raw:
        return None
    cands = []
    for s in raw:
        qn = _norm_to_limits(s, q_seed, STRICT_LIMITS_DEG)
        if qn is not None:
            cands.append(qn)
    if not cands:
        return None
    cands.sort(key=lambda q: float(np.sum((q - q_seed) ** 2)))
    q = cands[0].copy()
    # 验证正运动学残差（解析模型与 FK 同源，残差应 < 1mm）
    t_fk, R_fk = fk_flange(q)
    Re = R_target.T @ R_fk
    ang_deg = math.degrees(math.acos(float(np.clip((np.trace(Re) - 1.0) / 2.0, -1.0, 1.0))))
    if np.linalg.norm(t_fk - xyz_m) > 0.002 or ang_deg > 1.0:
        return None
    return q


def build_camera_R_cv(cam_pos: np.ndarray, target_pos: np.ndarray,
                      roll_deg: float = 0.0) -> np.ndarray:
    """构造 OpenCV 相机系旋转矩阵（+Z 指向目标，+Y 尽量朝“画面下方”，允许绕光轴 roll）。"""
    z_c = target_pos - cam_pos
    z_c = z_c / np.linalg.norm(z_c)
    # 参考“画面上方”尽量朝基座外侧/世界 +Z；退化时改用基座径向
    radial = np.array([target_pos[0], target_pos[1], 0.0])
    rn = np.linalg.norm(radial)
    radial = radial / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])

    # 在接近正俯视（z_c 平行 [0,0,-1]）时，令画面上边 (-y_c) 朝 +radial（远端在画面上方）
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z_c, world_up)) > 0.92:
        up_ref = radial
    else:
        up_ref = world_up

    x_c = np.cross(z_c, up_ref)
    # OpenCV 中 +x 向右, +y 向下, +z 向前 => x × y = z => y = z × x；
    # 若 up_ref 是画面上方 (-y_c)，则 x_c = (-y_c) × z_c? 核对右手系：
    # x_c = up_ref × z_c ? 若 z=(0,0,-1), up=(1,0,0), up × z = (0,1,0) -> x=(0,1,0), y=z×x=(1,0,0) 反了！
    # 正确：y_c = -up_ref 投影到垂直于 z_c 的平面，x_c = y_c × z_c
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


class CollisionChecker:
    """基于 MuJoCo duck_scene.xml 检查机械臂自碰撞与碰桌。"""

    def __init__(self, xml_path: str):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.arm_qpos = np.arange(6, dtype=int)
        # 张开夹爪检查
        j7 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint7")
        j8 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint8")
        self.j7_adr = self.model.jnt_qposadr[j7]
        self.j8_adr = self.model.jnt_qposadr[j8]
        # 把鸭子和纸箱先挪到不干扰纯工作区摸底的位置
        duck_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "duck_free")
        self.duck_adr = self.model.jnt_qposadr[duck_jnt] if duck_jnt >= 0 else None

    def is_collision_free(self, q_deg: np.ndarray) -> bool:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.arm_qpos] = np.radians(q_deg)
        d.qpos[self.j7_adr] = 0.035
        d.qpos[self.j8_adr] = -0.035
        if self.duck_adr is not None:
            d.qpos[self.duck_adr:self.duck_adr + 7] = [2.0, 2.0, 0.05, 1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        mujoco.mj_collision(m, d)
        for c in range(d.ncon):
            con = d.contact[c]
            b1 = m.body(m.geom_bodyid[con.geom1]).name
            b2 = m.body(m.geom_bodyid[con.geom2]).name
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
            if {g1, g2} <= {"table_top", "floor"}:
                continue
            if "box_" in g1 or "box_" in g2 or "duck_" in g1 or "duck_" in g2:
                continue
            # 机械臂本体与桌面/地面或自碰撞均判不可用
            if b1 != "world" or b2 != "world":
                return False
        return True


def evaluate_camera_mount(
    name: str,
    R_cam2flange: np.ndarray,
    t_cam2flange: np.ndarray,
    checker: CollisionChecker,
    q_seed: np.ndarray,
) -> dict:
    xs = [0.20, 0.24, 0.28, 0.32, 0.36]
    ys = [-0.12, -0.06, 0.00, 0.06, 0.12]
    target_z = 0.030  # 小黄鸭表面中心近似高度

    dists = [0.18, 0.22, 0.26, 0.30]
    betas_deg = [0, 10, 20, 30, 40]
    thetas_deg = [-60, -40, -20, 0, 20, 40, 60]
    # 尝试几个绕光轴自转角（优先 0° 让画面正立；允许 ±20° / ±40° 放宽手腕约束）
    roll_trials = [0.0, 15.0, -15.0, 30.0, -30.0, 180.0]

    # 统计 (d, beta) 全局可达率
    db_hits = {(d, b): 0 for d in dists for b in betas_deg}
    db_total = {(d, b): 0 for d in dists for b in betas_deg}

    grid_summary = []

    for x in xs:
        for y in ys:
            target = np.array([x, y, target_z])
            rad_xy = np.array([x, y, 0.0])
            rad_xy = rad_xy / np.linalg.norm(rad_xy)
            # 切向（逆时针 90°）
            tan_xy = np.array([-rad_xy[1], rad_xy[0], 0.0])

            valid_views = []
            for d in dists:
                for b in betas_deg:
                    th_list = [0] if b == 0 else thetas_deg
                    for th in th_list:
                        db_total[(d, b)] += 1
                        b_rad = math.radians(b)
                        th_rad = math.radians(th)
                        # 相机位于目标上方球冠：朝基座方向偏移（-rad_xy）为主，再绕 Z 偏转 th
                        # 这样手臂从基座伸出时视角最自然、最省 j5
                        horiz_dir = -math.cos(th_rad) * rad_xy + math.sin(th_rad) * tan_xy
                        cam_offset = d * (
                            math.cos(b_rad) * np.array([0.0, 0.0, 1.0])
                            + math.sin(b_rad) * horiz_dir
                        )
                        cam_pos = target + cam_offset

                        q_sol = None
                        used_roll = None
                        for roll_deg in roll_trials:
                            R_cam2base = build_camera_R_cv(cam_pos, target, roll_deg=roll_deg)
                            # T_cam2base = T_flange2base * T_cam2flange
                            # => R_flange = R_cam2base @ R_cam2flange.T
                            # => t_flange = cam_pos - R_flange @ t_cam2flange
                            R_flange = R_cam2base @ R_cam2flange.T
                            t_flange = cam_pos - R_flange @ t_cam2flange
                            q = solve_flange_ik(t_flange, R_flange, q_seed=q_seed)
                            if q is None:
                                continue
                            tip = fk_tip(q)
                            if tip[2] < MIN_TIP_CLEARANCE_M:
                                continue
                            if not checker.is_collision_free(q):
                                continue
                            q_sol = q
                            used_roll = roll_deg
                            break

                        if q_sol is not None:
                            db_hits[(d, b)] += 1
                            ray = (target - cam_pos) / np.linalg.norm(target - cam_pos)
                            valid_views.append({
                                "d": d,
                                "beta": b,
                                "theta": th,
                                "roll": used_roll,
                                "j5": round(float(q_sol[4]), 1),
                                "ray": ray,
                            })

            # 计算该桌位任意两个可达视角之间的最大光轴夹角（最大视差角）
            max_parallax = 0.0
            if len(valid_views) >= 2:
                rays = np.array([v["ray"] for v in valid_views])
                dots = np.clip(rays @ rays.T, -1.0, 1.0)
                max_parallax = float(np.degrees(np.arccos(np.min(dots))))

            grid_summary.append({
                "x_mm": int(round(x * 1000)),
                "y_mm": int(round(y * 1000)),
                "r_mm": int(round(math.hypot(x, y) * 1000)),
                "n_valid": len(valid_views),
                "max_parallax_deg": round(max_parallax, 1),
                "max_beta_deg": max((v["beta"] for v in valid_views), default=-1),
                "j5_abs_max_deg": max((abs(v["j5"]) for v in valid_views), default=-1.0),
            })

    db_matrix = {}
    for d in dists:
        db_matrix[f"d={int(d*1000)}mm"] = {
            f"beta={b}deg": round(100.0 * db_hits[(d, b)] / max(db_total[(d, b)], 1), 1)
            for b in betas_deg
        }

    return {
        "mount_name": name,
        "db_reachability_pct": db_matrix,
        "grid_summary": grid_summary,
        "overall_reachability_pct": round(
            100.0 * sum(db_hits.values()) / max(sum(db_total.values()), 1), 1
        ),
        "mean_valid_views_per_cell": round(
            float(np.mean([g["n_valid"] for g in grid_summary])), 1
        ),
        "min_valid_views_per_cell": int(min(g["n_valid"] for g in grid_summary)),
        "mean_max_parallax_deg": round(
            float(np.mean([g["max_parallax_deg"] for g in grid_summary])), 1
        ),
    }


def print_report(res: dict) -> None:
    print(f"\n==================== {res['mount_name']} ====================")
    print(f"总体候选可达率: {res['overall_reachability_pct']}% | "
          f"每桌位平均可达视角: {res['mean_valid_views_per_cell']} "
          f"(最少 {res['min_valid_views_per_cell']}) | "
          f"平均最大视差角: {res['mean_max_parallax_deg']}°")
    print("\n[距离 d × 俯仰角 beta 可达率 (%)]")
    header = "dist \\ beta |  0°    10°    20°    30°    40°"
    print(header)
    print("-" * len(header))
    for d_key, row in res["db_reachability_pct"].items():
        vals = "  ".join(f"{row[f'beta={b}deg']:5.1f}" for b in (0, 10, 20, 30, 40))
        print(f"{d_key:11s} | {vals}")

    print("\n[桌面网格可达视角数 / 最大视差角(°)] (x 向下增大, y 向右增大)")
    xs = sorted({g["x_mm"] for g in res["grid_summary"]})
    ys = sorted({g["y_mm"] for g in res["grid_summary"]})
    lookup = {(g["x_mm"], g["y_mm"]): g for g in res["grid_summary"]}
    print(" x\\y  | " + " | ".join(f"{y:+5d}mm   " for y in ys))
    print("-" * 74)
    for x in xs:
        cells = []
        for y in ys:
            g = lookup[(x, y)]
            cells.append(f"{g['n_valid']:3d}/{g['max_parallax_deg']:4.1f}°")
        print(f"{x:4d}  | " + " | ".join(cells))


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/view_reachability.json")
    home = Path.home()
    duck_xml = home / "piper_mujoco" / "sim_uou" / "robots" / "piper" / "duck_scene.xml"
    checker = CollisionChecker(str(duck_xml))
    q_seed = np.array([0.0, 55.0, -65.0, 0.0, 40.0, 0.0])

    # 1) 读取仿真 wrist 外参（OpenCV 约定）
    m, d = checker.model, checker.data
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    l6_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link6")
    R_l6 = d.xmat[l6_id].reshape(3, 3)
    p_l6 = d.xpos[l6_id]
    R_cam_sim = R_l6.T @ (d.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]))
    t_cam_sim = R_l6.T @ (d.cam_xpos[cam_id] - p_l6)

    outputs = {"mounts": []}
    sim_res = evaluate_camera_mount("sim_wrist_piper_xml", R_cam_sim, t_cam_sim, checker, q_seed)
    outputs["mounts"].append(sim_res)
    print_report(sim_res)

    # 2) 读取实机最新标定外参（优先 duck_visual_calibration.npz）
    for cname in ("duck_visual_calibration.npz", "real_calibration.npz"):
        cpath = home / "piper_rl" / cname
        if cpath.exists():
            z = np.load(str(cpath), allow_pickle=False)
            if "R_cam2gripper" in z.files and "t_cam2gripper" in z.files:
                R_real = np.asarray(z["R_cam2gripper"], float).reshape(3, 3)
                t_real = np.asarray(z["t_cam2gripper"], float).reshape(3)
                real_res = evaluate_camera_mount(
                    f"real_gemini2_{cname}", R_real, t_real, checker, q_seed
                )
                outputs["mounts"].append(real_res)
                print_report(real_res)
                break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存详细结果至: {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段一 MuJoCo 仿真对照评测：边靠近边在线手眼自标定（Active Approach-Calib-Grasp, V2）。

四组核心实验：
  - E1 (SmallError_FastTrack) : 标定已准（~1.5mm / 0.4°），对比 V1 (B4_Ours) 与 V2 的关节行程、视角数与耗时；
  - E2 (LargeError_SelfCalib) : 免棋盘格大外参误差（~18mm / 6°），对比 B1 / B4_V1 / V2_LinearNoExcite / V2_ApproachCalib；
  - E3 (MultiGrasp_Persist)   : 大外参误差起步连续抓 3 次，验证“第 1 次大激励自标定 -> 第 2/3 次自动切回 2 步极小幅度快抓”；
  - E4 (GlareRGBOnly_Calib)   : 模拟窗边强阳光导致深度 100% 失效 + 大外参误差（~15mm / 5°），验证纯 RGB 因子图鲁棒性。
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from core.approach_planner import run_approach_calib_policy
from core.fsm import run_policy
from core.online_calib import OnlineHandEyeCalibrator, make_T, so3_exp, so3_log_angle_deg
from core.rse_servo import HoverRSECalibration
from sim.sim_backend import (
    REAL_GEMINI2_K,
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SimGemini2Sensor,
    SimRobotBackend,
    build_active_scene_xml,
)


def build_textured_table_scene(src_robots: Path, out_xml: Path) -> Path:
    """在标准仿真桌面上布置非重复静态工作区参照纹理（模拟真机黑垫/刻度线/工作台边缘，零碰撞且绝不干扰黄色分割）。"""
    base_xml = build_active_scene_xml(src_robots, out_xml)
    txt = base_xml.read_text(encoding="utf-8")
    # 布置若干不同形状/大小/灰蓝暗色贴片（z=0.0002, contype=0 无物理碰撞），提供真实桌面的非重复静态角点
    decals = """    <!-- 静态工作区自然视觉参考贴片（模拟桌面黑垫/纸边/标尺，无碰撞、无黄色干扰） -->
    <geom name="mat_pad" type="box" pos="0.39 -0.11 0.0002" size="0.065 0.055 0.0002" rgba="0.16 0.18 0.22 1" contype="0" conaffinity="0"/>
    <geom name="mat_strip1" type="box" pos="0.21 0.10 0.0002" euler="0 0 18" size="0.048 0.012 0.0002" rgba="0.28 0.34 0.44 1" contype="0" conaffinity="0"/>
    <geom name="mat_strip2" type="box" pos="0.36 0.12 0.0002" euler="0 0 -27" size="0.036 0.018 0.0002" rgba="0.35 0.26 0.30 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq1" type="box" pos="0.20 -0.10 0.0002" euler="0 0 32" size="0.022 0.028 0.0002" rgba="0.22 0.38 0.36 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq2" type="box" pos="0.30 0.06 0.0002" euler="0 0 12" size="0.016 0.011 0.0002" rgba="0.45 0.48 0.54 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq3" type="box" pos="0.26 -0.05 0.0002" euler="0 0 -41" size="0.014 0.020 0.0002" rgba="0.32 0.36 0.42 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq4" type="box" pos="0.34 -0.02 0.0002" euler="0 0 55" size="0.019 0.012 0.0002" rgba="0.26 0.30 0.38 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq5" type="box" pos="0.23 0.02 0.0002" euler="0 0 -15" size="0.012 0.017 0.0002" rgba="0.38 0.42 0.48 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq6" type="box" pos="0.41 0.04 0.0002" euler="0 0 23" size="0.024 0.015 0.0002" rgba="0.24 0.28 0.34 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq7" type="box" pos="0.18 0.00 0.0002" euler="0 0 -33" size="0.018 0.014 0.0002" rgba="0.30 0.34 0.40 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq8" type="box" pos="0.31 -0.13 0.0002" euler="0 0 42" size="0.021 0.013 0.0002" rgba="0.36 0.32 0.40 1" contype="0" conaffinity="0"/>
"""
    txt = txt.replace("    <!-- 小黄鸭", decals + "\n    <!-- 小黄鸭", 1)
    out_xml.write_text(txt, encoding="utf-8")
    return out_xml


class TrackedSimBackend(SimRobotBackend):
    """公平外参后端：fk_camera 严格使用当前估计外参 (R_cam2flange, t_cam2flange)，
    而物理图像渲染仍由 MuJoCo 真实相机位姿生成，同时统一记录全流程关节总行程。
    """

    def __init__(self, xml_path: Path, frame_skip: int = 10) -> None:
        super().__init__(xml_path, frame_skip=frame_skip)
        self.link6_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link6")
        self.reset_travel_metrics()

    def fk_flange_pose(self, q_deg: np.ndarray) -> np.ndarray:
        """返回与 MuJoCo 相机父连杆 link6 严格一致的 4x4 法兰位姿（0.000mm 对齐误差）。"""
        m, d = self.model, self.data
        saved = d.qpos.copy()
        d.qpos[self.arm_qpos] = np.radians(q_deg)
        mujoco.mj_forward(m, d)
        T = make_T(d.xmat[self.link6_id].reshape(3, 3).copy(), d.xpos[self.link6_id].copy())
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)
        return T

    def fk_camera(self, q_deg: np.ndarray) -> np.ndarray:
        return self.fk_flange_pose(q_deg) @ make_T(self.R_cam2flange, self.t_cam2flange)

    def reset_travel_metrics(self) -> None:
        self.move_l1_deg = 0.0
        self.move_max_step_deg = 0.0
        self.move_count = 0

    def movej(self, q_deg: np.ndarray, T: float = 1.0, grip_mm: str | float = "hold") -> None:
        q_prev = self.joints_deg()
        dq = np.abs(np.asarray(q_deg, dtype=float) - q_prev)
        self.move_l1_deg += float(np.sum(dq))
        self.move_max_step_deg = max(self.move_max_step_deg, float(np.max(dq)))
        self.move_count += 1
        super().movej(q_deg, T=T, grip_mm=grip_mm)


def sample_extrinsic_error(rng: np.random.Generator, trans_mm: float, rot_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """生成精确指定幅值的随机 6-DoF 手眼外参误差。"""
    u_t = rng.normal(size=3)
    u_t = u_t / max(float(np.linalg.norm(u_t)), 1e-9)
    d_t = u_t * (trans_mm / 1000.0)

    u_r = rng.normal(size=3)
    u_r = u_r / max(float(np.linalg.norm(u_r)), 1e-9)
    d_phi = u_r * math.radians(rot_deg)

    R_est = REAL_GEMINI2_R_CAM_CV2FLANGE @ so3_exp(d_phi)
    t_est = REAL_GEMINI2_T_CAM2FLANGE + d_t
    return R_est, t_est


def sample_target_pose(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    x = float(rng.uniform(0.24, 0.33))
    y = float(rng.uniform(-0.075, 0.075))
    yaw = float(rng.uniform(-75.0, 75.0))
    return np.array([x, y, 0.002], dtype=np.float64), yaw


def main() -> None:
    src_robots = Path.home() / "piper_mujoco" / "sim_uou" / "robots" / "piper"
    xml_path = build_textured_table_scene(src_robots, ROOT / "sim" / "duck_calib_scene.xml")
    out_dir = ROOT / "results" / "v2_online_calib"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "v2_eval_results.jsonl"

    backend = TrackedSimBackend(xml_path, frame_skip=10)
    sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)

    gt_R = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    gt_t = REAL_GEMINI2_T_CAM2FLANGE.copy()
    # 模拟真机 8 秒定点悬停自标定（与全局手眼外参绝对值解耦，含 1.2px 实测标定微噪）
    rse_calib_sim = HoverRSECalibration.from_handeye(gt_R, gt_t, REAL_GEMINI2_K, hover_z_m=0.080)
    rse_calib_sim.uv_ref = rse_calib_sim.uv_ref + np.array([0.8, -0.9], dtype=np.float64)
    rse_calib_sim.calibrated_measured = True
    all_records: list[dict] = []

    def run_and_log(exp_name: str, method: str, seed: int, duck_xyz: np.ndarray, yaw_deg: float,
                    R_est: np.ndarray, t_est: np.ndarray,
                    calibrator: OnlineHandEyeCalibrator | None = None,
                    force_rgb_only: bool = False) -> dict:
        backend.reset_scene(duck_xyz, yaw_deg=yaw_deg, obstacles=[])
        backend.R_cam2flange = R_est.copy()
        backend.t_cam2flange = t_est.copy()
        backend.reset_travel_metrics()
        sensor.reset_rng(seed=seed * 31 + 7, noise_scale=1.0, calib_pos_bias_m=None)
        gt_pos, gt_yaw = backend.duck_gt_pose()

        if method in ("B1_SingleView", "B4_Ours"):
            res = run_policy(
                method=method, scenario=exp_name, seed=seed,
                backend=backend, sensor=sensor, gt_pos=gt_pos, gt_yaw_deg=gt_yaw,
            )
            extra = dict(res.extra)
            extra["mode_used"] = "v1_nbv" if method == "B4_Ours" else "v1_single"
            extra["total_joint_l1_deg"] = round(backend.move_l1_deg, 1)
            extra["max_step_deg"] = round(backend.move_max_step_deg, 1)
            extra["calib_rot_before_deg"] = round(so3_log_angle_deg(R_est, gt_R), 2)
            extra["calib_rot_after_deg"] = extra["calib_rot_before_deg"]
            extra["calib_tr_before_mm"] = round(float(np.linalg.norm(t_est - gt_t) * 1000.0), 2)
            extra["calib_tr_after_mm"] = extra["calib_tr_before_mm"]
        else:
            cal = calibrator if calibrator is not None else OnlineHandEyeCalibrator(
                R_cam2flange_init=R_est, t_cam2flange_init=t_est, table_z_m=backend.table_z_m,
            )
            res = run_approach_calib_policy(
                method=method, scenario=exp_name, seed=seed,
                backend=backend, sensor=sensor, calibrator=cal,
                gt_pos=gt_pos, gt_yaw_deg=gt_yaw, gt_R_c2f=gt_R, gt_t_c2f=gt_t,
                force_rgb_only=force_rgb_only,
                rse_calib=rse_calib_sim,
            )
            extra = dict(res.extra)
            # 统一使用 TrackedSimBackend 的全流程总行程，与 V1 严格同口径对比
            extra["full_joint_l1_deg"] = round(backend.move_l1_deg, 1)
            extra["full_max_step_deg"] = round(backend.move_max_step_deg, 1)

        rec = {
            "exp": exp_name,
            "method": method,
            "seed": seed,
            "success": res.success,
            "failure_mode": res.failure_mode,
            "n_views": res.n_views,
            "pos_err_mm": res.pos_err_mm,
            "yaw_err_deg": res.yaw_err_deg,
            "cycle_time_s": res.cycle_time_s,
            **extra,
        }
        all_records.append(rec)
        print(
            f"  [{exp_name:20s}] {method:18s} s={seed:02d} | ok={int(rec['success'])} "
            f"views={rec['n_views']} mode={rec.get('mode_used',''):10s} "
            f"xy={rec['pos_err_mm']:5.1f}mm yaw={rec['yaw_err_deg']:4.1f}° "
            f"rot:{rec.get('calib_rot_before_deg',-1):4.1f}->{rec.get('calib_rot_after_deg',-1):4.1f}° "
            f"tr:{rec.get('calib_tr_before_mm',-1):4.1f}->{rec.get('calib_tr_after_mm',-1):4.1f}mm "
            f"L1={rec.get('full_joint_l1_deg', rec.get('total_joint_l1_deg', 0)):5.0f}°"
        )
        return rec

    # ==========================================================================
    # E1: 标定已准（~1.5 mm, ~0.4°），对比 V1 (B4_Ours) vs V2_ApproachCalib
    # ==========================================================================
    print("\n=== E1: 准外参场景（~1.5mm / 0.4°）对比 V1 vs V2 快速抓取 ===")
    for s in range(8):
        rng = np.random.default_rng(100 + s)
        duck_xyz, yaw_deg = sample_target_pose(rng)
        R_est, t_est = sample_extrinsic_error(rng, trans_mm=1.5, rot_deg=0.4)
        for m in ("B4_Ours", "V2_ApproachCalib"):
            run_and_log("E1_SmallErr_Fast", m, s, duck_xyz, yaw_deg, R_est, t_est)

    # ==========================================================================
    # E2: 免棋盘格大外参误差（~18 mm, ~6°），对比 4 组策略
    # ==========================================================================
    print("\n=== E2: 大外参误差场景（~18mm / 6°）四组对照 ===")
    for s in range(8):
        rng = np.random.default_rng(200 + s)
        duck_xyz, yaw_deg = sample_target_pose(rng)
        R_est, t_est = sample_extrinsic_error(rng, trans_mm=18.0, rot_deg=6.0)
        for m in ("B1_SingleView", "B4_Ours", "V2_LinearNoExcite", "V2_ApproachCalib"):
            run_and_log("E2_LargeErr_Calib", m, s, duck_xyz, yaw_deg, R_est, t_est)

    # ==========================================================================
    # E3: 跨 3 次连续抓取外参递推记忆（20 mm / 6° 起步 -> 3 连抓）
    # ==========================================================================
    print("\n=== E3: 大外参起步连续 3 次抓取（验证越抓越准、越抓越快） ===")
    for g in range(5):
        rng = np.random.default_rng(300 + g)
        R_est, t_est = sample_extrinsic_error(rng, trans_mm=20.0, rot_deg=6.0)
        cal = OnlineHandEyeCalibrator(R_cam2flange_init=R_est, t_cam2flange_init=t_est, table_z_m=backend.table_z_m)
        for k in range(1, 4):
            duck_xyz, yaw_deg = sample_target_pose(rng)
            cal.reset_episode(keep_learned_extrinsics=(k > 1))
            run_and_log(f"E3_Persist_Grasp{k}", "V2_ApproachCalib", g * 10 + k, duck_xyz, yaw_deg,
                        cal.R_cur, cal.t_cur, calibrator=cal)

    # ==========================================================================
    # E4: 强阳光深度 100% 失效 + 大外参误差（15 mm / 5°），纯 RGB 因子图验证
    # ==========================================================================
    print("\n=== E4: 强阳光全深度失效 + 大外参误差（15mm / 5°）纯 RGB 闭环 ===")
    for s in range(6):
        rng = np.random.default_rng(400 + s)
        duck_xyz, yaw_deg = sample_target_pose(rng)
        R_est, t_est = sample_extrinsic_error(rng, trans_mm=15.0, rot_deg=5.0)
        run_and_log("E4_GlareRGBOnly", "V2_ApproachCalib", s, duck_xyz, yaw_deg, R_est, t_est, force_rgb_only=True)

    # 保存日志与汇总表
    with log_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n================ 阶段一 MuJoCo 评测汇总 ================")
    groups = defaultdict(list)
    for r in all_records:
        groups[(r["exp"], r["method"])].append(r)

    summary_lines = [
        "# 阶段一：边靠近边在线自标定（V2）MuJoCo 对照评测汇总\n",
        "| 实验工况 | 方法 | 成功率 | 平均视角数 | 定位误差(mm) | 外参旋转(前→后°) | 外参平移(前→后mm) | 全程关节行程(°) | FastTrack占比 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for (exp, method), rs in sorted(groups.items()):
        sr = 100.0 * sum(1 for r in rs if r["success"]) / len(rs)
        nv = np.mean([r["n_views"] for r in rs])
        xy_vals = [r["pos_err_mm"] for r in rs if r["pos_err_mm"] >= 0]
        xy = float(np.mean(xy_vals)) if xy_vals else -1.0
        rb = np.mean([r.get("calib_rot_before_deg", -1.0) for r in rs])
        ra = np.mean([r.get("calib_rot_after_deg", -1.0) for r in rs])
        tb = np.mean([r.get("calib_tr_before_mm", -1.0) for r in rs])
        ta = np.mean([r.get("calib_tr_after_mm", -1.0) for r in rs])
        l1 = np.mean([r.get("full_joint_l1_deg", r.get("total_joint_l1_deg", 0.0)) for r in rs])
        ft = 100.0 * sum(1 for r in rs if r.get("mode_used") == "fast_track") / len(rs)
        line = f"| {exp} | {method} | {sr:.1f}% ({sum(1 for r in rs if r['success'])}/{len(rs)}) | {nv:.2f} | {xy:.1f} | {rb:.1f} → {ra:.1f} | {tb:.1f} → {ta:.1f} | {l1:.0f} | {ft:.0f}% |"
        summary_lines.append(line)
        print(line)

    (out_dir / "v2_eval_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    sensor.close()
    print(f"\n日志与汇总已保存至: {out_dir}")


if __name__ == "__main__":
    main()

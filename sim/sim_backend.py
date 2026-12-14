#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MuJoCo 仿真场景自动构建器 + SimRobotBackend + SimGemini2Sensor（OSMesa 对齐实机版）。"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any

# 默认使用 OSMesa，允许外部通过环境变量切换（如 5060 Ti 训练机使用 MUJOCO_GL=glfw）
os.environ.setdefault("MUJOCO_GL", "osmesa")

import cv2
import mujoco
import numpy as np

from core.kinematics import ZERO_Q_DEG, solve_flange_ik
from core.types import RGBDFrame, RGBDSensor, RobotBackend

# Step 1 实测对齐实机 duck_visual_calibration.npz 的 Gemini 2 相机参数
REAL_GEMINI2_T_CAM2FLANGE = np.array([-0.07197, 0.02380, 0.04177], dtype=np.float64)
REAL_GEMINI2_R_CAM_CV2FLANGE = np.array([
    [-0.00257, 0.92257, 0.38583],
    [-0.99992, -0.00701, 0.01011],
    [0.01203, -0.38577, 0.92252],
], dtype=np.float64)
REAL_GEMINI2_QUAT_MJ = np.array([-0.14311, -0.69154, 0.69500, 0.13513], dtype=np.float64)
REAL_GEMINI2_FOVY_DEG = 49.03
REAL_GEMINI2_WH = (640, 480)
REAL_GEMINI2_K = np.array([
    [524.382, 0.0, 311.442],
    [0.0, 526.221, 237.656],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
# MuJoCo 针孔渲染器精确内参（与 fovy=49.03° 及 640x480 图像中心严格对齐，消除 8.56px 虚假主点偏置）
_SIM_F_MJ = (REAL_GEMINI2_WH[1] / 2.0) / math.tan(math.radians(REAL_GEMINI2_FOVY_DEG) / 2.0)
SIM_MUJOCO_K = np.array([
    [_SIM_F_MJ, 0.0, REAL_GEMINI2_WH[0] / 2.0],
    [0.0, _SIM_F_MJ, REAL_GEMINI2_WH[1] / 2.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)

GRIP_OPEN_MM = 70.0
GRIP_CLOSE_MM = 22.0   # 鸭腰宽 39mm，压紧量确保抓稳不滑落
MM_TO_M = 0.035 / 70.0


def build_active_scene_xml(
    src_robots_dir: Path,
    out_xml_path: Path,
) -> Path:
    """基于原 piper.xml + duck_scene.xml 派生独立仿真场景 duck_active_scene.xml：
    1) meshdir 改为绝对路径，免复制数十 MB 模型网格；
    2) wrist 相机对齐实机标定 Gemini 2 (pos/quat/fovy=49.03)；
    3) floor 下移至 z=-0.725 彻底消除与桌面 Z-fighting；
    4) 桌面改为真机浅灰白消除黄色 HSV 误检；
    5) 增加 3 个可移动 mocap 障碍/遮挡块（obs_0..2），供 T2/T4 遮挡工况动态摆放。
    """
    piper_xml_src = (src_robots_dir / "piper.xml").read_text(encoding="utf-8")
    assets_abs = str((src_robots_dir / "assets").resolve())

    # 替换 meshdir 为绝对路径，并替换 wrist 相机为实机对齐 Gemini 2 参数
    piper_patched = piper_xml_src.replace('meshdir="assets"', f'meshdir="{assets_abs}"')
    cam_tag = (
        f'<camera name="wrist" '
        f'pos="{REAL_GEMINI2_T_CAM2FLANGE[0]:.5f} {REAL_GEMINI2_T_CAM2FLANGE[1]:.5f} {REAL_GEMINI2_T_CAM2FLANGE[2]:.5f}" '
        f'quat="{REAL_GEMINI2_QUAT_MJ[0]:.5f} {REAL_GEMINI2_QUAT_MJ[1]:.5f} {REAL_GEMINI2_QUAT_MJ[2]:.5f} {REAL_GEMINI2_QUAT_MJ[3]:.5f}" '
        f'fovy="{REAL_GEMINI2_FOVY_DEG:.2f}"/>'
    )
    piper_patched = re.sub(r'<camera name="wrist"[^>]*/>', cam_tag, piper_patched)

    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    piper_out = out_xml_path.parent / "piper_aligned.xml"
    piper_out.write_text(piper_patched, encoding="utf-8")

    scene_xml = f"""<mujoco model="piper_active_grasp_duck">
  <include file="piper_aligned.xml"/>

  <statistic center="0.28 0 0.12" extent="0.6"/>

  <visual>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20" offwidth="640" offheight="480"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="512"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge"
             rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8"
             width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true"
              texrepeat="5 5" reflectance="0.1"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <light pos="0.6 -0.6 1.0" dir="-0.5 0.5 -1"/>

    <!-- 地面下移至桌腿底端 z=-0.725，彻底消除与桌面的 Z-fighting -->
    <geom name="floor" pos="0 0 -0.725" size="0 0 0.05" type="plane" material="groundplane"/>

    <!-- 桌面：顶面 z=0，真机同款浅灰白色，避免黄色 HSV 误检 -->
    <geom name="table_top" type="box" pos="0.35 0 -0.025"
          size="0.45 0.45 0.025" rgba="0.88 0.89 0.92 1"
          friction="1.0 0.005 0.001"/>
    <geom name="table_leg_fl" type="box" pos="0.02 -0.36 -0.375" size="0.03 0.03 0.35" rgba="0.5 0.36 0.24 1"/>
    <geom name="table_leg_fr" type="box" pos="0.02  0.36 -0.375" size="0.03 0.03 0.35" rgba="0.5 0.36 0.24 1"/>
    <geom name="table_leg_bl" type="box" pos="0.68 -0.36 -0.375" size="0.03 0.03 0.35" rgba="0.5 0.36 0.24 1"/>
    <geom name="table_leg_br" type="box" pos="0.68  0.36 -0.375" size="0.03 0.03 0.35" rgba="0.5 0.36 0.24 1"/>

    <!-- 小黄鸭（freejoint，真实物理接触与摩擦；腰宽 39mm、长 85mm、高 54mm） -->
    <body name="duck" pos="0.28 0.0 0.002">
      <freejoint name="duck_free"/>
      <geom name="duck_body_geom" type="ellipsoid" pos="0 0 0.017"
            size="0.026 0.0195 0.017" mass="0.024" rgba="0.98 0.85 0.12 1"
            friction="1.5 0.02 0.01" condim="4"/>
      <geom name="duck_head_geom" type="sphere" pos="0.024 0 0.041"
            size="0.0125" mass="0.004" rgba="0.98 0.85 0.12 1"
            friction="1.5 0.02 0.01" condim="4"/>
      <geom name="duck_beak_geom" type="ellipsoid" pos="0.0385 0 0.038"
            size="0.009 0.0045 0.0032" mass="0.001" rgba="0.95 0.55 0.10 1"
            friction="1.5 0.02 0.01" condim="4"/>
      <geom name="duck_tail_geom" type="ellipsoid" pos="-0.028 0 0.028"
            euler="0 25 0" size="0.009 0.005 0.006" mass="0.001"
            rgba="0.98 0.85 0.12 1" friction="1.5 0.02 0.01" condim="4"/>
      <geom name="duck_eye_l" type="sphere" pos="0.030  0.008 0.046"
            size="0.0022" rgba="0.05 0.05 0.05 1" contype="0" conaffinity="0"/>
      <geom name="duck_eye_r" type="sphere" pos="0.030 -0.008 0.046"
            size="0.0022" rgba="0.05 0.05 0.05 1" contype="0" conaffinity="0"/>
    </body>

    <!-- 3 个可动态摆放的 mocap 遮挡块（默认隐藏于远处；细高造型强遮挡高位视线且不物理挤死抓点） -->
    <body name="obs_0" mocap="true" pos="3.0 3.0 -0.5">
      <geom name="obs_0_geom" type="box" size="0.015 0.032 0.052" rgba="0.22 0.34 0.52 1"
            friction="0.8 0.005 0.001"/>
    </body>
    <body name="obs_1" mocap="true" pos="3.0 3.2 -0.5">
      <geom name="obs_1_geom" type="box" size="0.016 0.024 0.045" rgba="0.42 0.26 0.24 1"
            friction="0.8 0.005 0.001"/>
    </body>
    <body name="obs_2" mocap="true" pos="3.0 3.4 -0.5">
      <geom name="obs_2_geom" type="cylinder" size="0.018 0.044" rgba="0.24 0.42 0.32 1"
            friction="0.8 0.005 0.001"/>
    </body>

    <camera name="front" pos="0.72 -0.62 0.52" mode="targetbody" target="base_link" fovy="48"/>
  </worldbody>
</mujoco>
"""
    out_xml_path.write_text(scene_xml, encoding="utf-8")
    return out_xml_path


class SimGemini2Sensor(RGBDSensor):
    """OSMesa 离屏渲染 640x480 RGB-D，并注入实测 Gemini 2 盲区(<100mm)与距离平方噪声。"""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        noise_scale: float = 1.0,
        calib_pos_bias_m: np.ndarray | None = None,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.data = data
        self.w, self.h = REAL_GEMINI2_WH
        self.K = SIM_MUJOCO_K.copy()
        self.noise_scale = float(noise_scale)
        self.calib_pos_bias_m = (
            np.zeros(3, dtype=np.float64)
            if calib_pos_bias_m is None
            else np.asarray(calib_pos_bias_m, dtype=np.float64)
        )
        self.rng = np.random.default_rng(seed)
        self.renderer = mujoco.Renderer(model, height=self.h, width=self.w)
        self.vopt = mujoco.MjvOption()
        self.vopt.sitegroup = 0

    def reset_rng(self, seed: int, noise_scale: float = 1.0, calib_pos_bias_m: np.ndarray | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.noise_scale = float(noise_scale)
        self.calib_pos_bias_m = (
            np.zeros(3, dtype=np.float64)
            if calib_pos_bias_m is None
            else np.asarray(calib_pos_bias_m, dtype=np.float64)
        )

    def capture(self, q_deg: np.ndarray, T_cam2base: np.ndarray) -> RGBDFrame:
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera="wrist", scene_option=self.vopt)
        rgb = self.renderer.render().copy()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="wrist", scene_option=self.vopt)
        depth_raw = self.renderer.render().copy().astype(np.float32)

        # Gemini 2 物理退化模型
        sigma = self.noise_scale * (0.002 + 0.045 * (depth_raw ** 2))
        depth_noisy = depth_raw + self.rng.normal(0.0, sigma).astype(np.float32)
        gx = cv2.Sobel(depth_raw, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(depth_raw, cv2.CV_32F, 0, 1, ksize=3)
        edge_drop = (np.hypot(gx, gy) > 0.035) & (self.rng.random(depth_raw.shape) < 0.22)
        invalid = (depth_raw < 0.10) | (depth_raw > 1.50) | (~np.isfinite(depth_raw)) | edge_drop
        depth_noisy[invalid] = np.nan

        # 若工况 T3 注入手眼标定残余偏移（模拟未重标定或连杆下垂偏差）
        T_rep = T_cam2base.copy()
        T_rep[:3, 3] = T_rep[:3, 3] + self.calib_pos_bias_m

        return RGBDFrame(
            bgr=bgr,
            depth_m=depth_noisy,
            K=self.K.copy(),
            T_cam2base=T_rep,
            q_deg=np.asarray(q_deg, dtype=np.float64).copy(),
        )

    def close(self) -> None:
        self.renderer.close()


class SimRobotBackend(RobotBackend):
    """MuJoCo 物理仿真后端（实现 RobotBackend 全部接口，与真机口径严格一致）。"""

    def __init__(self, xml_path: Path, frame_skip: int = 10) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = int(frame_skip)
        self.dt = float(self.model.opt.timestep * self.frame_skip)
        self.table_z_m = 0.0
        self.R_cam2flange = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
        self.t_cam2flange = REAL_GEMINI2_T_CAM2FLANGE.copy()

        self.arm_qpos = np.arange(6, dtype=int)
        self.j7_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint7")]
        self.j8_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint8")]
        self.duck_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "duck")
        self.duck_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "duck_free")]
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        self.finger_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link7")
        self.finger_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link8")
        self.obs_mocap_ids = [
            int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}")])
            for i in range(3)
        ]

        self._grip_cmd_mm = GRIP_OPEN_MM
        self._tune_gripper()
        self.reset_scene(np.array([0.28, 0.0, 0.002]), yaw_deg=0.0, obstacles=[])

    def _tune_gripper(self) -> None:
        """沿用 pick_block_sim.py 验证过的夹爪刚度与摩擦参数，避免默认 kp=40 打滑。"""
        m = self.model
        for aid in range(m.nu):
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) == "gripper":
                m.actuator_gainprm[aid, 0] = 200.0
                m.actuator_biasprm[aid, 1] = -200.0
                m.actuator_biasprm[aid, 2] = -10.0
        for gid in range(m.ngeom):
            bn = m.body(m.geom_bodyid[gid]).name
            if bn in ("link7", "link8") and m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
                m.geom_friction[gid] = [2.2, 0.02, 0.01]
                m.geom_condim[gid] = 4

    def reset_scene(
        self,
        duck_xyz: np.ndarray,
        yaw_deg: float,
        obstacles: list[tuple[np.ndarray, float]] | None = None,
    ) -> None:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        if m.nkey > 0:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[self.j7_adr] = GRIP_OPEN_MM * MM_TO_M
        d.qpos[self.j8_adr] = -GRIP_OPEN_MM * MM_TO_M
        d.ctrl[:6] = d.qpos[:6]
        d.ctrl[6] = GRIP_OPEN_MM * MM_TO_M
        self._grip_cmd_mm = GRIP_OPEN_MM

        # 放小黄鸭
        hy = math.radians(yaw_deg) / 2.0
        d.qpos[self.duck_adr:self.duck_adr + 7] = [
            float(duck_xyz[0]), float(duck_xyz[1]), float(duck_xyz[2]),
            math.cos(hy), 0.0, 0.0, math.sin(hy),
        ]
        d.qvel[self.duck_adr:self.duck_adr + 6] = 0.0

        # 摆遮挡物（最多 3 个；多余的藏到远处）
        obs_list = obstacles or []
        for i, mid in enumerate(self.obs_mocap_ids):
            if i < len(obs_list):
                opos, oyaw = obs_list[i]
                ohy = math.radians(oyaw) / 2.0
                d.mocap_pos[mid] = [float(opos[0]), float(opos[1]), float(opos[2])]
                d.mocap_quat[mid] = [math.cos(ohy), 0.0, 0.0, math.sin(ohy)]
            else:
                d.mocap_pos[mid] = [3.0, 3.0 + 0.2 * i, -0.5]
                d.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

        mujoco.mj_forward(m, d)
        for _ in range(int(0.35 / self.dt)):
            self._sim_step()

    def _sim_step(self) -> None:
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

    def duck_gt_pose(self) -> tuple[np.ndarray, float]:
        p = self.data.body(self.duck_body).xpos.copy()
        q = self.data.qpos[self.duck_adr + 3:self.duck_adr + 7]
        yaw = math.degrees(
            math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
        )
        return p, yaw

    def joints_deg(self) -> np.ndarray:
        return np.degrees(self.data.qpos[self.arm_qpos]).copy()

    def fk_camera(self, q_deg: np.ndarray) -> np.ndarray:
        """从 MuJoCo 模型实时读出 wrist 相机精确位姿并转为 OpenCV 约定 (+Z 向前)。"""
        m, d = self.model, self.data
        saved = d.qpos.copy()
        d.qpos[self.arm_qpos] = np.radians(q_deg)
        mujoco.mj_forward(m, d)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = d.cam_xmat[self.cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = d.cam_xpos[self.cam_id].copy()
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)
        return T

    def reachable_q(
        self,
        flange_xyz: np.ndarray,
        flange_R: np.ndarray,
        q_seed: np.ndarray,
        j5_cap: float = 67.0,
    ) -> np.ndarray | None:
        return solve_flange_ik(flange_xyz, flange_R, q_seed=q_seed, j5_cap=j5_cap)

    def path_safe(self, q0_deg: np.ndarray, q1_deg: np.ndarray, allow_target: bool = False) -> bool:
        m, d = self.model, self.data
        saved = d.qpos.copy()
        n = 16
        safe = True
        for i in range(n + 1):
            t = i / n
            s = 10 * t**3 - 15 * t**4 + 6 * t**5
            d.qpos[:] = saved
            d.qpos[self.arm_qpos] = np.radians(q0_deg + (q1_deg - q0_deg) * s)
            mujoco.mj_forward(m, d)
            mujoco.mj_collision(m, d)
            for c in range(d.ncon):
                con = d.contact[c]
                b1 = m.body(m.geom_bodyid[con.geom1]).name
                b2 = m.body(m.geom_bodyid[con.geom2]).name
                g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                geoms = {g1, g2}
                bodies = {b1, b2}
                # 鸭或障碍物静止在桌面不是碰撞
                if any(g.startswith(("duck_", "obs_")) for g in geoms) and ("table_top" in geoms or "floor" in geoms):
                    continue
                if allow_target and any(g.startswith("duck_") for g in geoms) and (bodies & {"link7", "link8"}):
                    continue
                if allow_target and (bodies & {"link7", "link8"}) and ("table_top" in geoms):
                    continue
                # 其余（撞遮挡块、臂杆撞桌、自碰撞）均判不安全
                if b1 != "world" or b2 != "world":
                    safe = False
                    break
            if not safe:
                break
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)
        return safe

    def movej(self, q_deg: np.ndarray, T: float = 1.5, grip_mm: str | float = "hold") -> None:
        q0 = self.joints_deg()
        q1 = np.asarray(q_deg, dtype=np.float64)
        n = max(2, int(T / self.dt))
        if grip_mm != "hold":
            self._grip_cmd_mm = float(grip_mm)
        for i in range(n + 1):
            t = i / n
            s = 10 * t**3 - 15 * t**4 + 6 * t**5
            q_cmd = np.radians(q0 + (q1 - q0) * s)
            self.data.ctrl[:6] = np.clip(q_cmd, self.model.jnt_range[:6, 0], self.model.jnt_range[:6, 1])
            self.data.ctrl[6] = self._grip_cmd_mm * MM_TO_M
            self._sim_step()
        # 停稳几步消除惯性摆动
        for _ in range(int(0.15 / self.dt)):
            self._sim_step()

    def grip_open(self, mm: float = GRIP_OPEN_MM) -> None:
        self._grip_cmd_mm = float(mm)
        self.data.ctrl[6] = self._grip_cmd_mm * MM_TO_M
        for _ in range(int(0.35 / self.dt)):
            self._sim_step()

    def grip_close(self) -> None:
        g0 = self._grip_cmd_mm
        self._grip_cmd_mm = GRIP_CLOSE_MM
        n = int(0.6 / self.dt)
        for i in range(n + 1):
            a = i / n
            self.data.ctrl[6] = (g0 * (1.0 - a) + GRIP_CLOSE_MM * a) * MM_TO_M
            self._sim_step()
        for _ in range(int(0.3 / self.dt)):
            self._sim_step()

    def verify_lifted(self) -> tuple[bool, dict[str, Any]]:
        for _ in range(int(0.35 / self.dt)):
            self._sim_step()
        p, _ = self.duck_gt_pose()
        gap_mm = float(np.linalg.norm(
            self.data.body(self.finger_l).xpos - self.data.body(self.finger_r).xpos
        ) * 1000.0)
        lifted = bool(p[2] > 0.055)
        return lifted, {"duck_lift_z_mm": round(float(p[2] * 1000.0), 1), "finger_gap_mm": round(gap_mm, 1)}

    def go_zero(self) -> None:
        self.movej(ZERO_Q_DEG, T=1.0, grip_mm=GRIP_OPEN_MM)

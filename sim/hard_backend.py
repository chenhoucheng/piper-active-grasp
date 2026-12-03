#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""严苛工况仿真后端（Step 2.5）：细长物体（112×30×42mm）+ 重度前向遮挡墙 + 悬挑横梁 + 双侧窄缝。"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any

os.environ["MUJOCO_GL"] = "osmesa"

import mujoco
import numpy as np

from core.kinematics import ZERO_Q_DEG, solve_flange_ik
from core.types import RobotBackend
from sim.sim_backend import (
    GRIP_OPEN_MM,
    MM_TO_M,
    REAL_GEMINI2_FOVY_DEG,
    REAL_GEMINI2_QUAT_MJ,
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
)

BAR_CLOSE_MM = 26.0  # 细长盒宽 42mm（类似小药盒/工具盒），对齐短轴后 70mm 轻松套入、26mm 压紧夹稳


def build_hard_scene_xml(src_robots_dir: Path, out_xml_path: Path) -> Path:
    """派生细长物体与严苛强遮挡仿真场景 bar_active_scene.xml。"""
    piper_xml_src = (src_robots_dir / "piper.xml").read_text(encoding="utf-8")
    assets_abs = str((src_robots_dir / "assets").resolve())

    piper_patched = piper_xml_src.replace('meshdir="assets"', f'meshdir="{assets_abs}"')
    cam_tag = (
        f'<camera name="wrist" '
        f'pos="{REAL_GEMINI2_T_CAM2FLANGE[0]:.5f} {REAL_GEMINI2_T_CAM2FLANGE[1]:.5f} {REAL_GEMINI2_T_CAM2FLANGE[2]:.5f}" '
        f'quat="{REAL_GEMINI2_QUAT_MJ[0]:.5f} {REAL_GEMINI2_QUAT_MJ[1]:.5f} {REAL_GEMINI2_QUAT_MJ[2]:.5f} {REAL_GEMINI2_QUAT_MJ[3]:.5f}" '
        f'fovy="{REAL_GEMINI2_FOVY_DEG:.2f}"/>'
    )
    piper_patched = re.sub(r'<camera name="wrist"[^>]*/>', cam_tag, piper_patched)

    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    (out_xml_path.parent / "piper_aligned_hard.xml").write_text(piper_patched, encoding="utf-8")

    scene_xml = """<mujoco model="piper_active_grasp_hard_bar">
  <include file="piper_aligned_hard.xml"/>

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

    <geom name="floor" pos="0 0 -0.725" size="0 0 0.05" type="plane" material="groundplane"/>

    <geom name="table_top" type="box" pos="0.35 0 -0.025"
          size="0.45 0.45 0.025" rgba="0.88 0.89 0.92 1"
          friction="1.0 0.005 0.001"/>
    <geom name="table_leg_fl" type="box" pos="0.02 -0.36 -0.375" size="0.03 0.03 0.35" rgba="0.5 0.36 0.24 1"/>
    <geom name="table_leg_fr" type="box" pos="0.02  0.36 -0.375" size="0.03 0.03 0.35" rgba="0.5 0.36 0.24 1"/>
    <geom name="table_leg_bl" type="box" pos="0.68 -0.36 -0.375" size="0.03 0.03 0.35" rgba="0.5 0.36 0.24 1"/>
    <geom name="table_leg_br" type="box" pos="0.68  0.36 -0.375" size="0.03 0.03 0.35" rgba="0.5 0.36 0.24 1"/>

    <!-- 细长盒状目标：120mm(长) x 42mm(宽) x 42mm(高)，类似现实中的小纸盒/牙膏盒/工具盒。
         对齐短轴(42mm)时 70mm 夹爪轻松套入夹稳；若不修偏航角(误差>40°)，对角投影超 70mm 直接顶偏 -->
    <body name="target_bar" pos="0.28 0.0 0.021">
      <freejoint name="bar_free"/>
      <geom name="target_bar_geom" type="box" pos="0 0 0"
            size="0.060 0.021 0.021" mass="0.045" rgba="0.98 0.84 0.10 1"
            friction="1.5 0.02 0.01" condim="4"/>
    </body>

    <!-- obs_0: 重度前向遮挡墙（130mm 宽 x 136mm 高 x 16mm 厚），强遮挡默认高位扫描视线 -->
    <body name="obs_0" mocap="true" pos="3.0 3.0 -0.5">
      <geom name="obs_0_geom" type="box" size="0.008 0.065 0.068" rgba="0.20 0.32 0.52 1"
            friction="0.8 0.005 0.001"/>
    </body>
    <!-- obs_1: 侧方支撑墙 -->
    <body name="obs_1" mocap="true" pos="3.0 3.2 -0.5">
      <geom name="obs_1_geom" type="box" size="0.014 0.032 0.056" rgba="0.45 0.25 0.22 1"
            friction="0.8 0.005 0.001"/>
    </body>
    <!-- obs_2: 窄缝侧方立柱 -->
    <body name="obs_2" mocap="true" pos="3.0 3.4 -0.5">
      <geom name="obs_2_geom" type="cylinder" size="0.018 0.052" rgba="0.22 0.44 0.32 1"
            friction="0.8 0.005 0.001"/>
    </body>
    <!-- obs_3: 侧上方悬挑横梁（模拟货架/料箱上沿半遮顶，留出精准对齐时的合法下压净空） -->
    <body name="obs_3" mocap="true" pos="3.0 3.6 -0.5">
      <geom name="obs_3_geom" type="box" size="0.024 0.068 0.009" rgba="0.35 0.35 0.40 1"
            friction="0.8 0.005 0.001"/>
    </body>

    <camera name="front" pos="0.72 -0.62 0.52" mode="targetbody" target="base_link" fovy="48"/>
  </worldbody>
</mujoco>
"""
    out_xml_path.write_text(scene_xml, encoding="utf-8")
    return out_xml_path


class HardBarBackend(RobotBackend):
    """细长物体 + 强遮挡场景 MuJoCo 后端（与 SimRobotBackend 接口 100% 一致）。"""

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
        self.target_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_bar")
        self.target_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bar_free")]
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        self.finger_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link7")
        self.finger_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link8")
        self.obs_mocap_ids = {
            f"obs_{i}": int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}")])
            for i in range(4)
        }

        self._grip_cmd_mm = GRIP_OPEN_MM
        self._tune_gripper()
        self.reset_scene(np.array([0.28, 0.0, 0.021]), yaw_deg=0.0, obstacles={})

    def _tune_gripper(self) -> None:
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
        bar_xyz: np.ndarray,
        yaw_deg: float,
        obstacles: dict[str, tuple[np.ndarray, float]] | None = None,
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

        hy = math.radians(yaw_deg) / 2.0
        d.qpos[self.target_adr:self.target_adr + 7] = [
            float(bar_xyz[0]), float(bar_xyz[1]), float(bar_xyz[2]),
            math.cos(hy), 0.0, 0.0, math.sin(hy),
        ]
        d.qvel[self.target_adr:self.target_adr + 6] = 0.0

        obs_map = obstacles or {}
        for idx, (oname, mid) in enumerate(self.obs_mocap_ids.items()):
            if oname in obs_map:
                opos, oyaw = obs_map[oname]
                ohy = math.radians(oyaw) / 2.0
                d.mocap_pos[mid] = [float(opos[0]), float(opos[1]), float(opos[2])]
                d.mocap_quat[mid] = [math.cos(ohy), 0.0, 0.0, math.sin(ohy)]
            else:
                d.mocap_pos[mid] = [3.0, 3.0 + 0.2 * idx, -0.5]
                d.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

        mujoco.mj_forward(m, d)
        for _ in range(int(0.30 / self.dt)):
            self._sim_step()

    def _sim_step(self) -> None:
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

    def target_gt_pose(self) -> tuple[np.ndarray, float]:
        p = self.data.body(self.target_body).xpos.copy()
        q = self.data.qpos[self.target_adr + 3:self.target_adr + 7]
        yaw = math.degrees(
            math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
        )
        return p, yaw

    def joints_deg(self) -> np.ndarray:
        return np.degrees(self.data.qpos[self.arm_qpos]).copy()

    def fk_camera(self, q_deg: np.ndarray) -> np.ndarray:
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
                if any(g.startswith(("target_", "obs_")) for g in geoms) and ("table_top" in geoms or "floor" in geoms):
                    continue
                if allow_target and any(g.startswith("target_") for g in geoms) and (bodies & {"link7", "link8"}):
                    continue
                if allow_target and (bodies & {"link7", "link8"}) and ("table_top" in geoms):
                    continue
                if b1 != "world" or b2 != "world":
                    safe = False
                    break
            if not safe:
                break
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)
        return safe

    def movej(self, q_deg: np.ndarray, T: float = 0.75, grip_mm: str | float = "hold") -> None:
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
        for _ in range(int(0.12 / self.dt)):
            self._sim_step()

    def grip_open(self, mm: float = GRIP_OPEN_MM) -> None:
        self._grip_cmd_mm = float(mm)
        self.data.ctrl[6] = self._grip_cmd_mm * MM_TO_M
        for _ in range(int(0.30 / self.dt)):
            self._sim_step()

    def grip_close(self) -> None:
        g0 = self._grip_cmd_mm
        self._grip_cmd_mm = BAR_CLOSE_MM
        n = int(0.55 / self.dt)
        for i in range(n + 1):
            a = i / n
            self.data.ctrl[6] = (g0 * (1.0 - a) + BAR_CLOSE_MM * a) * MM_TO_M
            self._sim_step()
        for _ in range(int(0.25 / self.dt)):
            self._sim_step()

    def verify_lifted(self) -> tuple[bool, dict[str, Any]]:
        for _ in range(int(0.30 / self.dt)):
            self._sim_step()
        p, _ = self.target_gt_pose()
        gap_mm = float(np.linalg.norm(
            self.data.body(self.finger_l).xpos - self.data.body(self.finger_r).xpos
        ) * 1000.0)
        lifted = bool(p[2] > 0.068)
        return lifted, {"bar_lift_z_mm": round(float(p[2] * 1000.0), 1), "finger_gap_mm": round(gap_mm, 1)}

    def go_zero(self) -> None:
        self.movej(ZERO_Q_DEG, T=0.80, grip_mm=GRIP_OPEN_MM)

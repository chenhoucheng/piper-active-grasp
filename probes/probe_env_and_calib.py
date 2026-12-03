#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1.1: 核对 Ubuntu 仿真环境、实机手眼标定外参，并与 MuJoCo 腕部相机位姿对比。"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np


def rot_angle_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def inspect_calib_file(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    info: dict = {"file": path, "keys": list(z.files)}
    for k in ("width", "height", "n_poses", "table_z_m",
              "he_origin_std_mm", "he_origin_range_mm"):
        if k in z.files:
            val = z[k]
            info[k] = float(val) if val.size == 1 else val.tolist()
    if "K" in z.files:
        info["K"] = np.round(z["K"], 3).tolist()
    if "scan_joints_deg" in z.files:
        info["scan_joints_deg"] = np.round(z["scan_joints_deg"], 2).tolist()
    if "R_cam2gripper" in z.files and "t_cam2gripper" in z.files:
        R = np.asarray(z["R_cam2gripper"], float).reshape(3, 3)
        t = np.asarray(z["t_cam2gripper"], float).reshape(3)
        # OpenCV 相机系：+Z 为光轴方向；转到法兰系下观察朝向
        z_in_flange = R @ np.array([0.0, 0.0, 1.0])
        ang_to_flange_z = math.degrees(math.acos(float(np.clip(z_in_flange[2], -1.0, 1.0))))
        info["R_cam2gripper"] = np.round(R, 5).tolist()
        info["t_cam2gripper_m"] = np.round(t, 5).tolist()
        info["R_angle_deg"] = round(rot_angle_deg(R), 2)
        info["cam_optical_z_in_flange"] = np.round(z_in_flange, 4).tolist()
        info["optical_vs_flange_z_deg"] = round(ang_to_flange_z, 2)
    return info


def inspect_sim_wrist_camera(xml_path: str) -> dict:
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    if m.nkey > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)

    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    link6_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link6")
    tcp_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")

    p_l6 = d.xpos[link6_id].copy()
    R_l6 = d.xmat[link6_id].reshape(3, 3).copy()
    p_cam = d.cam_xpos[cam_id].copy()
    # MuJoCo 相机系：+X 右, +Y 上, -Z 向前 -> 转换为 OpenCV 约定 (+X 右, +Y 下, +Z 向前)
    R_cam_mj = d.cam_xmat[cam_id].reshape(3, 3).copy()
    R_mj2cv = np.diag([1.0, -1.0, -1.0])
    R_cam_cv = R_cam_mj @ R_mj2cv

    R_cam2link6 = R_l6.T @ R_cam_cv
    t_cam2link6 = R_l6.T @ (p_cam - p_l6)
    z_in_link6 = R_cam2link6 @ np.array([0.0, 0.0, 1.0])
    ang_to_link6_z = math.degrees(math.acos(float(np.clip(z_in_link6[2], -1.0, 1.0))))

    p_tcp = d.site_xpos[tcp_id].copy()
    t_tcp_in_link6 = R_l6.T @ (p_tcp - p_l6)

    # 关节限位（度）
    jnt_limits_deg = []
    for i in range(6):
        lo, hi = np.degrees(m.jnt_range[i])
        jnt_limits_deg.append([round(float(lo), 2), round(float(hi), 2)])

    return {
        "xml_path": xml_path,
        "fovy_deg": float(m.cam_fovy[cam_id]),
        "R_cam_cv2link6": np.round(R_cam2link6, 5).tolist(),
        "t_cam2link6_m": np.round(t_cam2link6, 5).tolist(),
        "cam_optical_z_in_link6": np.round(z_in_link6, 4).tolist(),
        "optical_vs_link6_z_deg": round(ang_to_link6_z, 2),
        "tcp_in_link6_m": np.round(t_tcp_in_link6, 5).tolist(),
        "sim_joint_limits_deg": jnt_limits_deg,
    }


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/calib_camera_audit.json")
    home = Path.home()

    result: dict = {
        "python": sys.version.split()[0],
        "versions": {
            "mujoco": mujoco.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "paths": {
            "piper_rl_exists": (home / "piper_rl").exists(),
            "piper_mujoco_exists": (home / "piper_mujoco").exists(),
            "sim_uou_exists": (home / "piper_mujoco" / "sim_uou").exists(),
        },
        "calibrations": [],
        "sim_wrist_camera": None,
        "sim_vs_real_comparison": None,
    }

    calib_files = sorted(glob.glob(str(home / "piper_rl" / "*calibration*.npz")))
    for cf in calib_files:
        try:
            result["calibrations"].append(inspect_calib_file(cf))
        except Exception as exc:
            result["calibrations"].append({"file": cf, "error": str(exc)})

    duck_xml = home / "piper_mujoco" / "sim_uou" / "robots" / "piper" / "duck_scene.xml"
    if not duck_xml.exists():
        # 回退检查 piper_rl/robots/piper/scene.xml
        alt_xml = home / "piper_rl" / "robots" / "piper" / "task_scene.xml"
        if alt_xml.exists():
            duck_xml = alt_xml

    if duck_xml.exists():
        result["sim_wrist_camera"] = inspect_sim_wrist_camera(str(duck_xml))

    # 对比最新合格标定（优先 duck_visual_calibration.npz）与仿真 wrist 相机
    chosen = None
    for c in result["calibrations"]:
        if "R_cam2gripper" in c:
            if c["file"].endswith("duck_visual_calibration.npz"):
                chosen = c
                break
            chosen = c

    if chosen is not None and result["sim_wrist_camera"] is not None:
        R_real = np.array(chosen["R_cam2gripper"], float)
        t_real = np.array(chosen["t_cam2gripper_m"], float)
        R_sim = np.array(result["sim_wrist_camera"]["R_cam_cv2link6"], float)
        t_sim = np.array(result["sim_wrist_camera"]["t_cam2link6_m"], float)
        z_real = R_real @ np.array([0.0, 0.0, 1.0])
        z_sim = R_sim @ np.array([0.0, 0.0, 1.0])
        optical_diff_deg = math.degrees(
            math.acos(float(np.clip(np.dot(z_real, z_sim), -1.0, 1.0)))
        )
        result["sim_vs_real_comparison"] = {
            "real_calib_file": chosen["file"],
            "real_std_mm": chosen.get("he_origin_std_mm"),
            "real_range_mm": chosen.get("he_origin_range_mm"),
            "rotation_diff_deg": round(rot_angle_deg(R_sim.T @ R_real), 2),
            "optical_axis_diff_deg": round(optical_diff_deg, 2),
            "translation_diff_mm": np.round((t_real - t_sim) * 1000.0, 1).tolist(),
            "translation_norm_diff_mm": round(float(np.linalg.norm(t_real - t_sim) * 1000.0), 1),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

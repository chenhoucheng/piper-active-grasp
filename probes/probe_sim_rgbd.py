#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1.3 (对齐实机 Gemini 2 版):
1. 读取实机标定 duck_visual_calibration.npz 的 R_cam2gripper / t_cam2gripper / K；
2. 换算为 MuJoCo 相机参数 (pos, quat, fovy) 并运行时注入 wrist 相机（不改原 XML）；
3. 强制使用 OSMesa 保证无头深度缓冲精度，验证 4 个典型视角（高位 / 左互补 / 右互补 / 80mm 近距悬停）
   的 RGB-D 成像、手指入镜比例、深度精度以及 <100mm 盲区效应。
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

# 强制 OSMesa，避免 VMware EGL 缺少 ARB_clip_control 导致的深度精度告警
os.environ["MUJOCO_GL"] = "osmesa"

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_view_workspace import (
    CollisionChecker,
    build_camera_R_cv,
    fk_tip,
    solve_flange_ik,
)


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """3x3 旋转矩阵转 MuJoCo 四元数 [w, x, y, z]。"""
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q


def apply_gemini2_degradation(
    depth_m: np.ndarray,
    rng: np.random.Generator,
    min_range_m: float = 0.10,
    max_range_m: float = 1.50,
) -> tuple[np.ndarray, np.ndarray]:
    out = depth_m.astype(np.float32).copy()
    sigma = 0.002 + 0.04 * (out ** 2)
    out = out + rng.normal(0.0, sigma).astype(np.float32)
    gx = cv2.Sobel(depth_m.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth_m.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    edge_drop = (grad > 0.04) & (rng.random(out.shape) < 0.20)
    blind_mask = (depth_m < min_range_m) | (~np.isfinite(depth_m))
    invalid = blind_mask | (depth_m > max_range_m) | edge_drop
    out[invalid] = np.nan
    return out, blind_mask


def yellow_duck_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (15, 70, 80), (40, 255, 255))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m


def colorize_depth(depth_m: np.ndarray, vmin: float = 0.08, vmax: float = 0.55) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m > 0)
    norm = np.zeros(depth_m.shape, dtype=np.uint8)
    if np.any(valid):
        clipped = np.clip((depth_m[valid] - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        norm[valid] = (clipped * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
    vis[~valid] = (30, 30, 30)
    return vis


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/sim_views")
    out_dir.mkdir(parents=True, exist_ok=True)
    home = Path.home()
    duck_xml = home / "piper_mujoco" / "sim_uou" / "robots" / "piper" / "duck_scene.xml"
    calib_npz = home / "piper_rl" / "duck_visual_calibration.npz"

    cal = np.load(str(calib_npz), allow_pickle=False)
    R_cam_cv2flange = np.asarray(cal["R_cam2gripper"], float).reshape(3, 3)
    t_cam2flange = np.asarray(cal["t_cam2gripper"], float).reshape(3)
    K_real = np.asarray(cal["K"], float).reshape(3, 3)
    H, W = int(cal["height"]), int(cal["width"])
    fovy_real_deg = 2.0 * math.degrees(math.atan2(H / 2.0, K_real[1, 1]))

    # OpenCV (+X右, +Y下, +Z前) -> MuJoCo 相机 (+X右, +Y上, -Z前)
    R_cv2mj = np.diag([1.0, -1.0, -1.0])
    R_cam_mj2flange = R_cam_cv2flange @ R_cv2mj
    quat_cam_mj = mat_to_quat_wxyz(R_cam_mj2flange)

    # 加载模型并动态替换 wrist 相机为实机 Gemini 2 参数
    m = mujoco.MjModel.from_xml_path(str(duck_xml))
    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    m.cam_pos[cam_id] = t_cam2flange
    m.cam_quat[cam_id] = quat_cam_mj
    m.cam_fovy[cam_id] = fovy_real_deg
    d = mujoco.MjData(m)

    checker = CollisionChecker(str(duck_xml))
    renderer = mujoco.Renderer(m, height=H, width=W)
    vopt = mujoco.MjvOption()
    vopt.sitegroup = 0

    duck_pos = np.array([0.28, 0.0, 0.002])
    duck_center = np.array([0.28, 0.0, 0.030])
    duck_yaw_deg = 35.0
    duck_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "duck_free")]
    j7_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "joint7")]
    j8_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "joint8")]

    def set_scene(q_deg: np.ndarray) -> None:
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = np.radians(q_deg)
        d.qpos[j7_adr] = 0.035
        d.qpos[j8_adr] = -0.035
        hy = math.radians(duck_yaw_deg) / 2.0
        d.qpos[duck_adr:duck_adr + 7] = [
            duck_pos[0], duck_pos[1], duck_pos[2], math.cos(hy), 0.0, 0.0, math.sin(hy)
        ]
        mujoco.mj_forward(m, d)

    q_seed = np.array([0.0, 55.0, -65.0, 0.0, 40.0, 0.0])

    def solve_cam_view(dist: float, beta_deg: float, theta_deg: float) -> np.ndarray | None:
        rad_xy = np.array([duck_center[0], duck_center[1], 0.0])
        rad_xy = rad_xy / np.linalg.norm(rad_xy)
        tan_xy = np.array([-rad_xy[1], rad_xy[0], 0.0])
        b_rad, th_rad = math.radians(beta_deg), math.radians(theta_deg)
        horiz = -math.cos(th_rad) * rad_xy + math.sin(th_rad) * tan_xy
        cam_pos = duck_center + dist * (
            math.cos(b_rad) * np.array([0.0, 0.0, 1.0]) + math.sin(b_rad) * horiz
        )
        for roll in (0.0, 15.0, -15.0, 30.0, -30.0, 180.0):
            R_c2b = build_camera_R_cv(cam_pos, duck_center, roll_deg=roll)
            R_f = R_c2b @ R_cam_cv2flange.T
            t_f = cam_pos - R_f @ t_cam2flange
            q = solve_flange_ik(t_f, R_f, q_seed=q_seed)
            if q is not None and fk_tip(q)[2] >= 0.015 and checker.is_collision_free(q):
                return q
        return None

    # 实机标定的高位扫描姿态 + 左右 20° 互补视角 + 近距 50mm / 80mm 悬停
    q_scan_real = np.asarray(cal["scan_joints_deg"], float)
    R_vert = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    q_hover80 = solve_flange_ik(np.array([0.28, 0.0, 0.051 + 0.084 + 0.080]), R_vert, q_seed=q_seed)
    q_hover50 = solve_flange_ik(np.array([0.28, 0.0, 0.051 + 0.084 + 0.050]), R_vert, q_seed=q_seed)

    test_views: list[tuple[str, np.ndarray | None]] = [
        ("01_real_scan_pose", q_scan_real),
        ("02_nbv_left_d220_b20", solve_cam_view(0.22, 20.0, -40.0)),
        ("03_nbv_right_d220_b20", solve_cam_view(0.22, 20.0, +40.0)),
        ("04_hover_80mm", q_hover80),
        ("05_hover_50mm_near_blind", q_hover50),
    ]

    xml_snippet = (
        f'<camera name="wrist" '
        f'pos="{t_cam2flange[0]:.5f} {t_cam2flange[1]:.5f} {t_cam2flange[2]:.5f}" '
        f'quat="{quat_cam_mj[0]:.5f} {quat_cam_mj[1]:.5f} {quat_cam_mj[2]:.5f} {quat_cam_mj[3]:.5f}" '
        f'fovy="{fovy_real_deg:.2f}"/>'
    )

    rng = np.random.default_rng(42)
    audit = {
        "gl_backend": os.environ["MUJOCO_GL"],
        "aligned_gemini2_xml": xml_snippet,
        "resolution_wh": [W, H],
        "fovy_deg": round(fovy_real_deg, 2),
        "duck_center_m": duck_center.tolist(),
        "views": [],
    }

    for vname, q_deg in test_views:
        if q_deg is None:
            audit["views"].append({"name": vname, "reachable": False})
            continue
        set_scene(q_deg)

        renderer.disable_depth_rendering()
        renderer.update_scene(d, camera="wrist", scene_option=vopt)
        rgb = renderer.render().copy()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        renderer.enable_depth_rendering()
        renderer.update_scene(d, camera="wrist", scene_option=vopt)
        depth_raw = renderer.render().copy()

        depth_g2, blind_mask = apply_gemini2_degradation(depth_raw, rng)
        dmask = yellow_duck_mask(bgr)
        duck_px = int(cv2.countNonZero(dmask))
        duck_bool = dmask > 0
        raw_duck = depth_raw[duck_bool] if duck_px > 0 else np.array([])
        valid_duck = depth_g2[duck_bool] if duck_px > 0 else np.array([])
        valid_duck = valid_duck[np.isfinite(valid_duck)]
        cov = float(len(valid_duck) / max(duck_px, 1)) if duck_px > 0 else 0.0
        blind_in_duck = float(np.mean(blind_mask[duck_bool])) if duck_px > 0 else 0.0

        cam_to_duck_m = float(np.linalg.norm(d.cam_xpos[cam_id] - duck_center))
        info = {
            "name": vname,
            "reachable": True,
            "q_deg": np.round(q_deg, 1).tolist(),
            "j5_deg": round(float(q_deg[4]), 1),
            "cam_to_duck_mm": round(cam_to_duck_m * 1000.0, 1),
            "duck_pixels": duck_px,
            "raw_depth_min_mm": round(float(np.min(raw_duck) * 1000.0), 1) if len(raw_duck) else None,
            "raw_depth_median_mm": round(float(np.median(raw_duck) * 1000.0), 1) if len(raw_duck) else None,
            "valid_depth_coverage": round(cov, 3),
            "blind_ratio_on_duck": round(blind_in_duck, 3),
            "depth_g2_median_mm": round(float(np.median(valid_duck) * 1000.0), 1) if len(valid_duck) else None,
            "depth_g2_p90_p10_mm": round(float((np.percentile(valid_duck, 90) - np.percentile(valid_duck, 10)) * 1000.0), 1) if len(valid_duck) >= 10 else None,
        }
        audit["views"].append(info)

        rgb_vis = bgr.copy()
        cnts, _ = cv2.findContours(dmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb_vis, cnts, -1, (0, 255, 0), 2)
        cv2.putText(
            rgb_vis,
            f"{vname} d={info['cam_to_duck_mm']}mm px={duck_px} cov={cov:.2f}",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 255),
            2,
        )
        d_raw_vis = colorize_depth(depth_raw)
        d_g2_vis = colorize_depth(depth_g2)
        cv2.putText(d_raw_vis, f"Raw Depth (med={info['raw_depth_median_mm']}mm)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        cv2.putText(d_g2_vis, f"Gemini2 Sim (blind={blind_in_duck*100:.0f}%)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        panel = np.hstack([rgb_vis, d_raw_vis, d_g2_vis])
        cv2.imwrite(str(out_dir / f"{vname}.png"), panel)

    renderer.close()
    summary_path = out_dir.parent / "sim_rgbd_audit.json"
    summary_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

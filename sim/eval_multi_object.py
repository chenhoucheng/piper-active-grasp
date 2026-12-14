#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 多物体开放词汇泛化评测（MuJoCo 6 类几何/颜色/材质各异物体）。

验证内容：
  在未知外参误差（含小误差与大误差 5°/15mm）下，使用统一 TargetSegmenter
  （支持颜色无关 TabletopSaliencySegmenter 或 Windows GPU YOLOE-11s-seg 开放词汇服务），
  验证 V2 三级自适应闭环在 6 类不同几何与材质物体上的抓取成功率与定位/偏航精度。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ["MUJOCO_GL"] = "osmesa"

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.approach_planner import run_approach_calib_policy
from core.online_calib import OnlineHandEyeCalibrator, so3_exp
from core.rse_servo import HoverRSECalibration
from core.segmenter import build_segmenter
from sim.eval_online_calib import TrackedSimBackend
from sim.sim_backend import (
    REAL_GEMINI2_FOVY_DEG,
    REAL_GEMINI2_K,
    REAL_GEMINI2_QUAT_MJ,
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SimGemini2Sensor,
)

# 6 类日常/反光多物体定义（均在 Piper 70mm 夹爪可抓尺寸内）
MULTI_OBJECTS: list[dict[str, Any]] = [
    {
        "name": "yellow_duck",
        "prompt": "yellow duck, toy",
        "geom_xml": (
            '<geom name="duck_body" type="ellipsoid" pos="0 0 0.017" size="0.026 0.0195 0.017" '
            'mass="0.024" rgba="0.98 0.85 0.12 1" friction="1.5 0.02 0.01" condim="4"/>'
            '<geom name="duck_head" type="sphere" pos="0.024 0 0.041" size="0.0125" '
            'mass="0.004" rgba="0.98 0.85 0.12 1" friction="1.5 0.02 0.01" condim="4"/>'
        ),
        "obj_h_m": 0.028,
        "force_glare": False,
    },
    {
        "name": "red_cup",
        "prompt": "red cup, cylinder",
        "geom_xml": (
            '<geom name="duck_body" type="cylinder" pos="0 0 0.030" size="0.0195 0.030" '
            'mass="0.032" rgba="0.88 0.16 0.14 1" friction="1.5 0.02 0.01" condim="4"/>'
        ),
        "obj_h_m": 0.030,
        "force_glare": False,
    },
    {
        "name": "blue_block",
        "prompt": "blue block, box",
        "geom_xml": (
            '<geom name="duck_body" type="box" pos="0 0 0.017" size="0.036 0.0165 0.017" '
            'mass="0.035" rgba="0.14 0.38 0.90 1" friction="1.5 0.02 0.01" condim="4"/>'
        ),
        "obj_h_m": 0.020,
        "force_glare": False,
    },
    {
        "name": "green_bottle",
        "prompt": "green bottle, cylinder",
        "geom_xml": (
            '<geom name="duck_body" type="cylinder" pos="0 0 0.032" size="0.018 0.032" '
            'mass="0.030" rgba="0.16 0.72 0.28 1" friction="1.5 0.02 0.01" condim="4"/>'
            '<geom name="duck_cap" type="cylinder" pos="0 0 0.068" size="0.010 0.006" '
            'mass="0.004" rgba="0.95 0.95 0.95 1" friction="1.5 0.02 0.01" condim="4"/>'
        ),
        "obj_h_m": 0.034,
        "force_glare": False,
    },
    {
        "name": "orange_box",
        "prompt": "orange box, cube",
        "geom_xml": (
            '<geom name="duck_body" type="box" pos="0 0 0.021" size="0.022 0.0175 0.021" '
            'mass="0.028" rgba="0.95 0.48 0.10 1" friction="1.5 0.02 0.01" condim="4"/>'
        ),
        "obj_h_m": 0.022,
        "force_glare": False,
    },
    {
        "name": "metal_can_glare",
        "prompt": "metal can, silver cylinder",
        "geom_xml": (
            '<geom name="duck_body" type="cylinder" pos="0 0 0.031" size="0.019 0.031" '
            'mass="0.036" rgba="0.28 0.32 0.40 1" '
            'friction="1.5 0.02 0.01" condim="4"/>'
        ),
        "obj_h_m": 0.031,
        "force_glare": True,  # 模拟强反光金属罐（100% 深度空洞，测试纯 RGB RSE 泛化）
        "grip_close_mm": 22.0,
    },
    {
        "name": "glass_sphere_30mm",
        "prompt": "glass ball, crystal sphere, transparent marble",
        "geom_xml": (
            '<geom name="duck_body" type="sphere" pos="0 0 0.015" size="0.015" '
            'mass="0.035" rgba="0.58 0.80 0.90 0.58" '
            'friction="1.6 0.025 0.015" condim="4"/>'
        ),
        "obj_h_m": 0.015,
        "force_glare": True,  # 透明玻璃球：RGB-D 折射致深度全空洞，靠纯 RGB RSE 闭环抓取
        "grip_close_mm": 16.0,
    },
    {
        "name": "clear_tube_25x135mm",
        "prompt": "transparent plastic tube, clear cylinder, test tube",
        "geom_xml": (
            '<geom name="duck_body" type="cylinder" pos="0 0 0.0125" euler="0 90 0" '
            'size="0.0125 0.0675" mass="0.028" rgba="0.46 0.68 0.80 0.68" '
            'friction="1.6 0.025 0.015" condim="4"/>'
        ),
        "obj_h_m": 0.0125,
        "force_glare": True,  # 透明细长塑料管（25x135mm，5.4:1 长宽比）：深度全空洞 + 纯 RGB PCA 偏航对齐
        "grip_close_mm": 14.0,
    },
    {
        "name": "steel_ball_23mm",
        "prompt": "metal ball, stainless steel sphere, chrome ball",
        "geom_xml": (
            '<geom name="duck_body" type="sphere" pos="0 0 0.0115" size="0.0115" '
            'mass="0.048" rgba="0.26 0.30 0.36 1.0" '
            'friction="1.6 0.025 0.015" condim="4"/>'
        ),
        "obj_h_m": 0.0115,
        "force_glare": True,  # 不锈钢强镜面反光球（直径 23mm）：深度全空洞 + 纯 RGB RSE 亚毫米闭环
        "grip_close_mm": 12.0,
    },
]


def build_object_scene_xml(src_robots_dir: Path, obj_cfg: dict[str, Any], out_dir: Path) -> Path:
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
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "piper_aligned.xml").write_text(piper_patched, encoding="utf-8")

    # 保持 body name="duck" / freejoint name="duck_free" 以零改动复用 SimRobotBackend 验物与真值接口
    scene_xml = f"""<mujoco model="piper_multi_{obj_cfg['name']}">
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
             rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <light pos="0.6 -0.6 1.0" dir="-0.5 0.5 -1"/>
    <geom name="floor" pos="0 0 -0.725" size="0 0 0.05" type="plane" material="groundplane"/>
    <geom name="table_top" type="box" pos="0.35 0 -0.025" size="0.45 0.45 0.025" rgba="0.88 0.89 0.92 1" friction="1.0 0.005 0.001"/>
    <!-- 浅灰低对比度静态自然纹理贴片（供 KLT 光流做 6-DoF 在线自标定，不干扰颜色无关显著性前景分割） -->
    <geom name="mat_sq1" type="box" pos="0.39 -0.11 0.0002" size="0.060 0.050 0.0002" rgba="0.79 0.80 0.83 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq2" type="box" pos="0.21 0.10 0.0002" euler="0 0 18" size="0.045 0.015 0.0002" rgba="0.78 0.79 0.82 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq3" type="box" pos="0.36 0.12 0.0002" euler="0 0 -27" size="0.036 0.018 0.0002" rgba="0.78 0.79 0.82 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq4" type="box" pos="0.20 -0.10 0.0002" euler="0 0 32" size="0.022 0.028 0.0002" rgba="0.79 0.80 0.83 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq5" type="box" pos="0.30 0.07 0.0002" euler="0 0 12" size="0.018 0.012 0.0002" rgba="0.78 0.79 0.82 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq6" type="box" pos="0.26 -0.06 0.0002" euler="0 0 -41" size="0.016 0.020 0.0002" rgba="0.78 0.79 0.82 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq7" type="box" pos="0.34 -0.03 0.0002" euler="0 0 55" size="0.019 0.014 0.0002" rgba="0.79 0.80 0.83 1" contype="0" conaffinity="0"/>
    <geom name="mat_sq8" type="box" pos="0.41 0.04 0.0002" euler="0 0 23" size="0.024 0.015 0.0002" rgba="0.78 0.79 0.82 1" contype="0" conaffinity="0"/>
    <body name="duck" pos="0.28 0.0 0.002">
      <freejoint name="duck_free"/>
      {obj_cfg['geom_xml']}
    </body>
    <body name="obs_0" mocap="true" pos="3.0 3.0 -0.5"><geom name="obs_0_geom" type="box" size="0.015 0.032 0.052" rgba="0.22 0.34 0.52 1"/></body>
    <body name="obs_1" mocap="true" pos="3.0 3.2 -0.5"><geom name="obs_1_geom" type="box" size="0.016 0.024 0.045" rgba="0.42 0.26 0.24 1"/></body>
    <body name="obs_2" mocap="true" pos="3.0 3.4 -0.5"><geom name="obs_2_geom" type="cylinder" size="0.018 0.044" rgba="0.24 0.42 0.32 1"/></body>
  </worldbody>
</mujoco>
"""
    xml_path = out_dir / f"scene_{obj_cfg['name']}.xml"
    xml_path.write_text(scene_xml, encoding="utf-8")
    return xml_path


def main() -> None:
    ap = argparse.ArgumentParser(description="V2 多物体开放词汇泛化评测（6 类物体）")
    ap.add_argument("--segmenter", default="saliency", help="saliency 或 remote")
    ap.add_argument("--seg-url", default="http://192.168.136.1:8522/segment")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--rot-err-deg", type=float, default=5.0)
    ap.add_argument("--trans-err-mm", type=float, default=15.0)
    ap.add_argument("--robots-dir", default=str(Path.home() / "piper_mujoco" / "sim_uou" / "robots" / "piper"))
    ap.add_argument("--only-obj", default="", help="仅运行单个物体（供独立 OSMesa 子进程调用）")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "v2_multi_object"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 未指定 --only-obj 时，按物体派发独立子进程，彻底避免 OSMesa 同进程多上下文花屏
    if not args.only_obj:
        import subprocess
        t_all = time.perf_counter()
        all_recs: list[dict[str, Any]] = []
        for obj_cfg in MULTI_OBJECTS:
            cmd = [
                sys.executable, __file__,
                "--segmenter", args.segmenter,
                "--seg-url", args.seg_url,
                "--n-seeds", str(args.n_seeds),
                "--rot-err-deg", str(args.rot_err_deg),
                "--trans-err-mm", str(args.trans_err_mm),
                "--robots-dir", args.robots_dir,
                "--out-dir", str(out_dir),
                "--only-obj", obj_cfg["name"],
            ]
            subprocess.run(cmd, check=True)
            part_p = out_dir / f"part_{obj_cfg['name']}.json"
            if part_p.exists():
                all_recs.extend(json.loads(part_p.read_text(encoding="utf-8")))
        summary_json = out_dir / "multi_object_results.json"
        summary_json.write_text(json.dumps(all_recs, indent=2, ensure_ascii=False), encoding="utf-8")
        total_ok = sum(1 for r in all_recs if r["success"])
        print(f"\n总计: {total_ok}/{len(all_recs)} ({100.0*total_ok/max(len(all_recs),1):.1f}%) | 总耗时 {time.perf_counter()-t_all:.1f}s")
        print(f"结果已保存至: {summary_json}")
        return

    xml_dir = out_dir / "scenes"
    rse_calib = HoverRSECalibration.from_handeye(
        REAL_GEMINI2_R_CAM_CV2FLANGE, REAL_GEMINI2_T_CAM2FLANGE, REAL_GEMINI2_K, hover_z_m=0.080
    )

    records: list[dict[str, Any]] = []
    targets = [o for o in MULTI_OBJECTS if o["name"] == args.only_obj]
    for obj_cfg in targets:
        xml_path = build_object_scene_xml(Path(args.robots_dir), obj_cfg, xml_dir)
        backend = TrackedSimBackend(xml_path)
        # 针对细小/球形物体（如 23mm 钢球、25mm 塑料管、30mm 玻璃球）适配夹爪压紧闭合宽度
        close_mm = float(obj_cfg.get("grip_close_mm", 22.0))
        if close_mm != 22.0:
            from sim.sim_backend import MM_TO_M
            def _custom_grip_close(_b=backend, _c=close_mm) -> None:
                g0 = _b._grip_cmd_mm
                _b._grip_cmd_mm = _c
                n = int(0.6 / _b.dt)
                for i in range(n + 1):
                    a = i / n
                    _b.data.ctrl[6] = (g0 * (1.0 - a) + _c * a) * MM_TO_M
                    _b._sim_step()
                for _ in range(int(0.3 / _b.dt)):
                    _b._sim_step()
            backend.grip_close = _custom_grip_close  # type: ignore[method-assign]
        sensor = SimGemini2Sensor(backend.model, backend.data, noise_scale=1.0, seed=0)
        seg = build_segmenter(spec=args.segmenter, prompt=obj_cfg["prompt"], seg_url=args.seg_url)

        ok_cnt = 0
        xy_errs = []
        for s in range(args.n_seeds):
            rng = np.random.default_rng(2026 + s * 37 + len(obj_cfg["name"]))
            obj_xyz = np.array([rng.uniform(0.24, 0.31), rng.uniform(-0.07, 0.07), 0.002], dtype=np.float64)
            obj_yaw_deg = float(rng.uniform(-80.0, 80.0))

            axis = rng.normal(size=3)
            axis /= max(float(np.linalg.norm(axis)), 1e-9)
            R_init = REAL_GEMINI2_R_CAM_CV2FLANGE @ so3_exp(axis * math.radians(args.rot_err_deg))
            d_dir = rng.normal(size=3)
            d_dir /= max(float(np.linalg.norm(d_dir)), 1e-9)
            t_init = REAL_GEMINI2_T_CAM2FLANGE + d_dir * (args.trans_err_mm / 1000.0)

            backend.reset_scene(obj_xyz, yaw_deg=obj_yaw_deg, obstacles=[])
            backend.R_cam2flange = R_init.copy()
            backend.t_cam2flange = t_init.copy()
            backend.reset_travel_metrics()
            sensor.reset_rng(seed=s * 31 + 7, noise_scale=1.0, calib_pos_bias_m=None)
            calibrator = OnlineHandEyeCalibrator(
                R_cam2flange_init=R_init,
                t_cam2flange_init=t_init,
                table_z_m=backend.table_z_m,
                obj_center_height_m=float(obj_cfg["obj_h_m"]),
            )
            gt_pos, gt_yaw_deg = backend.duck_gt_pose()
            res = run_approach_calib_policy(
                method="V2_ApproachCalib",
                scenario=obj_cfg["name"],
                seed=s,
                backend=backend,
                sensor=sensor,
                calibrator=calibrator,
                gt_pos=gt_pos,
                gt_yaw_deg=float(gt_yaw_deg),
                gt_R_c2f=REAL_GEMINI2_R_CAM_CV2FLANGE,
                gt_t_c2f=REAL_GEMINI2_T_CAM2FLANGE,
                force_rgb_only=bool(obj_cfg["force_glare"]),
                rse_calib=rse_calib,
                segmenter=seg,
                target_prompt=obj_cfg["prompt"],
            )
            ok_cnt += int(res.success)
            xy_errs.append(float(res.pos_err_mm))
            rec = {
                "object": obj_cfg["name"],
                "prompt": obj_cfg["prompt"],
                "segmenter": seg.name,
                "seed": s,
                "success": bool(res.success),
                "failure_mode": res.failure_mode,
                "mode_used": res.extra.get("mode_used", ""),
                "n_views": int(res.n_views),
                "pos_err_mm": float(res.pos_err_mm),
                "yaw_err_deg": float(res.yaw_err_deg),
                "rse_triggered": bool(res.extra.get("rse_triggered", False)),
            }
            records.append(rec)
            print(
                f"[{obj_cfg['name']:16s} s={s}] ok={int(res.success)} mode={rec['mode_used']:18s} "
                f"views={res.n_views} xy={res.pos_err_mm:.1f}mm yaw={res.yaw_err_deg:.1f}° ({res.failure_mode})"
            )

        print(
            f"==> {obj_cfg['name']}: 成功率 {ok_cnt}/{args.n_seeds} ({100.0*ok_cnt/args.n_seeds:.1f}%) | "
            f"平均 XY 误差 {np.mean(xy_errs):.1f} mm"
        )
        (out_dir / f"part_{obj_cfg['name']}.json").write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()

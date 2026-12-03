#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3 离线安全回归测试（零硬件连接、不动真机）：
用 MuJoCo 画面 + MockPiperArm 验证 real_backend.py 和 run_active_grasp_real.py 的
全部运行模式（dry-run / hover-only / grasp）及异常回零安全铁律。
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ["MUJOCO_GL"] = "osmesa"

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.kinematics import ZERO_Q_DEG, fk_flange, fk_tip, set_dh_offset, solve_flange_ik
from real.real_backend import RealRobotBackend, load_real_calibration
from real.run_active_grasp_real import run_real_pipeline
from sim.sim_backend import (
    REAL_GEMINI2_R_CAM_CV2FLANGE,
    REAL_GEMINI2_T_CAM2FLANGE,
    SimGemini2Sensor,
    SimRobotBackend,
    build_active_scene_xml,
)


class MockPiperArm:
    """模拟 ~/piper_rl/piper_arm.py 接口，将运动同步映射到 MuJoCo 后端用于零风险离线验证。"""

    def __init__(self, sim_backend: SimRobotBackend) -> None:
        self.sim = sim_backend
        self.table_z_m = 0.0
        self.enabled = False
        self.disable_at_zero_ok = False
        self.move_history: list[np.ndarray] = []

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        q = self.joints_deg()
        if float(np.max(np.abs(q - ZERO_Q_DEG))) > 2.0:
            raise AssertionError(f"安全违规！在非零位 {np.round(q, 1)} 调用了 disable()！")
        self.disable_at_zero_ok = True
        self.enabled = False

    def is_enabled(self):
        return self.enabled, [self.enabled] * 6

    def joints_deg(self) -> np.ndarray:
        return self.sim.joints_deg()

    def fk_flange(self, q_deg):
        t, R = fk_flange(q_deg)
        return t, R, np.zeros(3)

    def fk_tip(self, q_deg):
        return fk_tip(q_deg)

    def _traj_safe(self, q0, q1):
        for i in range(21):
            tau = i / 20.0
            s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
            q = q0 + (q1 - q0) * s
            tip = fk_tip(q)
            if tip[2] < self.table_z_m + 0.005:
                raise RuntimeError(f"模拟指尖撞桌: tip_z={tip[2]:.4f}")

    def movej(self, q_deg, T=2.0, speed=25, check=True, peak_dps=28.0):
        assert self.enabled, "安全违规！未使能就调用了 movej"
        assert peak_dps <= 55.0, f"安全违规！peak_dps={peak_dps} 超限"
        if check:
            self._traj_safe(self.joints_deg(), q_deg)
        self.sim.movej(q_deg, T=0.5, grip_mm="hold")
        self.move_history.append(np.asarray(q_deg, float).copy())

    def go_zero(self, T=2.5, speed=25, tol_deg=1.5):
        self.sim.movej(ZERO_Q_DEG, T=1.4, grip_mm=70.0)
        for _ in range(int(0.6 / self.sim.dt)):
            self.sim._sim_step()
        qf = self.joints_deg()
        if float(np.max(np.abs(qf - ZERO_Q_DEG))) > tol_deg:
            raise RuntimeError(f"Mock go_zero 未收敛: {np.round(qf, 2).tolist()}")

    def grip_open(self, mm=70):
        self.sim.grip_open(float(mm))

    def grip_close_force(self, effort=1200):
        self.sim.grip_close()

    def grip_status_mm(self) -> float:
        ok, _ = self.sim.verify_lifted()
        return 24.0 if ok else 0.5


class MockSensorAdapter:
    def __init__(self, sim_sensor: SimGemini2Sensor) -> None:
        self._s = sim_sensor

    def flush(self, n: int = 3) -> None:
        pass

    def capture(self, q_deg: np.ndarray, T_cam2base: np.ndarray):
        return self._s.capture(q_deg, T_cam2base)

    def close(self) -> None:
        pass


def main() -> None:
    # 0) 校验默认恢复后的 640x480 抓鸭验证版标定（std<=1.2mm, DH1）+ 备用 DH0 FK/IK 与固件实测点一致 (<0.05mm)
    calib_real = load_real_calibration()
    assert calib_real["dh_is_offset"] == 1 and calib_real["he_origin_std_mm"] < 1.3
    assert abs(calib_real["table_z_m"] - 0.004378) < 1e-4
    set_dh_offset(0)
    q_diag = np.array([0.12, 0.528, -0.541, 1.918, 20.28, 1.294], dtype=float)
    t_fk, R_fk = fk_flange(q_diag)
    t_fw = np.array([0.05235, 0.001165, 0.174184], dtype=float)
    err_fw_mm = float(np.linalg.norm(t_fk - t_fw) * 1000.0)
    assert err_fw_mm < 0.05, f"DH0 FK 与固件实测点偏差过大: {err_fw_mm:.3f}mm"
    q_ik = solve_flange_ik(t_fk, R_fk, q_seed=q_diag + np.array([3.0, 4.0, -4.0, 2.0, -3.0, 2.0]))
    assert q_ik is not None
    print(f"[PASS 0/4] 默认640x480抓鸭验证标定 {calib_real['calib_version']} 加载通过 (std={calib_real['he_origin_std_mm']:.2f}mm)，备用DH0误差 {err_fw_mm:.4f}mm")

    # 1~3) MuJoCo 仿真场景 (duck_active_scene.xml) 采用仿真相机自身外参与桌面 z=0 做流程安全回归
    calib_sim = dict(calib_real)
    calib_sim["R_cam2flange"] = REAL_GEMINI2_R_CAM_CV2FLANGE.copy()
    calib_sim["t_cam2flange"] = REAL_GEMINI2_T_CAM2FLANGE.copy()
    calib_sim["table_z_m"] = 0.0
    calib_sim["dh_is_offset"] = 1
    calib_sim["calib_version"] = "mujoco_sim_aligned_dh1"
    set_dh_offset(1)

    src_robots = Path.home() / "piper_mujoco" / "sim_uou" / "robots" / "piper"
    scene_xml = build_active_scene_xml(src_robots, ROOT / "sim" / "duck_active_scene.xml")
    sim_b = SimRobotBackend(scene_xml)
    sim_s = SimGemini2Sensor(sim_b.model, sim_b.data, seed=7)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)

        # 1) 测试 dry-run：必须 0 运动、不使能、输出合法 NBV
        sim_b.reset_scene(np.array([0.28, 0.0, 0.002]), yaw_deg=40.0, obstacles=[])
        sim_b.movej(calib_sim["scan_joints_deg"], T=0.5, grip_mm=70.0)
        mock_arm = MockPiperArm(sim_b)
        rb = RealRobotBackend(calib_sim, dry_run=True, arm_instance=mock_arm)
        res_dry = run_real_pipeline(
            mode="dry-run", method="B4_Ours", calib=calib_sim, can_port="can0",
            rgbd_url=None, peak_dps=28.0, speed_pct=25, effort=1200,
            enable_yaw_align=True, out_dir=out_dir,
            backend_override=rb, sensor_override=MockSensorAdapter(sim_s), skip_confirm=True,
        )
        assert res_dry["success"] and len(mock_arm.move_history) == 0 and not mock_arm.enabled
        print("[PASS 1/3] dry-run 离线测试通过（零运动、零使能、成功规划 NBV）")

        # 2) 测试 hover-only（开启悬停 RGB 自参考 RSE 闭环拉中）：主动换视角 + RSE拉中 + 安全悬停 + 回零失能
        sim_b.reset_scene(np.array([0.28, -0.04, 0.002]), yaw_deg=55.0, obstacles=[])
        mock_arm = MockPiperArm(sim_b)
        rb = RealRobotBackend(calib_sim, dry_run=False, arm_instance=mock_arm)
        res_hov = run_real_pipeline(
            mode="hover-only", method="B4_Ours", calib=calib_sim, can_port="can0",
            rgbd_url=None, peak_dps=28.0, speed_pct=25, effort=1200,
            enable_yaw_align=True, out_dir=out_dir, enable_rse=True, rse_calib_path=None,
            backend_override=rb, sensor_override=MockSensorAdapter(sim_s), skip_confirm=True,
        )
        assert res_hov["success"] and mock_arm.disable_at_zero_ok and res_hov["n_views"] >= 2
        assert res_hov.get("rse_final_err_mm", 99.0) <= 3.5, f"RSE 未收敛: {res_hov}"
        print(f"[PASS 2/3] hover-only + 悬停RSE 离线测试通过 (初始偏心 {res_hov.get('rse_init_err_mm')}mm -> 最终 {res_hov.get('rse_final_err_mm')}mm)")

        # 3) 测试 grasp（开启悬停 RGB 自参考 RSE 闭环拉中）：看 RSE 如何把初始 10mm+ 偏心直接拉进正中并一次抓起！
        sim_b.reset_scene(np.array([0.29, 0.03, 0.002]), yaw_deg=-45.0, obstacles=[])
        mock_arm = MockPiperArm(sim_b)
        rb = RealRobotBackend(calib_sim, dry_run=False, arm_instance=mock_arm)
        res_grp = run_real_pipeline(
            mode="grasp", method="B4_Ours", calib=calib_sim, can_port="can0",
            rgbd_url=None, peak_dps=28.0, speed_pct=25, effort=1200,
            enable_yaw_align=True, out_dir=out_dir, enable_rse=True, rse_calib_path=None,
            backend_override=rb, sensor_override=MockSensorAdapter(sim_s), skip_confirm=True,
        )
        assert res_grp["success"] and mock_arm.disable_at_zero_ok
        print(f"[PASS 3/3] grasp + 悬停RSE 全流程通过 (初始偏心 {res_grp.get('rse_init_err_mm')}mm -> 最终 {res_grp.get('rse_final_err_mm')}mm, 一次抓起放回!)")

    sim_s.close()
    print("\n=== 全部真机代码离线安全回归测试通过！ ===")


if __name__ == "__main__":
    main()

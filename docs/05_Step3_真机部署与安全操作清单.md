# Step 3 真机部署与安全操作清单

> 对应代码：[real_backend.py](../real/real_backend.py) · [run_active_grasp_real.py](../real/run_active_grasp_real.py) · [test_real_offline.py](../real/test_real_offline.py)
> Ubuntu 同步路径：`/home/ubuntu2204/piper_active_grasp/real/`

---

## 1. 内置安全边界（全部代码硬保护）

| 安全项 | 默认硬约束 | 说明 |
| :--- | :--- | :--- |
| 关节峰值速度 | 默认 `peak_dps = 38.0 °/s`（≈ `0.66 rad/s < 1.0 rad/s` 安全天花板），硬上限 `55.0 °/s` | 配合 `piper_arm.py` 五次多项式平滑插值、连续下降零停顿与四层跟踪看门狗 |
| 主动视角幅度 | 默认 `max_joint_step_deg = 28°` + 首眼 RGB 射线桌面粗定位 + 后续观察位入画/避指尖硬约束（`u∈[90,550], v∈[65,325]`） | 全流程严格精简为 **2~3 个观察位**（高位初扫 + 1 次视野受限小角度互补 + 悬停 `+80mm` RGB 闭环拉中），杜绝盲扫或目标出画 |
| 关节与腕部限位 | `\|j5\| ≤ 67.0°`（固件硬限 `±70°` 留 3° 余量）、`\|j6\| ≤ 120°` | 杜绝固件静默钳位导致末端偏移 |
| 指尖碰桌硬闸门 | 全轨迹 60 点预检指尖距桌面 `≥ 6 mm` | 沿用 `TOOL_TIP_M = 0.130 m` 口径，绝不以法兰高度替代指尖 |
| 手眼标定质量门控 | 默认使用经过 640×480 去畸变流 + 真机抓鸭验证的高精度标定 `measured_20261016_640x480`（`std = 1.17 mm`, `range = 6.53 mm`, `table_z = 4.38 mm`） | 启动自动校验内参 `K` 与标定质量门控；方案 B 重标定后可通过 `--handeye-json` 无缝切换至新版 `DH0` 标定 |
| 无阻塞心跳保护 | 仅启动前在零位确认一次 `yes`，抬臂后全程无 `input()` 阻塞 | 防止悬空等待触发心跳超时或电机热保护 |
| 防坠落回零铁律 | `finally` + `SIGINT` / `SIGTERM` 自动执行 `retract_home → go_zero (<1.5°) → disable` | 回零失败则**保持使能冻结**，绝不在弯折位失能 |

---

## 2. 上机前准备（每次上电必做）

### 步骤 A：Windows 主机启动 Orbbec Gemini 2 RGB-D 服务
在 Windows 确认 `rgbd_stream_host.py` 正在运行（端口 `8521`，可用原 `start_rgbd_host.ps1`）。

### 步骤 B：Ubuntu 激活 CAN0 并做关节单位快检
```bash
sudo ip link set can0 down
sudo ip link set can0 up type can bitrate 1000000
~/piper_env/bin/python ~/piper_rl/tmp_joint_unit_check.py
```
> 若机械臂上次异常停在半空，先运行 `~/piper_env/bin/python ~/piper_rl/recover_lift.py` 安全收回零位。

---

## 3. 四档渐进安全上线流程（务必由低到高依次通过）

> 桌面放置目标物（小黄鸭或黄色细长盒）于基座前方半径 **`r ∈ [180, 380] mm`** 区域内，操作员**手放急停旁**。

### 第 1 档：`camera-only`（不连 CAN、不动臂，只验证视觉与深度）
```bash
~/piper_env/bin/python ~/piper_active_grasp/real/run_active_grasp_real.py --mode camera-only
```
* **核对要点**：确认输出 `valid=True`、`depth_cov > 0.70`，并查看 `~/piper_active_grasp/results/real_eval/shots/` 下的预览图。

### 第 2 档：`dry-run`（只读 CAN 姿态 + 跑 NBV 与 4-DoF 规划，不使能、不挥臂）
```bash
~/piper_env/bin/python ~/piper_active_grasp/real/run_active_grasp_real.py --mode dry-run
```
* **核对要点**：确认能正常解出 `dry_run_nbv` 互补视角与合理的 `dry_run_grasp_xyz_mm`、`dry_run_open_yaw_deg`（全程机械臂保持不动）。

### 第 3 档：`hover-only`（首次真机运动必跑！主动换视角 + 悬停对中，不下压合爪）
```bash
~/piper_env/bin/python ~/piper_active_grasp/real/run_active_grasp_real.py --mode hover-only --method B4_Ours
```
* **核对要点**：
  1. 观察高位初扫 → 主动选互补视角 → `+80 mm` 门控复测 → `+50 mm` 悬停全过程是否平稳无急抖；
  2. 在 `+50 mm` 悬停 2.5 秒期间**目检**：夹爪中心是否正对目标中心、两指开合方向是否对准目标窄边；
  3. 确认结束自动回直立零位并打印 `[安全回零] 已独立确认到达直立零位并安全失能`。

### 第 4 档：`grasp`（完整闭环抓放 + 真机 A/B 对照实验）
```bash
# 运行本方案（主动多视角 + 门控 + 4-DoF 偏航对齐）
~/piper_env/bin/python ~/piper_active_grasp/real/run_active_grasp_real.py --mode grasp --method B4_Ours

# 运行原方案对照（仅正上方 +80mm 单次复测，固定偏航）
~/piper_env/bin/python ~/piper_active_grasp/real/run_active_grasp_real.py --mode grasp --method B2_FixedHover
```
* 如抓圆对称物体想先禁用 `joint6` 偏航旋转，可加 `--fixed-yaw`；
* 每次运行会自动记录至 `~/piper_active_grasp/results/real_eval/real_trials.jsonl`，并保存每一视角 RGB+深度双联图至 `shots/`。

---

## 4. 插槽 A：悬停 RGB 自参考闭环拉中（RSE，已启用）
为彻底消除手眼标定残差与运动学偏置带来的数毫米偏心，主程序默认在抓点正上方 **`+80 mm`** 执行 1~3 步纯 RGB 闭环拉中（不依赖近距深度，不受白桌反光黑洞影响）：
1. **一次性 25 秒自动自标定（强烈建议首测前跑一次）**：将小黄鸭放在基座正前方桌面（280~350 mm），手放急停旁执行：
   ```bash
   ~/piper_env/bin/python ~/piper_active_grasp/real/calibrate_hover_rse.py
   ```
   机械臂自动轻夹并松开小黄鸭完成物理居中，随后抬升至 `+80 mm` 自动记录夹爪真实中心参考像素与 2-nudge 实测雅可比至 `config/hover_rse_calib.json`（全程无抬臂阻塞，自动回零失能）。
2. 如需与纯 V1 做 A/B 对比，在 `run_active_grasp_real.py` 后附加 `--no-rse` 即可。
3. **远期可选扩展**：若希望在下降过程中抗手推动态移动，再启用预留**插槽 B（切入点三：10~15 Hz 4-DoF 连续视觉伺服）**。

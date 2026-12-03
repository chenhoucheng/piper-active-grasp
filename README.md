# Piper Active Grasp (`piper-active-grasp`)

面向 **AgileX Piper（6-DoF）单臂 + 腕部眼在手 Orbbec Gemini 2 RGB-D 相机** 的 **主动视角修正与悬停纯 RGB 自参考闭环抓取（Sim-to-Real）** 系统。

<p align="center">
  <img src="assets/real-cover.jpg" alt="AgileX Piper 真机主动视角修正与抓取实拍" width="88%">
</p>

---

## 核心动机与亮点

单臂眼在手（Eye-in-Hand）抓取在真实桌面环境中存在三大工程痛点：
1. **遮挡与姿态模糊**：单一固定俯视角难以避开前景障碍物，且对非对称/细长物体的偏航朝向估计不稳定；
2. **强光与反光致深度失效**：实验室窗边强阳光直射白桌时，结构光 RGB-D 深度图出现大面积空洞，常规纯深度方案直接失效；
3. **近距深度盲区（< 100 mm）与外参累积残差**：夹爪临近目标时深度不可用，依赖手眼标定开环下探容易产生 10–25 mm 偏抓。

本项目采用 **三层解耦 Sim-to-Real 架构**（`core/` 硬件无关核心算法 + `sim/` MuJoCo 仿真基准 + `real/` Piper 真机与安全互锁），在仿真与真机之间零改动复用核心规划与感知逻辑：

- **强光鲁棒感知**：首视角优先使用 RGB-D；当强光导致深度覆盖失效时，自动无缝退化为 **RGB 射线-桌面相交粗定位**，跳过盲目备选扫描；同时过滤夹爪空中假深度干扰。
- **物理与视野约束的小角度 NBV**：在 Piper 腕部 `|j5| ≤ 67°` 软限位、低拧腕惩罚、单步最大关节角变动 `≤ 28°`、图像安全区与夹爪手指避让约束下，仅需 **2 个视角**即可完成互补观测，结合各向异性协方差 3D 融合与 4-DoF PCA 短轴偏航对齐。
- **悬停 +80 mm 纯 RGB 自参考闭环（RSE）**：脱离近距失效的深度图与外参绝对误差，基于 8 秒定点非阻塞自标定得到的夹爪中心像素参考点 `uv_ref` 与 2-Nudge 经验雅可比（正交方向误差 0.9° / 0.3°），**1–2 步内将 22–26 mm 初始偏差收敛至亚毫米级（0.39–0.85 mm）**。
- **硬件级安全互锁**：强制 `peak_dps = 38°/s` 限速、60 点五次多项式插值与全程指尖离桌净空 `≥ 6 mm` 预检、50 Hz 非阻塞位姿保持、任意异常或退出均强制 `retract_home → go_zero (< 1.5°) → disable()` 防坠落保护。

---

## 真机闭环实拍效果

### 1. 悬停 +80 mm 纯 RGB 自参考闭环三步收敛（`26.0 mm → 3.2 mm → 0.8 mm`）

<p align="center">
  <img src="assets/real-rse-convergence.jpg" alt="真机悬停纯 RGB RSE 三步收敛实拍" width="100%">
</p>

### 2. 强阳光直射下的小角度互补视角（RGB 与 Depth 对比）

<p align="center">
  <img src="assets/real-nbv-rgbd.jpg" alt="强阳光直射下小角度 NBV RGB 与 Depth 对照" width="95%">
</p>

### 3. 最新真机连续验证日志（`B4_Ours` + 悬停 RSE）

| 运行 ID | 模式 | 视角数 | 遮挡恢复 | RSE 初偏差 | RSE 收敛残差 | 夹爪闭合指距 | 单次周期 | 结果 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `20261203_125830` | `hover-only` | 2 | 0 | 22.73 mm | **0.39 mm (1.0 px)** | — | **21.27 s** | 成功 |
| `20261203_125919` | `grasp` | 2 | 0 | 26.00 mm | **0.84 mm (2.3 px)** | 27.0 mm | **29.87 s** | 成功 |
| `20261203_130027` | `grasp` | 2 | 0 | 24.49 mm | **0.85 mm (2.3 px)** | 26.7 mm | **32.71 s** | 成功 |

> 注：以上完整抓取周期已包含「扫描 → 小角度 NBV → 悬停 RSE 闭环 → 落抓抬起 → 原位放回 → 平滑回直立零位（误差 `0.02°–0.05°`）」，较早期 58.67 s 大摆幅版本提速约 49%。完整日志见 [results/real_eval/real_trials.jsonl](results/real_eval/real_trials.jsonl)。

---

## MuJoCo 384 轮配对仿真消融结果

在 MuJoCo 离线物理仿真中对齐实机 Gemini 2 相机畸变/盲区模型与 Piper 关节限位，使用相同随机种子对 4 组基线（`B1_SingleView`、`B2_FixedHover`、`B3_FixedMultiView`、`B4_Ours`）进行两阶段共 **384 轮**配对消融：

| 评测基准 | 方法 | 综合成功率 | 物理可达成功率 | XY 均值误差 | Yaw 均值误差 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **标准小黄鸭基准** (T1–T4, N=192) | `B1_SingleView` | 81.2% | — | — | — |
| | `B2_FixedHover` | 93.8% | — | — | — |
| | `B3_FixedMultiView` | 75.0% | — | — | — |
| | **`B4_Ours` (Active)** | **95.8%** | — | **7.7 mm** | **3.4°** |
| **高难细长体与重遮挡基准** (H1–H4, N=192) | `B1_SingleView` | 18.8% | 23.1% | 15.7 mm | 46.8° |
| | `B2_FixedHover` | 25.0% | 30.8% | 10.9 mm | 46.8° |
| | `B3_FixedMultiView` | 58.3% | 71.8% | 9.5 mm | 4.3° |
| | **`B4_Ours` (Active)** | **79.2%** | **97.4%** | **5.1 mm** | **2.3°** |

<p align="center">
  <img src="results/step2_hard_eval/figures/fig1_success_rate_comparison.png" alt="高难基准四组策略成功率对比" width="90%">
</p>
<p align="center">
  <img src="results/step2_hard_eval/figures/fig2_error_boxplots.png" alt="XY 与 Yaw 误差箱线图对比" width="90%">
</p>
<p align="center">
  <img src="results/step2_hard_eval/figures/fig3_failure_mode_breakdown.png" alt="结果与失败归因堆叠分布" width="90%">
</p>

---

## 目录结构

```text
piper-active-grasp/
├── assets/                          # README 展示图（实机封面、RSE 三步收敛、强光 NBV 对照）
├── config/
│   ├── handeye_measured_20261016_dh1.json  # 640x480 实测验证手眼标定（RMS 1.17 mm）
│   └── hover_rse_calib.json                # 悬停 +80 mm 纯 RGB 自参考标定与经验雅可比
├── core/                            # 硬件无关算法核心（仿真与真机零改动共用）
│   ├── types.py                     # 统一传感器与机械臂抽象接口
│   ├── kinematics.py                # Piper 6-DoF 解析 IK、4-DoF 抓姿与 j5 软限位
│   ├── perception.py                # RGB-D/纯 RGB 射线粗定位、空中假深度过滤与质量评分
│   ├── estimator.py                 # 各向异性协方差 3D 融合与 2D PCA 偏航估计
│   ├── nbv_planner.py               # j5 / 视野 / 夹爪避让约束小角度 NBV 规划器
│   ├── rse_servo.py                 # 悬停纯 RGB 自参考闭环（RSE）伺服模块
│   ├── executor.py                  # 稳定性门控、180° 对称偏航优选与防撞执行器
│   └── fsm.py                       # B1~B4 统一评测状态机
├── sim/                             # MuJoCo 离线仿真与消融评测
│   ├── sim_backend.py               # 标准桌面场景与 Gemini 2 盲区/噪声仿真传感器
│   ├── hard_backend.py              # 高难细长体/重遮挡/悬垂/紧堆叠仿真后端
│   ├── eval_benchmark.py            # 标准 192 轮配对评测脚本
│   ├── eval_hard_benchmark.py       # 高难 192 轮配对评测脚本
│   └── plot_hard_results.py         # 消融统计与高清图表生成脚本
├── real/                            # AgileX Piper + Orbbec Gemini 2 真机部署层
│   ├── real_backend.py              # 真机安全封装、标定校验、帧抖动重试与防坠落回零
│   ├── calibrate_hover_rse.py       # 8 秒定点非阻塞悬停 RSE 自标定脚本
│   ├── run_active_grasp_real.py     # 四档分级安全主程序（camera-only / dry-run / hover-only / grasp）
│   └── test_real_offline.py         # 无需上电的真机适配层离线回归测试
├── probes/                          # Step 1 可达域扫描与相机/标定摸底诊断脚本
├── docs/                            # 总体方案与各阶段详细实验/安全操作报告（01~05）
├── results/                         # 标定审计、384 轮仿真日志、高清图表与真机实测记录
├── requirements.txt
└── LICENSE
```

---

## 快速上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 离线回归测试（无需连接真实机械臂）

```bash
python real/test_real_offline.py
```

### 3. 运行 MuJoCo 配对消融评测

```bash
# 标准小黄鸭基准（T1~T4 x B1~B4）
MUJOCO_GL=osmesa python sim/eval_benchmark.py

# 高难细长体与强遮挡基准（H1~H4 x B1~B4）并生成统计图
MUJOCO_GL=osmesa python sim/eval_hard_benchmark.py
python sim/plot_hard_results.py
```

### 4. 真机分级部署（Ubuntu 22.04 + `can0` 1 Mbps）

真机运行严格遵循由轻到重的安全验证顺序，需先在 CAN 接口激活并确认手眼标定与 Gemini 2 RGB-D 流在线：

```bash
# Step A: 首次部署或相机微调后，执行 8 秒定点悬停 RSE 自标定
python real/calibrate_hover_rse.py

# Step B: 仅测视觉感知与手眼投影（不上电、不运动）
python real/run_active_grasp_real.py --mode camera-only

# Step C: 只读连接 CAN 并执行全路径 IK 与指尖防撞预检（不上电）
python real/run_active_grasp_real.py --mode dry-run

# Step D: 悬停空跑验证（完整执行 NBV + 悬停 RSE 闭环拉中，不下落抓物）
python real/run_active_grasp_real.py --mode hover-only --method B4_Ours

# Step E: 完整实体抓取、抬起展示、放回并安全回零失能
python real/run_active_grasp_real.py --mode grasp --method B4_Ours
```

---

## 阶段详细文档

- [01_主动视角修正抓取总体方案_V1.md](docs/01_主动视角修正抓取总体方案_V1.md)
- [02_Step1_物理可行域与相机对齐摸底报告.md](docs/02_Step1_物理可行域与相机对齐摸底报告.md)
- [03_Step2_MuJoCo四组基线消融实验报告.md](docs/03_Step2_MuJoCo四组基线消融实验报告.md)
- [04_Step2.5_严苛细长物体与强遮挡消融报告.md](docs/04_Step2.5_严苛细长物体与强遮挡消融报告.md)
- [05_Step3_真机部署与安全操作清单.md](docs/05_Step3_真机部署与安全操作清单.md)

---

## License

本项目采用 [MIT License](LICENSE) 开源。

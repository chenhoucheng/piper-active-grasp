# Step 2.5 严苛细长物体与强遮挡工况消融实验汇总

总评测轮数：**192** 轮（目标 `112×30×42 mm` 细长物体，配对随机种子，OSMesa 对齐实机 Gemini 2 + `<100 mm` 盲区）。

## 1. 各工况抓取成功率对比 (%)

| 工况 | B1_SingleView | B2_FixedHover (原方案) | B3_FixedMultiView | **B4_Ours (主动视角+门控+4-DoF)** |
| :--- | :---: | :---: | :---: | :---: |
| H1_Elongated | 16.7% | 16.7% | 91.7% | **100.0%** |
| H2_HeavyOccl | 25.0% | 25.0% | 58.3% | **75.0%** |
| H3_Overhang | 16.7% | 33.3% | 58.3% | **58.3%** |
| H4_TightClutter | 16.7% | 25.0% | 25.0% | **83.3%** |
| **全工况总计** | **18.8%** | **25.0%** | **58.3%** | **79.2%** |

## 2. 精度、主动恢复与效率统计（全工况均值）

| 方法 | 总成功率 | 平均 XY 误差 (mm) | 平均偏航误差 (°) | 平均观测次数 | 主动恢复触发次数 | 平均耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B1_SingleView | 18.8% | 15.7 | 46.8 | 1.00 | 0 | 1.57 |
| B2_FixedHover | 25.0% | 10.9 | 46.8 | 1.90 | 0 | 2.98 |
| B3_FixedMultiView | 58.3% | 9.5 | 4.3 | 1.75 | 0 | 2.75 |
| B4_Ours | 79.2% | 5.1 | 2.3 | 2.90 | 0 | 4.64 |

## 3. 失败归因分布

| 方法 | 归因分布 (`failure_mode: 次数`) |
| :--- | :--- |
| B1_SingleView | `yaw_miss`: 19, `xy_miss`: 11, `ok`: 9, `ik_unreachable`: 8, `slip_drop`: 1 |
| B2_FixedHover | `yaw_miss`: 24, `ok`: 12, `ik_unreachable`: 9, `xy_miss`: 2, `slip_drop`: 1 |
| B3_FixedMultiView | `ok`: 28, `ik_unreachable`: 18, `slip_drop`: 1, `xy_miss`: 1 |
| B4_Ours | `ok`: 38, `ik_unreachable`: 9, `slip_drop`: 1 |

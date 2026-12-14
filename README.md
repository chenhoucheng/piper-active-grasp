# Consistency-Gated Eye-in-Hand Grasping under Extrinsic Drift and Target Depth Failure (`piper-active-grasp`)

**手眼外参漂移与目标深度失效下的一致性门控抓取** — Official implementation, MuJoCo Common-Random-Number (CRN) benchmarks, and AgileX Piper real-world logs.

<p align="center">
  <img src="assets/framework-overview.png" alt="Consistency-Gated Three-Path Eye-in-Hand Grasping Framework" width="94%">
</p>

---

## Highlights

Wrist-mounted (eye-in-hand) RGB-D grasping degrades severely when **unmodeled hand-eye extrinsic drift** (from a few degrees up to $>130^\circ$ physical remounting) coincides with **target depth failure** (transparent glass or mirror-specular metal). This repository implements a unified **three-path consistency-gated grasping framework** that tightly couples global extrinsic recovery with target-depth-free hover-plane RGB servoing (**Hover RSE**):

1. **Target-Depth-Free Grasp Control Recovery from Recovered Extrinsics (Primary Contribution):**
   Recovers ${}^{e}\mathbf{T}_{c}$ globally from intact static background depth via **four-pose in-place tri-axial micro-rotations** + **closed-form Park-Martin $AX=XB$** ($[0^\circ, 178^\circ]$) + **bracket-anchored covariance-whitened Huber-LM** (with planar translation prior scaling $\mathbf{S}(N)$), and **analytically re-projects both** hover control parameters — reference pixel $\hat{\mathbf{u}}_{\text{ref}}$ and $2\times 2$ hover image Jacobian $\hat{\mathbf{J}}_{\text{hover}}$.
2. **Decoupled Stability vs. Equilibrium-Accuracy Mechanism:**
   Under a local $+80\,\text{mm}$ planar hover model, rotational mismatch in $\mathbf{J}_{\text{hover}}$ governs *whether* servoing converges ($|\Delta\phi| < \arccos(\gamma\eta/2) \approx 64.8^\circ$ at $\gamma=0.85$; unconditional divergence at $\ge 90^\circ$), whereas reference-pixel offset from residual extrinsic translation and tilt governs *where* it converges ($\Delta\mathbf{p}_{xy}^{\text{eq}} \approx \mathbf{P}_{xy}(\delta\mathbf{t} + \boldsymbol{\delta\theta}_e \times \mathbf{v}_0)$).
3. **Two-View Static-Scene Consistency Gating:**
   Computes bidirectional reprojection ($e_{\text{cons}}^{\text{px}}$, with RGB DLT fallback) and 3D stereo discrepancy ($e_{\text{cons}}^{\text{mm}}$, catching an $83\text{--}127\,\text{mm}$ specular false-depth trap on mirror steel) over two approach views to route execution cleanly:
   - **Path A (Calibrated Fast-Track):** 2-view direct grasp ($-67\%$ joint travel vs. fixed NBV, $-39\%$ vs. Always-RSE).
   - **Path B (Pure-RGB Hover RSE):** Zero-depth closed-loop centering inside the contraction basin without corrupting valid extrinsics (0/33 hardware false updates).
   - **Path C (Proactive Global Recovery):** Triggered at $e_{\text{cons}}^{\text{px}} \ge 60\,\text{px}$ when background depth is available (safe abort otherwise).

---

## Key Experimental Results

### 1. MuJoCo Benchmarks (1,335 Core Runs + 490 Diagnostic Controls)

<p align="center">
  <img src="assets/sim-mechanism-remount.png" alt="MuJoCo Mechanism Verification and Large-Angle Remount Stress Tests" width="96%">
</p>

| Benchmark Suite | Setting / Perturbation | Baseline | **Ours** | Significance |
| :--- | :--- | :--- | :--- | :---: |
| **Suite 1 (S1–S4, 320 trials)** | Calibrated / $6^\circ$/18 mm / 100% NaN | SingleView 40% (S2), NoRSE 50% (S4), NBV $711^\circ$ L1 | **100% / 100% / 95%**, **$-67\%$ L1 ($233^\circ$)** | $p = 0.0005$ (S2), $p = 0.0039$ (S4) |
| **Suite 3 (200 trials)** | Blind Causal Chain ($0^\circ\text{--}170^\circ$) | — | **200/200** consistent routing, **120/120** Path C pass | $\Delta\phi \to 0.11^\circ\text{--}0.18^\circ$, $\delta t \to 4.73\,\text{mm}$ |
| **Suite 4 (280 trials)** | Remount Sweep ($\ge 90^\circ$) | SingleView 0/50, LocalBA 0/50, StaticRSE 1/50 (2%) | **46/50 (92.0%)** | $p = 5.7 \times 10^{-14}$ |
| **Suite 5a (300 trials)** | $\ge 90^\circ$ + **100% Target NaN** (Duck) | Direct 0/100, GlobalPM w/o DynJ 4/100 (4%) | **85/100 (85.0%)**, TCP $13.7\,\text{mm}$ | $p = 8.3 \times 10^{-25}$ |
| **Suite 5b (200 trials)** | $\ge 90^\circ$ + **100% Target NaN** (Tight $\varnothing 56\,\text{mm}$ Sphere) | Direct 0/50, GlobalPM w/o DynJ 6/50 (12%) | **50/50 (100.0%)**, **TCP $4.4\,\text{mm}$** | $p = 1.1 \times 10^{-13}$ |
| **Broyden UVS Control (150 trials)** | Identical 50 Tight-Sphere CRN Seeds | Blind UVS 0/50; Near-Init + Stale $\mathbf{u}_{\text{ref}}$ **0/41 probed** (TCP $62.4\,\text{mm}$) | **50/50 (100.0%)** without any oracle | $p = 2.6 \times 10^{-21}$ |
| **Boundary Crossover (200 trials)** | 4-Step Budget ($30^\circ\text{--}60^\circ$) | Direct Path B: 30% ($52^\circ$), 5% ($60^\circ$) | Path C$\to$B: **85% ($52^\circ$)**, **85% ($60^\circ$)** | $p = 0.0034$ / $3.1 \times 10^{-5}$ |

### 2. Real-World Validation on AgileX Piper 6-DoF + Orbbec Gemini 2 (43 Formal Trials)

<p align="center">
  <img src="assets/real-snapshots-6grid.png" alt="Real-World AgileX Piper Four-Stage Drift Ladder and Depth-Free Grasping" width="96%">
</p>

| Stage / Perturbation | Target Object | `B1_SingleView` | **Ours** | Hover RSE Residual |
| :--- | :--- | :---: | :---: | :---: |
| **Stage 0:** Calibrated ($0^\circ$/0 mm) | Rubber Duck + $\varnothing 60\,\text{mm}$ Tennis Ball ($5\,\text{mm}$/side) | — | **9/9 (100%)** (Path A, 2.3 views) | — |
| **Stage 1:** Coherent $6^\circ$/18 mm | Rubber Duck ($35\text{--}42\,\text{mm}$ XY bias) | 1/5 (20.0%) | **5/5 (100%)** | $0.07\text{--}1.18\,\text{mm}$ |
| **Stage 2:** Physical $\sim 13^\circ$ Swivel | Rubber Duck (inside $64.8^\circ$ basin) | 1/3 (33.3%) | **5/5 (100%)** | $0.78\text{--}1.48\,\text{mm}$ |
| **Stage 3:** Physical $\sim 134^\circ$ Remount | Rubber Duck (beyond $90^\circ$ wall, Path C$\to$B) | 0/2 (0.0%) | **3/3 (100%)** (proof-of-concept) | $0.19\text{--}1.21\,\text{mm}$ |
| **Depth-Free Bonus** (+ $6^\circ$/18 mm) | 0%-Depth Glass ($\varnothing 30\,\text{mm}$) & Mirror Steel ($\varnothing 23\,\text{mm}$) | — | **5/5 (100%)** / **5/6 (83.3%)** | $0.44\text{--}1.36\,\text{mm}$ |
| **Overall Formal Hardware** | All 4 Stages + Depth-Free (**0/33 false extrinsic updates**) | **2/10 (20.0%)** | **32/33 (97.0%)** | **Mean $0.83\,\text{mm}$ ($n=23$)** |

---

## Repository Structure

```text
piper_active_grasp/
├── core/
│   ├── online_calib.py          # Two-view consistency, Park-Martin AX=XB, Huber-LM + S(N), commit gates
│   ├── rse_servo.py             # Pure-RGB Hover RSE controller, analytic u_ref & J_hover re-projection
│   ├── approach_planner.py      # Three-path routing (Path A / B / C) & 4-pose tri-axial excitation
│   ├── segmenter.py             # Unified open-vocabulary YOLOE-11s-seg & HSV target segmentation
│   ├── perception.py            # RGB-D quality assessment, glare/depth coverage diagnostics
│   ├── estimator.py             # Multi-view anisotropic 3D fusion
│   ├── executor.py              # Safe descent, parallel closure, lift verification & zero-park
│   ├── kinematics.py            # AgileX Piper 6-DoF FK/IK and vertical hover frame builders
│   └── tsai_lenz_baseline.py    # Classical Tsai-Lenz AX=XB baseline
├── sim/
│   ├── sim_backend.py           # MuJoCo Piper backend + SIM_MUJOCO_K pinhole RGB-D sensor
│   ├── eval_paper_benchmark.py  # Suite 1: S1/S2/S4 3-regime efficiency & drift benchmark
│   ├── eval_rse_convergence.py  # Suite 2: RSE contraction theory vs. MuJoCo ground truth
│   ├── eval_position_accuracy_suite.py  # Suites 3, 5a, 5b: blind causal chain, joint duck & tight sphere
│   ├── eval_large_angle_sweep.py        # Suite 4: 30°-170° large-angle remount ablations
│   ├── eval_micro_controls.py           # Diagnostic controls: boundary crossover & same-duck feature control
│   ├── eval_reviewer_supplements.py     # Diagnostic controls: mid-boundary, S(N) ablation, S_3D vs. DLT
│   └── eval_broyden_uvs_baseline.py     # Diagnostic control: 150-trial Broyden UVS 3-tier baseline
├── real/
│   ├── run_v2_approach_real.py  # Frozen-code real-world runner (AgileX Piper + Gemini 2 + YOLOE)
│   ├── real_backend.py          # Piper CAN SDK V2 driver with 38 deg/s speed cap & drop-proof homing
│   ├── calibrate_hover_rse.py   # <30 s offline self-calibration of hover u_ref & J_hover
│   └── seg_server_host.py       # Local YOLOE-11s-seg inference server (~33 ms/frame)
├── config/                      # Nominal hand-eye extrinsic & hover RSE calibration JSONs
├── results/
│   ├── paper_eval_n20/          # Complete MuJoCo JSONL logs for all simulation suites
│   └── real_eval/               # Complete 43-trial AgileX Piper formal hardware logs
└── assets/                      # Architecture, MuJoCo verification, and real-world figures
```

---

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
# For MuJoCo simulation suites:
pip install mujoco scipy
```

### 2. Reproducing MuJoCo Benchmarks

Set `DISPLAY=:0 MUJOCO_GL=glfw` (or `MUJOCO_GL=egl` headless) and point `--robots-dir` to your AgileX Piper MuJoCo model directory:

```bash
# Suite 5b: Tight-clearance Ø56 mm sphere (90°-170° + 100% target depth NaN)
python sim/eval_position_accuracy_suite.py --mode tight_sphere --robots-dir /path/to/piper

# Broyden UVS 150-trial paired baseline on identical CRN seeds
python sim/eval_broyden_uvs_baseline.py --seed-start 0 --seed-end 10 --robots-dir /path/to/piper --out results/paper_eval_n20/broyden_uvs_sphere_n150.jsonl

# Boundary crossover, S(N) ablation, and S_3D vs. DLT diagnostics
python sim/eval_reviewer_supplements.py --task sn_ablation --robots-dir /path/to/piper --out results/paper_eval_n20/ablation_sn_sphere_n100.jsonl
```

### 3. Real-World Deployment (AgileX Piper + Orbbec Gemini 2)

```bash
# 1) Optional <30 s hover reference self-calibration
python real/calibrate_hover_rse.py

# 2) Start open-vocabulary YOLOE segmentation server
python real/seg_server_host.py

# 3) Run consistency-gated grasping (prompt e.g. "yellow rubber duck", "glass ball", "metal ball")
python real/run_v2_approach_real.py --prompt "yellow rubber duck"
```

---

## License

This project is released under the [MIT License](LICENSE).

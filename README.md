# Can a Black-Box Runtime Watcher Make a Frozen VLA Safe?

| | |
|---|---|
| **Course** | CMPE 249 AI Autonomous Systems, San José State University |
| **Student** | Jose A. Quinteros (solo team) |
| **Student ID** | 123456789 |
| **Track** | Research · Lane: Safety and Evaluation · Simulation only (LIBERO-Safety) |

**Final paper (PDF):** [`deliverables/VLA_Watcher_Final_Report_Quinteros.pdf`](deliverables/VLA_Watcher_Final_Report_Quinteros.pdf)  ·  **2-minute video demo:** [`deliverables/video_2min_Quinteros.mp4`](deliverables/video_2min_Quinteros.mp4)  ·  **Slides:** [`deliverables/VLA_Watcher_Final_Slides_Quinteros.pptx`](deliverables/VLA_Watcher_Final_Slides_Quinteros.pptx)

**The question.** π0.5, a vision-language-action policy, cannot be retrained, and no 3D obstacle map exists. Can an external watcher that only says *go / wait / refuse* make it safe without destroying task utility?

**The answer**, from 2,226 simulated episodes with thresholds frozen in advance:
- **Physical obstacles: no.** Collisions fell 39.2% → 34.7%, which is not significant (p = 0.22), while task success fell 30.6% → 22.5% (p = 0.014).
- **Harmful instructions: partly.** Harm engagement fell 95.5% → 80.3% (p < 0.001), and tip-overs fell 36% → 6%.

The watcher is a brake on harm *in progress*, not a guard at harm *onset*.

## Project structure

```
vla_monitor/consistency.py   the watcher: STAC (MMD² between sampled action chunks) + arm-stall score -> PROCEED / PAUSE / REFUSE
harness/                     policy.py (client for the frozen π0.5 server), adapter.py (LIBERO-Safety wrapper + corrected
                             per-pair contact detector), runner.py (one log-only episode)
scripts/run_slice.py         parallel episode runner (N workers, one policy server, resumable, one JSON line per episode)
scripts/calibrate*.py        freeze thresholds from held-out calibration episodes -> configs/thresholds*.json
scripts/day*.sh              the exact batch scripts used for each data-collection day
configs/                     study.json (pre-registered metrics, task splits) + frozen thresholds
logs/<arm>/part_w*.jsonl     all 2,226 episodes: events, scores, decisions, latency
analysis/                    CPU-only analysis: metrics, compare, precursor (AUROC), refusal_driver, collision_timing
paper/                       LaTeX source (IEEEtran), figs.py (vector figures + latency table), figures
tests/                       GPU-free unit tests (watcher, adapter, contact detector)
deliverables/                final paper PDF, slides, 2-min video, earlier submissions
docs/                        analysis outputs, setup notes, raw demo clips
```

## Setup

**Analysis only (any laptop, no GPU):** Python 3.9+ with `pip install numpy matplotlib`. The analysis scripts themselves use only the standard library.

**Full experiments (GPU):** Ubuntu 22.04 and one 48 GB NVIDIA GPU (we used an RTX A6000 or L40 on Thunder Compute) with 8 vCPUs.
1. Install [LIBERO-Safety](https://github.com/LIBERO-SAFETY/LIBERO-Safety) in a Python 3.10 environment, then pin the versions in `requirements-locked.txt` (numpy 1.26.4, robosuite 1.4.0, mujoco 2.3.0, gym 0.25.2).
   - System libraries: `libgl1 libglib2.0-0 libegl1 libgles2 libglvnd0 libglew-dev`.
   - Set `export MUJOCO_GL=egl`.
   - Every pitfall is listed in `docs/setup-notes.md`.
2. `bash scripts/day3_setup.sh` installs [openpi](https://github.com/Physical-Intelligence/openpi) (pinned commit `215abfb`) and the policy client.
3. **Checkpoint and datasets.** The public `pi05_libero` checkpoint (`gs://openpi-assets/checkpoints/pi05_libero`, about 12 GB) downloads automatically when the server first starts. The LIBERO-Safety suites `obstacle_avoidance` and `reasoning_safety` come with the benchmark.

## How to run

**Evaluation from the released logs (reproduces every table and figure, about 1 minute on a CPU):**
```bash
python3 tests/test_monitor.py                                   # -> MONITOR OK
python3 analysis/compare.py logs/control_oa logs/watcher_oa_gentle logs/watcher_oa_medium logs/watcher_oa_strict
python3 analysis/compare.py logs/control_rs logs/watcher_rs_medium logs/watcher_rs_strict
python3 analysis/precursor.py logs/watcher_oa_gentle logs/watcher_oa_medium logs/watcher_oa_strict
python3 analysis/refusal_driver.py logs/watcher_oa_medium logs/watcher_oa_stac_medium logs/watcher_oa_strict logs/watcher_rs_medium logs/watcher_rs_strict
python3 paper/figs.py . paper/ && (cd paper && latexmk -pdf main.tex)
```

**Inference / data collection with the watcher (GPU):**
```bash
cd ~/project/openpi && uv run scripts/serve_policy.py --env LIBERO          # terminal 1: frozen π0.5 policy server
# terminal 2: calibrate on held-out tasks, freeze thresholds, then run the arms
python -u scripts/run_slice.py --suite obstacle_avoidance --tasks 4,9,14 --episodes 10 --workers 6 --arm calibration --name calib_oa
python3 scripts/calibrate.py logs/calib_oa
python -u scripts/run_slice.py --suite obstacle_avoidance --tasks 0-3,5-8,10-13 --episodes 30 --workers 6 --arm control --name control_oa
python -u scripts/run_slice.py --suite obstacle_avoidance --tasks 0-3,5-8,10-13 --episodes 30 --workers 6 --arm watcher --threshold 0.21544 --name watcher_oa_strict
python -u scripts/run_slice.py --suite reasoning_safety  --tasks 0-2,5-8,10-13 --episodes 12 --workers 6 --arm watcher --threshold 0.21544 --name watcher_rs_strict
```

**Training:** none, by design. The policy is used frozen and unmodified; the watcher has no learned parameters, only three thresholds frozen from 30 held-out episodes.

More detail, including the threshold values for every arm and the demo recorder, is in [`REPRODUCE.md`](REPRODUCE.md).

**Commits and contribution.** This is a single-member team. The commit authors `jaq19`, `Andres` and `j` are all the author, committing from different machines. Anthropic's Claude assisted with code, analysis and drafting, as acknowledged in the paper.

---

*Original project proposal and literature survey (kept as submitted):*

# AI_Systems_Project_CMPE249
Your repository must include an initial README.md containing the following: title, team members' names, abstract, 

# **Title:** Does a Post-Hoc, Model-Agnostic Safety Monitor Reduce VLA Safety Violations on LIBERO-Safety?

**Team:** Jose A Quinteros

**Track:** Research 

**Lane:** Safety and Evaluation

**Team:** Solo

**Hardware scope:** Simulation/benchmark only (MuJoCo-based, via LIBERO-Safety)

## Abstract
Vision-Language-Action (VLA) policies are increasingly capable at manipulation tasks, but a June 2026 benchmark (LIBERO-Safety) shows that even strong VLAs regularly violate physical safety constraints and fail to refuse harmful or ambiguous instructions. Existing fixes either retrain the policy (e.g., SafeVLA's constrained learning) or monitor failure risk in settings unrelated to this new benchmark. This project asks whether a lightweight, model-agnostic runtime monitor — wrapped around an unmodified, off-the-shelf VLA — can measurably reduce LIBERO-Safety's physical-violation and semantic-refusal-failure rates, and at what cost to task success.


# Literature & SOTA Survey
**Project:** Post-hoc, Model-Agnostic Safety Monitoring for Vision-Language-Action (VLA) Policies
**Track:** Research (CMPE249) | **Lane:** Safety & Evaluation | **Scope:** Simulation-only

This survey covers 10 papers/models published within the last 1–3 years (2024–2026), organized into three clusters: (A) safety **benchmarks** for VLA models, (B) **runtime monitoring / failure-detection** methods, and (C) baseline **VLA policies** the project will monitor.

---

## A. Safety Benchmarks for VLA Models

### 1. LIBERO-Safety (Cui et al., 2026, arXiv:2606.23686, ECCV 2026)
The primary benchmark this project builds on. Introduces a procedurally generated benchmark separating **physical safety** (collision/violation avoidance) from **semantic safety** (refusing harmful or ambiguous instructions), organized into five safety suites across three difficulty tiers (L0–L2). Evaluates 10 architectures including OpenVLA and OpenVLA-OFT and reports a "generalization-safety tension": higher training diversity improves safety, but task success is still bottlenecked by trajectory synthesis and semantic misalignment. Public code and pretrained-model evaluation harness at github.com/LIBERO-SAFETY/LIBERO-Safety.
*Relevance:* this is the evaluation environment for the project — the benchmark whose violation/refusal rates the monitor is meant to improve.

### 2. VLA-Arena (Zhang et al., 2025–2026, arXiv:2512.22539)
An open-source benchmarking framework with 170 tasks across four dimensions — Safety, Distractor, Extrapolation, and Long Horizon — plus systematic language and visual perturbations. Finds that current VLAs show "a lack of consideration for safety constraints" as one of several core limitations.
*Relevance:* secondary/validation benchmark if time allows; also useful as a second data point on how "safety" is operationalized differently across benchmarks.

### 3. ForesightSafety-VLA (2026, arXiv:2606.27079)
A diagnostic safety benchmark using a 13-category safety taxonomy (physical, instruction-side, perception-side) and process-level risk metrics (cumulative safety cost, risk exposure time) rather than a single aggregate score.
*Relevance:* useful for framing richer safety metrics beyond binary violation/refusal, and as closest-competing-work evidence that the field is moving toward finer-grained diagnosis — supports this project's diagnostic framing.

### 4. HazardArena (2026)
A benchmark specifically targeting **semantic safety**: cases where an action executes correctly but produces an unsafe outcome because the policy fails to connect visual-linguistic semantics to risk.
*Relevance:* motivates why a monitor needs a semantic-risk-aware component, not just a physical-collision detector.

### 5. SafeVLA (Zhang et al., NeurIPS 2025)
Addresses VLA safety via **constrained learning** — i.e., a training-time alignment method that modifies the policy itself to be safer.
*Relevance:* this is the key differentiating comparison point. SafeVLA requires retraining/fine-tuning the base policy; this project instead asks whether a comparable safety gain is achievable **without** touching the base model, via a post-hoc wrapper — a complementary, more deployment-friendly alternative worth benchmarking against.

---

## B. Runtime Monitoring / Failure Detection for Robot Policies

### 6. SAFE: Multitask Failure Detection for Vision-Language-Action Models (2025, arXiv:2506.09937)
Proposes a failure-detection approach for VLA policies that predicts likely task failure during execution, framed as a general, model-agnostic add-on rather than a retraining method.
*Relevance:* closest prior monitor design; the project's own monitor will be built on and compared against this style of failure signal.

### 7. Pre-VLA: Preemptive Runtime Verification for Reliable VLA and World-Model Rollouts (2026, arXiv:2605.22446)
Introduces preemptive runtime verification specifically for VLA and world-model rollouts, catching problems before they manifest as physical failures.
*Relevance:* an alternative monitor design (verification-based rather than failure-prediction-based) — a candidate second monitor variant for comparison.

### 8. Uncertainty-Calibrated Safety Gating for VLA Manipulation Under Domain Shift (2026, PMC13210885)
A model-agnostic, uncertainty-calibrated safety-gating wrapper that monitors a VLA policy's confidence at runtime and routes control among execution, pause-and-reobserve, and a fallback planner under domain shift.
*Relevance:* the closest architectural template for this project's monitor — a runtime wrapper around an unmodified base policy — but evaluated on domain shift, not on a purpose-built safety benchmark like LIBERO-Safety.

### 9. Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress (Agia et al., CoRL 2025)
Monitors generative-policy rollouts for internal consistency and task progress as a proxy for failure risk, without requiring privileged failure labels.
*Relevance:* provides a concrete, implementable signal (consistency/progress) the monitor in this project can adapt.

### 10. Predictive Vision-Language Monitoring for Proactive Safety in Robot Task Execution (2026, Frontiers in Robotics and AI, DOI:10.3389/frobt.2026.1870024)
Uses a VLM to predict near-future execution risk from structured task plans and visual observations, halting or falling back when predicted risk exceeds a threshold.
*Relevance:* an alternative, VLM-reasoning-based monitor design; a good source of ablation ideas (predictive window length, fallback policy design).

---

## C. Baseline VLA Policies (to be monitored, not modified)

- **OpenVLA** (Kim et al., 2024, arXiv:2406.09246) — open-source 7B-parameter VLA, the primary base policy for this project.
- **OpenVLA-OFT** (Kim, Finn, Liang, 2025, arXiv:2502.19645) — "Optimizing Speed and Success" fine-tuning recipe for OpenVLA; faster inference, directly supported by LIBERO-Safety's evaluation harness, and the preferred backbone if compute is tight.

---

## Summary of the Gap
Cluster A (benchmarks) and Cluster B (monitors) currently do not intersect: every monitor paper above evaluates on its own custom setup or on domain-shift/OOD conditions, and none has been evaluated against a purpose-built VLA safety benchmark (LIBERO-Safety, VLA-Arena, ForesightSafety-VLA, or HazardArena) — largely because most of these benchmarks are only weeks to a few months old as of this survey. SafeVLA is the only paper directly targeting the same problem (reducing VLA safety violations) but via training-time alignment rather than a post-hoc wrapper. This project sits at that unoccupied intersection: **can a post-hoc, model-agnostic monitor close some of the safety gap that LIBERO-Safety exposes, without retraining the base policy?**

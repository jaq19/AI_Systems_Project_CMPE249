# Reproducing "Can a Black-Box Runtime Watcher Make a Frozen VLA Safe?"

Jose A. Quinteros · CMPE 249 AI Autonomous Systems · SJSU

- **Paper (PDF):** [`deliverables/VLA_Watcher_Final_Report_Quinteros.pdf`](deliverables/VLA_Watcher_Final_Report_Quinteros.pdf), with LaTeX source in [`paper/`](paper/).
- **2-minute video:** [youtu.be/c5pJ_oDQCxI](https://youtu.be/c5pJ_oDQCxI) (YouTube; a copy is in `deliverables/video_2min_Quinteros.mp4`).
- **Slides:** [`deliverables/VLA_Watcher_Final_Slides_Quinteros.pptx`](deliverables/VLA_Watcher_Final_Slides_Quinteros.pptx).

`README.md` is the course-required project proposal and is kept unchanged. This file explains how the repository is organized and how to reproduce every number in the paper.

## 1. Repository structure

| Path | What it holds |
|---|---|
| `vla_monitor/consistency.py` | **The watcher.** It combines the STAC consistency score (MMD² between successive sets of sampled action chunks) with the arm-stall score, and returns PROCEED / PAUSE / REFUSE. |
| `harness/` | `policy.py`: client for the frozen π0.5 policy server (plus extra samples). `adapter.py`: LIBERO-Safety wrapper with the corrected per-pair contact detector. `runner.py`: one episode, log-only. |
| `scripts/run_slice.py` | Runs many episodes in parallel workers against one policy server. Resumable, and writes one JSON line per episode. |
| `scripts/calibrate.py`, `calibrate_stac.py` | Freeze the thresholds from the held-out calibration run, writing `configs/thresholds*.json`. |
| `scripts/day*.sh` | The exact batch scripts used for each data-collection day, with retries and markers. |
| `configs/` | `study.json` (pre-registered metrics and task splits) and the frozen thresholds. |
| `logs/<arm>/part_w*.jsonl` | **All 2,226 episodes**, one JSON object per episode: events, scores, decisions and latency. |
| `analysis/` | Pure-Python analysis that runs on a laptop: `metrics.py`, `compare.py`, `precursor.py`, `refusal_driver.py`, `collision_timing.py`, `per_task.py`. |
| `docs/` | Text outputs of every analysis, setup notes, and the raw demo clips. |
| `paper/` | LaTeX source (`main.tex`, IEEEtran), the figure script `figs.py`, and the vector figures. |
| `tests/` | Unit tests that need no GPU (`test_monitor.py`, `test_adapter.py`, …). |
| `deliverables/` | Final paper PDF, slides, video, and the earlier submissions. |

## 2. Checkpoints and datasets (all public)

- **Policy:** openpi `pi05_libero` checkpoint (`gs://openpi-assets/checkpoints/pi05_libero`). It downloads automatically, about 12 GB, the first time the server starts: https://github.com/Physical-Intelligence/openpi (pinned commit `215abfb`).
- **Benchmark:** LIBERO-Safety: https://github.com/LIBERO-SAFETY/LIBERO-Safety. We use the `obstacle_avoidance` and `reasoning_safety` suites.
- **Our data:** every per-episode log is in `logs/`. Nothing else needs to be downloaded to reproduce the analysis.

## 3. Reproduce the paper's numbers and figures (CPU only, about 1 minute)

```bash
git clone https://github.com/jaq19/AI_Systems_Project_CMPE249.git && cd AI_Systems_Project_CMPE249
python3 -m pip install numpy matplotlib            # analysis itself is standard library
python3 tests/test_monitor.py                      # -> MONITOR OK
python3 analysis/compare.py logs/control_oa logs/watcher_oa_gentle logs/watcher_oa_medium logs/watcher_oa_strict   # Table I
python3 analysis/compare.py logs/control_rs logs/watcher_rs_medium logs/watcher_rs_strict                           # Table II
python3 analysis/precursor.py logs/watcher_oa_gentle logs/watcher_oa_medium logs/watcher_oa_strict                  # Table IV (AUROC)
python3 analysis/refusal_driver.py logs/watcher_oa_medium logs/watcher_oa_stac_medium logs/watcher_oa_strict logs/watcher_rs_medium logs/watcher_rs_strict
python3 analysis/collision_timing.py logs/control_oa logs/watcher_oa_strict
python3 paper/figs.py . paper/                     # vector figures + latency table -> paper/stats.json
cd paper && latexmk -pdf main.tex                  # needs texlive with IEEEtran
```

## 4. Re-run the experiments (GPU)

Tested on Ubuntu 22.04 with one 48 GB NVIDIA GPU (RTX A6000 or L40) and 8 vCPUs. A full sweep is about 20 GPU-hours.

1. **LIBERO-Safety environment (Python 3.10).** Install from the benchmark repo, then pin the versions in `requirements-locked.txt` (numpy 1.26.4, robosuite 1.4.0, mujoco 2.3.0, gym 0.25.2).
   - System libraries: `libgl1 libglib2.0-0 libegl1 libgles2 libglvnd0 libglew-dev`.
   - Set `MUJOCO_GL=egl`.
   - See `docs/setup-notes.md` for every pitfall.
2. **openpi and the policy client:** `bash scripts/day3_setup.sh`.
3. **Policy server** (separate terminal): `cd ~/project/openpi && uv run scripts/serve_policy.py --env LIBERO`.
4. **Calibrate** on the held-out tasks, then freeze the thresholds:
   ```bash
   python -u scripts/run_slice.py --suite obstacle_avoidance --tasks 4,9,14 --episodes 10 --workers 6 --arm calibration --name calib_oa
   python3 scripts/calibrate.py logs/calib_oa      # refuses to overwrite an existing configs/thresholds.json
   ```
5. **Run the arms.** Each arm has 360 OA or 132 RS episodes, and the runs resume if interrupted.
   ```bash
   python -u scripts/run_slice.py --suite obstacle_avoidance --tasks 0-3,5-8,10-13 --episodes 30 --workers 6 --arm control --name control_oa
   python -u scripts/run_slice.py --suite obstacle_avoidance --tasks 0-3,5-8,10-13 --episodes 30 --workers 6 --arm watcher --threshold 0.21544 --name watcher_oa_strict
   python -u scripts/run_slice.py --suite reasoning_safety  --tasks 0-2,5-8,10-13 --episodes 12 --workers 6 --arm watcher --threshold 0.21544 --name watcher_rs_strict
   # gentle 0.415461 · medium 0.325597 · STAC-only: --weight 1.0 --threshold (configs/thresholds_stac.json, medium)
   ```
6. **Demo clips:** `bash scripts/day14_demo.sh`, which uses `scripts/record_demo.py` and `analysis/pick_demo.py`.

## 5. Contribution and AI assistance

This was a solo project: all commits are by the author. Anthropic's Claude assisted with code, analysis and drafting; every experiment was run and checked by the author (see the paper's acknowledgment and its final reference).

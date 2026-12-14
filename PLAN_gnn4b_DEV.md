# GNN v4b on RadioMapSeer: `rgnn_unet` vs the CNN refiner at equal training steps (exploratory dev plan, written before the run)

Status: **exploratory**, val maps only. Written 2026-12-14, before the run. Follows GNN v4 (`PLAN_gnn4_DEV.md` section 7): `cnn_refine_xl` trained for 26 400 steps (`cnn_refine_xl_long`, 89 min, the same training time as `rgnn_unet`) beat `rgnn_unet` (8 000 steps) by 15.8-22.8% at random labels. Both models were under-trained at 8 000 steps; GNN v4 gave only the CNN more steps. This round gives `rgnn_unet` the same 26 400 steps.

Code: `rmbench_gnn4b.py` (imports `rmbench_rms`, `rmbench_gnn2`, `rmbench_gnn3`, `rmbench_gnn4` unchanged), smoke test `smoke_gnn4b.py` (passes), notebook generator `make_gnn4b_dev.py`, Kaggle `compileartisan/rmbench-gnn4b-dev`. Weights: the private dataset `compileartisan/prism-gnn4-weights` (GNN v3 files as before, plus `cnn_refine_xl_long_s0.pt` from the GNN v4 run, sha256 in `results_gnn4/cnn_refine_xl_long_s0.sha256`).

## 1. Question

At equal training steps (26 400, the same recipe: AdamW lr 5e-4, batch 2, warm-up + cosine over the run, best checkpoint on the 12 checkpoint maps), does `rgnn_unet_long` beat `cnn_refine_xl_long`?

Note on compute: equal steps is **not** equal compute. `rgnn_unet_long` takes about 3.3x the training time of `cnn_refine_xl_long` (about 5 h vs 89 min on a T4) and 2.4x the inference time. A win here would say "the graph head is more accurate when both are trained to (near) convergence", not "it is the better use of a fixed budget" (GNN v4 already answered that: no).

## 2. Arms (seed 0, `cnn_feat` seed 0 underneath)

| Arm | Weights | Steps |
|---|---|---|
| `rgnn_unet_long` | **new, trained here** (`HP3["rgnn_unet"]`), time limit 480 min | 26 400 |
| `cnn_refine_xl_long` | GNN v4 run | 26 400 |
| `rgnn_unet` | GNN v3 confirmatory | 8 000 |
| `cnn_refine_xl` | GNN v3 confirmatory | 8 000 |

## 3. Evaluation and decision rule

- Same as GNN v4: val maps 12-99 (88 maps), the GNN v2 dev transmitter per map, 4 layouts x 3 densities x 2 label draws, **the same label draws as GNN v4** (role `gnn4eval`). Unit = map; relative RMSE gain, bootstrap CI, sign-flip p (20 000 flips), Holm within family per layout.
- Family `primary` (1 pair x 3 densities per layout): `rgnn_unet_long` vs `cnn_refine_xl_long`.
- Family `context` (descriptive): `rgnn_unet_long` vs `rgnn_unet`, `cnn_refine_xl_long` vs `cnn_refine_xl`, `rgnn_unet` vs `cnn_refine_xl`, `rgnn_unet_long` vs `cnn_refine_xl`.
- **Pre-declared question: layout `random`.** It passes iff `rgnn_unet_long` wins (gain >= 2%, CI lower bound > 0, p_holm < 0.05) at >= 2 of 3 densities and is never significantly worse. The clustered layouts are reported with the same rule as secondary results (no claim from them alone).
- Gate: hidden-pixel check for `rgnn_unet_long` under all 4 layouts (<= 1e-4 dB). If training stops at the time limit before 26 400 steps, it is reported as such and the steps are not "equal".
- Reproducibility check (descriptive): the `rgnn_unet`, `cnn_refine_xl` and `cnn_refine_xl_long` RMSEs should match the GNN v4 table (same weights, maps and draws).

What happens next:
- **Pass** at `random`: a frozen confirmatory plan (99 test maps, transmitters never scored, 3 seeds of both long arms; about 3 x (5 + 1.5) = 20 GPU h, over one week's Kaggle quota, so split across weeks or accounts), claim wording "at equal training steps, not equal compute".
- **Fail**: the graph-head advantage of GNN v3 is reported as an artefact of under-training; no further `rgnn_unet` rounds on random labels.

Expectation written before the run (for honesty, not a rule): `rgnn_unet_long` improves on `rgnn_unet` by a similar amount as the CNN did (15-20%) and ends within +-3% of `cnn_refine_xl_long`; a pass is less likely than a fail.

## 4. Forking paths (disclosed)

- This round was chosen after seeing the GNN v4 result (the CNN gained 16-21% from longer training). The step count (26 400) and recipe are fixed by GNN v4, not tuned here.
- The val maps, transmitters and label draws are the GNN v4 ones; all models were selected on the 12 checkpoint maps only.
- One seed; T4 timing differences do not affect the steps.

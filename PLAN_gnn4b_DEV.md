# GNN v4b on RadioMapSeer: `rgnn_unet` vs the CNN refiner at equal training steps (exploratory dev plan, written before the run)

Status: **exploratory**, val maps only. Written 2026-12-14, before the run. **Run done 2026-12-14 (section 6): pre-declared question (random labels) FAILS; secondary lead: under `cluster` and `route` layouts `rgnn_unet_long` beats `cnn_refine_xl_long` by 3.1-4.9% at all densities.** Follows GNN v4 (`PLAN_gnn4_DEV.md` section 7): `cnn_refine_xl` trained for 26 400 steps (`cnn_refine_xl_long`, 89 min, the same training time as `rgnn_unet`) beat `rgnn_unet` (8 000 steps) by 15.8-22.8% at random labels. Both models were under-trained at 8 000 steps; GNN v4 gave only the CNN more steps. This round gives `rgnn_unet` the same 26 400 steps.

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

## 5. Deviation (2026-12-14, written before any evaluation number of this round was computed)

Run 1 (`compileartisan/rmbench-gnn4b-dev` version 1) trained `rgnn_unet_long` for the full 26 400 steps (16 725 s = 4.6 h; best checkpoint val RMSE 0.964 dB vs 0.952 for `cnn_refine_xl_long`; these checkpoint-map numbers were seen), then stopped at the gate: the hidden-pixel check gave a maximum change of 1.22e-4 dB (limit 1e-4). The evaluation never ran. Outputs: `results_gnn4b/` (`run_log_v1.json`, `models_info.csv`, `train_hist.json`, `rmbench-gnn4b-dev_v1.log`; weights kept outside git, sha256 in `results_gnn4b/rgnn_unet_long_s0.sha256`).

Why this looks like float rounding, not a leak: every hidden-pixel value recorded so far is an exact power of two (GNN v3 3.05e-5 = 2^-15 and 6.10e-5 = 2^-14; GNN v4 6.10e-5; this run 1.22e-4 = 2^-13), as expected from float32 rounding of outputs near -100 dB through a different reduction order, while a leak would give an arbitrary value that grows with the shift.

Diagnostic, fixed here before it is run (version 2 of the same notebook; the trained weights are loaded, hash-checked, not retrained):
- run the check for `rgnn_unet_long` under all 4 layouts with shift 0 (the same prediction twice: noise floor), 50 dB (as before) and 500 dB;
- **leak** if the 500 dB change exceeds 1e-3 dB, or exceeds 4x the 50 dB change (a leak scales about 10x); otherwise the change is numerical noise, and the run continues to the evaluation exactly as in sections 2-3;
- the result is reported either way, with the wording "gate failed as written (1.22e-4 > 1e-4 dB); diagnosed as float32 rounding by the rule above".

## 6. Results (version 2, 2026-12-14 17:19-17:49 UTC, Tesla T4; trained weights from version 1)

**Diagnostic: no leak.** Max change under all 4 layouts: shift 0 dB (the same prediction twice) 1.37e-4, shift 50 dB 1.45e-4, shift 500 dB 1.83e-4 (rule: leak if > 1e-3 or > 4x the 50 dB value). The change does not grow with the shift and is already there with no shift at all, so it is run-to-run GPU float noise. Per section 5: the gate failed as written (1.22e-4 > 1e-4 dB); diagnosed as float32 rounding by the rule above. Reproducibility: the `rgnn_unet`, `cnn_refine_xl` and `cnn_refine_xl_long` RMSE tables match GNN v4 within 1.2e-8 dB.

`rgnn_unet_long`: 26 400 steps in 16 725 s (4.6 h; `cnn_refine_xl_long` 1.5 h), best checkpoint val RMSE 0.964 dB (`cnn_refine_xl_long` 0.952).

RMSE (dB), 88 val maps x 2 draws, 0.5% / 2% / 5% labels:

| Layout | `cnn_refine_xl` | `cnn_refine_xl_long` | `rgnn_unet` | `rgnn_unet_long` |
|---|---|---|---|---|
| random | 1.407 / 1.064 / 0.926 | **1.102 / 0.852** / 0.772 | 1.357 / 1.030 / 0.897 | 1.143 / 0.879 / **0.773** |
| cluster | 7.187 / 5.271 / 4.400 | 7.015 / 5.084 / 4.232 | 7.088 / 5.204 / 4.360 | **6.708 / 4.824 / 3.979** |
| route | 7.070 / 4.728 / 3.416 | 6.891 / 4.510 / 3.179 | 6.991 / 4.665 / 3.361 | **6.631 / 4.279 / 3.012** |
| hole | 2.439 / 2.273 / 2.303 | 2.050 / 1.885 / 1.912 | 2.374 / 2.212 / 2.272 | **1.897 / 1.814 / 1.839** |

`rgnn_unet_long` vs `cnn_refine_xl_long` (gain %, bootstrap 95% CI, p_holm, share of maps where the graph model is better):

| Layout | 0.5% | 2% | 5% | Rule |
|---|---|---|---|---|
| **random (pre-declared)** | -3.1 [-4.3, -2.0], p < 0.001, 24% | -2.6 [-3.5, -1.6], p < 0.001, 22% | +0.3 [-0.7, +1.3], p 0.60, 51% | **fail** (worse at 2 of 3) |
| cluster (secondary) | +3.6 [+2.1, +5.1], p < 0.001, 73% | +4.6 [+3.3, +5.9], p < 0.001, 77% | +4.9 [+3.0, +6.6], p < 0.001, 76% | pass (3 of 3) |
| route (secondary) | +3.1 [+1.7, +4.5], p < 0.001, 76% | +3.5 [+1.4, +5.6], p 0.002, 76% | +4.0 [+2.2, +5.7], p < 0.001, 68% | pass (3 of 3) |
| hole (secondary) | +6.2 [+2.6, +9.7], p 0.003, 60% | +1.0 [-2.8, +4.8], p 0.74, 47% | +1.7 [-1.9, +5.3], p 0.74, 53% | fail (win at 1 of 3) |

Context: longer training helps both models a lot (`rgnn_unet_long` vs `rgnn_unet` +13.8-15.9% random, +5-11% cluster/route, +17-20% hole; `cnn_refine_xl_long` vs `cnn_refine_xl` +16-21% random, +3-8% cluster/route).

**Decision: the pre-declared question fails.** At random labels and equal training steps, `rgnn_unet_long` is 2.6-3.1% worse than `cnn_refine_xl_long` at 0.5% and 2% labels and equal at 5%. Per section 3, the GNN v3 graph-head advantage at random labels is reported as an artefact of under-training.

**Secondary (no claim on its own): under clustered labels the graph head wins.** With `cluster` and `route` layouts (labels at a few sites or along drive routes; models trained with random labels only), `rgnn_unet_long` beats `cnn_refine_xl_long` by 3.1-4.9% at all six layout-density cells (CI lower bounds 1.4-3.3%, better on 68-77% of maps). This matches the reason for testing clustered layouts (attention to labels at any distance), but it showed only once both models were trained longer (at 8 000 steps the effect was 0.8-1.4%, and GNN v4 did not see it). It is a dev-round lead: one seed, val maps, found as a secondary result. It needs a frozen confirmatory round (test maps, new transmitters, 3 seeds of both long arms). Its claim would be "at equal training steps": `rgnn_unet_long` takes 3.1x the training time and about 2.4x the inference time.

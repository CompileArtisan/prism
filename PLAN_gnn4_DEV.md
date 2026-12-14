# GNN v4 on RadioMapSeer: label layouts and a compute-matched control (exploratory dev plan, written before any run)

Status: **exploratory**, val maps only. **Run done 2026-12-13: no layout passes; at matched training time a CNN refiner beats `rgnn_unet` by 16-23% (section 7).** Follows the GNN v3 confirmatory result (`PLAN_gnn3_CONFIRM.md` section 8): `rgnn_unet` (U-Net refiner + graph head) beat `cnn_refine_l` by 3.8-6.0% and the 1.5x larger `cnn_refine_xl` by 2.3-3.4% on 99 test maps, with labels scattered uniformly at random. Two weaknesses of that claim motivate this round:

1. **Compute.** `rgnn_unet` trains about 3.3x longer than `cnn_refine_xl` (89 vs 27 min per seed). A CNN refiner given the same training time may close the gap.
2. **Label layout.** Uniform random labels are the easiest case for a CNN: every pixel has labels within a few pixels. Real measurements are clustered (a few sites, drive-test routes, unmeasured areas). The graph head attends to the nearest labels at any distance with line-of-sight edge features; a U-Net sees a bounded neighbourhood. The graph head may help more when labels are far away.

Written 2026-12-12, before the first run of this round. Code: `rmbench_gnn4.py` (imports `rmbench_rms`, `rmbench_gnn2`, `rmbench_gnn3` unchanged), smoke test `smoke_gnn4.py` (passes), notebook generator `make_gnn4_dev.py`, Kaggle `sanjushreerajan/rmbench-gnn4-dev` (a second Kaggle account; weights uploaded as the private dataset `sanjushreerajan/prism-gnn4-weights`, sha256 in `results_gnn4/weights_sha256.txt`). Note added 2026-12-13, before any result: the first two runs (on `sanjushreerajan` and `compileartisan`) stopped in the bootstrap cell because the notebook clones `main`, which did not yet contain `results_gnn4/`; after merging `gnn4` into `main`, the dev run uses `compileartisan/rmbench-gnn4-dev` with the same weights uploaded as `compileartisan/prism-gnn4-weights` (same sha256). Nothing else changed.

## 1. Questions

- **Q1 (compute):** with random labels, does `rgnn_unet` beat `cnn_refine_xl_long`, the 3 M-parameter U-Net refiner trained 3.3x longer (about the same training time as `rgnn_unet`)?
- **Q2 (layouts):** under clustered label layouts, does `rgnn_unet` beat all three CNN refiners (`cnn_refine_l`, `cnn_refine_xl`, `cnn_refine_xl_long`)? And (descriptive) is its gain over `cnn_refine_xl` larger than under random labels?

## 2. Arms (seed 0)

| Arm | Weights | Parameters |
|---|---|---|
| `rgnn_unet` | GNN v3 confirmatory, seed 0 | 2 041 634 |
| `unet_attn` | GNN v3 confirmatory ablation, seed 0 | 1 989 794 |
| `cnn_refine_l` | GNN v3 confirmatory, seed 0 | 1 930 721 |
| `cnn_refine_xl` | GNN v3 confirmatory, seed 0 | 3 014 361 |
| `cnn_refine_xl_long` | **new, trained here:** `cnn_refine_xl` settings, 26 400 steps (3.3 x 8 000), warm-up + cosine over the run, best checkpoint on the 12 checkpoint maps; time limit 180 min | 3 014 361 |
| `cnn_feat` | study CNN seed 0 (manifest sha256) | 10.9 M |

All refiners refine `cnn_idw` on `cnn_feat` seed 0. **No model is retrained for the layouts**: every model was trained with random labels, and only the label layout at scoring time changes (the same shift for every arm).

## 3. Label layouts (fixed here; `rmbench_gnn4.py`, `LAYOUT_HP`)

The number of labels is the same as for `random` at each density (0.5% / 2% / 5% of outdoor pixels).

| Layout | Labels | Scored pixels |
|---|---|---|
| `random` | uniform over outdoor pixels (as in GNN v2/v3) | all outdoor non-label pixels |
| `cluster` | uniform inside 4 disks around random outdoor centres; the common radius grows until the disks hold 4 x n outdoor pixels | all outdoor non-label pixels |
| `route` | 3 random walks along outdoor pixels (axis-aligned steps, new heading at a building or the border or with probability 0.02 per step); every visited pixel is a label | all outdoor non-label pixels |
| `hole` | uniform outside one 96 x 96 px square (redrawn up to 50 times until it holds >= 400 outdoor pixels) | outdoor pixels inside the square |

## 4. Evaluation set and decision rule

- Val maps 12-99 (88 maps), the GNN v2 dev transmitter per map (`eval_tx`), 4 layouts x 3 densities x **2 new label draws** (label role `gnn4eval`).
- Unit = map. Relative RMSE gain of A over B, bootstrap CI, sign-flip p (20 000 flips), Holm within family **per layout**.
- Family `primary` (per layout, 9 tests): `rgnn_unet` vs `cnn_refine_l`, `cnn_refine_xl`, `cnn_refine_xl_long`.
- Family `context` (descriptive): `rgnn_unet` vs `unet_attn`, `cnn_refine_xl_long` vs `cnn_refine_xl`, `rgnn_unet` vs `cnn_feat`, `cnn_refine_xl` vs `cnn_feat`.
- **A layout passes** iff `rgnn_unet`, against **each** of the three CNN refiners, wins (gain >= 2%, CI lower bound > 0, p_holm < 0.05) at >= 2 of 3 densities and is never significantly worse.
- Gap growth (descriptive): mean per-map gain of `rgnn_unet` over `cnn_refine_xl` per layout and density, minus the same under `random`.

What happens next:
- Every passing layout (including `random`, which answers Q1) goes to a frozen confirmatory plan: 3 seeds (3 seeds of `cnn_refine_xl_long` trained), the 99 test maps, 2 transmitters per map never scored before (role `gnn4test`), the three CNN refiners as comparators, leak checks under every layout as gates.
- If `random` fails only against `cnn_refine_xl_long`: the GNN v3 claim must be reported with "not at equal training compute" until a confirmatory run says otherwise.
- If no layout passes: report it; the graph head's advantage is a parameter-efficiency result at random labels only.

Expectation written before the run (for honesty, not a rule): `cnn_refine_xl_long` gains 0.5-2% over `cnn_refine_xl`; `rgnn_unet`'s gain over `cnn_refine_xl` is larger under `cluster` and `hole` than under `random`; `route` is uncertain.

## 5. Checks

- Hidden pixels, under all 4 layouts, on the 12 checkpoint maps: raising every non-label pixel by 50 dB changes no prediction of `rgnn_unet` or `cnn_refine_xl_long` by more than 1e-4 dB.
- Weights: the `cnn_feat` files must match `results_rms/models_manifest.json`; the GNN v3 weights must match `results_gnn4/weights_sha256.txt`.

## 6. Forking paths (disclosed)

- The layouts and their settings were chosen by reasoning about where a graph head should help, after the GNN v3 result, without any run on clustered labels. They are fixed here.
- The val maps and transmitters were used by the GNN v2 and v3 dev rounds; the label draws are new.
- The GNN v3 weights were selected on the 12 checkpoint maps (random labels), not on any layout.
- The GNN v3 confirmatory weights will also be used in the confirmatory round; only the maps, transmitters and draws differ (test maps, never-scored transmitters).
- This round runs on a second Kaggle account (more GPU quota); the code path is the same.

## 7. Results (run 2026-12-13, Kaggle `compileartisan/rmbench-gnn4-dev` version 2, Tesla T4, 17:44-19:44 UTC)

Run log `notes` empty; module sha256 `8fc14f37ef323401` (as committed). `cnn_refine_xl_long` trained the full 26 400 steps in 5 324 s (`rgnn_unet` in GNN v3: 5 323 s for 8 000 steps), so the training time is matched to within a second; best checkpoint val RMSE 0.952 dB (GNN v3: `cnn_refine_xl` 1.159, `rgnn_unet` 1.115). Its checkpoint curve was still falling slowly at the end (0.968 at 20 000 steps, 0.952 at 26 000). Hidden-pixel checks passed under all 4 layouts (max change 6.1e-5 dB `rgnn_unet`, 8.4e-5 dB `cnn_refine_xl_long`). Files: `results_gnn4/` (eval, tables, contrasts, gap, run log, training history, log; the new weights are kept outside git, sha256 in `results_gnn4/cnn_refine_xl_long_s0.sha256`).

RMSE (dB), 88 val maps x 2 draws, 0.5% / 2% / 5% labels:

| Layout | Arm | 0.5% | 2% | 5% |
|---|---|---|---|---|
| cluster | `cnn_feat` | 7.508 | 5.600 | 4.715 |
| cluster | `cnn_refine_l` | 7.190 | 5.280 | 4.412 |
| cluster | `cnn_refine_xl` | 7.187 | 5.271 | 4.400 |
| cluster | `cnn_refine_xl_long` | 7.015 | 5.084 | 4.232 |
| cluster | `rgnn_unet` | 7.088 | 5.204 | 4.360 |
| cluster | `unet_attn` | 7.114 | 5.201 | 4.351 |
| hole | `cnn_feat` | 2.725 | 2.570 | 2.575 |
| hole | `cnn_refine_l` | 2.449 | 2.285 | 2.313 |
| hole | `cnn_refine_xl` | 2.439 | 2.273 | 2.303 |
| hole | `cnn_refine_xl_long` | 2.050 | 1.885 | 1.912 |
| hole | `rgnn_unet` | 2.374 | 2.212 | 2.272 |
| hole | `unet_attn` | 2.440 | 2.272 | 2.312 |
| random | `cnn_feat` | 1.646 | 1.367 | 1.275 |
| random | `cnn_refine_l` | 1.424 | 1.085 | 0.951 |
| random | `cnn_refine_xl` | 1.407 | 1.064 | 0.926 |
| random | `cnn_refine_xl_long` | 1.102 | 0.852 | 0.772 |
| random | `rgnn_unet` | 1.357 | 1.030 | 0.897 |
| random | `unet_attn` | 1.391 | 1.065 | 0.933 |
| route | `cnn_feat` | 7.474 | 5.124 | 3.775 |
| route | `cnn_refine_l` | 7.071 | 4.736 | 3.430 |
| route | `cnn_refine_xl` | 7.070 | 4.728 | 3.416 |
| route | `cnn_refine_xl_long` | 6.891 | 4.510 | 3.179 |
| route | `rgnn_unet` | 6.991 | 4.665 | 3.361 |
| route | `unet_attn` | 6.989 | 4.707 | 3.417 |

Relative gain of A over B (%, bootstrap 95% CI over maps); p_holm < 0.001 for every row with a CI that excludes 0:

| Layout | Family | Contrast | 0.5% | 2% | 5% |
|---|---|---|---|---|---|
| random | primary | `rgnn_unet` vs `cnn_refine_l` | +4.8 [+4.2, +5.4] | +5.3 [+4.6, +5.9] | +5.9 [+5.3, +6.5] |
| random | primary | `rgnn_unet` vs `cnn_refine_xl` | +3.6 [+3.1, +4.1] | +3.3 [+2.6, +3.8] | +3.2 [+2.7, +3.7] |
| random | primary | `rgnn_unet` vs `cnn_refine_xl_long` | -22.8 [-24.3, -21.4] | -20.3 [-21.7, -18.9] | -15.8 [-17.0, -14.7] |
| random | context | `rgnn_unet` vs `unet_attn` | +2.6 [+2.2, +2.9] | +3.5 [+2.9, +4.0] | +4.1 [+3.6, +4.6] |
| random | context | `cnn_refine_xl_long` vs `cnn_refine_xl` | +21.3 [+20.4, +22.2] | +19.4 [+18.4, +20.3] | +16.3 [+15.5, +17.1] |
| random | context | `rgnn_unet` vs `cnn_feat` | +18.0 [+17.1, +18.9] | +24.8 [+23.7, +25.9] | +29.7 [+28.4, +30.9] |
| random | context | `cnn_refine_xl` vs `cnn_feat` | +14.9 [+14.1, +15.8] | +22.3 [+21.2, +23.4] | +27.4 [+26.2, +28.5] |
| cluster | primary | `rgnn_unet` vs `cnn_refine_l` | +1.5 [+0.9, +2.0] | +1.6 [+1.0, +2.2] | +1.1 [+0.5, +1.7] |
| cluster | primary | `rgnn_unet` vs `cnn_refine_xl` | +1.4 [+0.8, +1.9] | +1.4 [+0.8, +2.0] | +0.8 [+0.1, +1.4] |
| cluster | primary | `rgnn_unet` vs `cnn_refine_xl_long` | -1.9 [-2.8, -1.1] | -2.9 [-3.8, -2.1] | -3.8 [-4.8, -3.0] |
| cluster | context | `rgnn_unet` vs `unet_attn` | +0.3 [-0.2, +0.8] | -0.1 [-0.7, +0.5] | -0.2 [-0.8, +0.3] |
| cluster | context | `cnn_refine_xl_long` vs `cnn_refine_xl` | +3.2 [+2.7, +3.8] | +4.1 [+3.6, +4.7] | +4.3 [+3.7, +5.0] |
| cluster | context | `rgnn_unet` vs `cnn_feat` | +6.8 [+5.7, +7.9] | +7.9 [+6.5, +9.3] | +8.4 [+7.1, +9.7] |
| cluster | context | `cnn_refine_xl` vs `cnn_feat` | +5.4 [+4.4, +6.5] | +6.6 [+5.5, +7.7] | +7.7 [+6.4, +9.0] |
| route | primary | `rgnn_unet` vs `cnn_refine_l` | +1.4 [+0.8, +2.0] | +1.5 [+1.0, +2.1] | +2.4 [+1.7, +3.1] |
| route | primary | `rgnn_unet` vs `cnn_refine_xl` | +1.3 [+0.8, +2.0] | +1.2 [+0.7, +1.8] | +1.7 [+1.0, +2.3] |
| route | primary | `rgnn_unet` vs `cnn_refine_xl_long` | -2.0 [-2.8, -1.2] | -5.0 [-6.3, -3.9] | -7.4 [-8.7, -6.0] |
| route | context | `rgnn_unet` vs `unet_attn` | +0.0 [-0.5, +0.5] | +0.5 [-0.1, +1.1] | +1.6 [+1.1, +2.1] |
| route | context | `cnn_refine_xl_long` vs `cnn_refine_xl` | +3.2 [+2.7, +3.7] | +5.8 [+5.0, +6.6] | +8.2 [+7.4, +9.1] |
| route | context | `rgnn_unet` vs `cnn_feat` | +7.4 [+6.2, +8.7] | +9.7 [+8.5, +11.0] | +12.0 [+10.5, +13.4] |
| route | context | `cnn_refine_xl` vs `cnn_feat` | +6.2 [+5.3, +7.2] | +8.6 [+7.5, +9.8] | +10.5 [+9.3, +11.8] |
| hole | primary | `rgnn_unet` vs `cnn_refine_l` | +2.5 [+0.8, +4.1] | +3.0 [+1.9, +4.2] | +1.4 [-0.4, +3.1] |
| hole | primary | `rgnn_unet` vs `cnn_refine_xl` | +1.9 [-0.0, +3.7] | +2.3 [+1.1, +3.5] | +0.7 [-1.1, +2.3] |
| hole | primary | `rgnn_unet` vs `cnn_refine_xl_long` | -18.1 [-21.2, -14.9] | -19.6 [-22.4, -16.8] | -21.5 [-24.9, -18.2] |
| hole | context | `rgnn_unet` vs `unet_attn` | +2.4 [+1.1, +3.6] | +2.3 [+1.3, +3.3] | +1.5 [+0.1, +2.7] |
| hole | context | `cnn_refine_xl_long` vs `cnn_refine_xl` | +16.2 [+14.9, +17.6] | +17.6 [+16.2, +19.0] | +17.5 [+16.0, +19.1] |
| hole | context | `rgnn_unet` vs `cnn_feat` | +13.2 [+11.4, +15.0] | +14.7 [+13.3, +16.3] | +12.2 [+10.2, +14.2] |
| hole | context | `cnn_refine_xl` vs `cnn_feat` | +11.4 [+10.1, +12.7] | +12.6 [+11.2, +14.1] | +11.4 [+9.9, +13.1] |

**Decision: no layout passes.** Against `cnn_refine_xl_long`, `rgnn_unet` is significantly worse at 3 of 3 densities under every layout (-16 to -23% under `random` and `hole`, -2 to -7% under `cluster` and `route`).

- **Q1 (compute): NO.** At matched training time, the plain U-Net refiner beats `rgnn_unet` by 16-23% under random labels, on 99-100% of maps. The GNN v3 confirmatory claim (`rgnn_unet` beats CNN refiners with up to 1.5x its parameters) stands as worded, but its advantage holds only at equal training steps (8 000), not at equal training time: `cnn_refine_xl` was under-trained at 8 000 steps (training it 3.3x longer improves it by 16-21%).
- **Q2 (layouts): NO.** Against the two 8 000-step CNN refiners, `rgnn_unet`'s gain is *smaller* under clustered layouts than under random labels (gap growth vs `cnn_refine_xl` -1.0 to -2.5 points), the opposite of the expectation in section 4; under `cluster` and `route` the message passing adds nothing measurable over label attention (`rgnn_unet` vs `unet_attn` -0.2 to +0.5%, except +1.6% at 5% `route`).
- Clustered labels are much harder for every model (RMSE 4-7 dB vs 0.8-1.4 dB random); the learned refiners still beat `cnn_feat` by 5-12% there.
- The expectation for `cnn_refine_xl_long` (0.5-2% over `cnn_refine_xl`) was badly wrong: +16-21% random, +16-18% hole, +3-8% cluster/route.

What follows from the plan's rules: no confirmatory round is run. The GNN v3 result is reported with "not at equal training compute": a U-Net refiner trained for the same time is much better. Not tested here (open): whether `rgnn_unet` trained for 26 400 steps (about 3.3x its time, roughly 5 GPU h per seed) regains a margin over `cnn_refine_xl_long` at equal steps; models trained with clustered labels.

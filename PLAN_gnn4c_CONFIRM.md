# GNN v4c: confirmatory run, graph head vs CNN refiner under clustered labels (frozen plan)

Status: **confirmatory plan, written 2026-12-15 before any run of this round.** It is frozen by `python make_gnn4c_confirm.py freeze` into `results_gnn4c/prereg_gnn4c.json` (with this file's sha256), committed and pushed to `main` before any notebook runs. Every notebook embeds the frozen record and refuses to run if it or the module changed.

## 1. Background

- GNN v3 (confirmatory): `rgnn_unet` (U-Net refiner + graph head) beat CNN refiners at 8 000 training steps, with random labels.
- GNN v4 (dev): both 8 000-step models were under-trained. A CNN refiner trained for 26 400 steps (`cnn_refine_xl_long`) beat `rgnn_unet` by 16-23% at random labels.
- GNN v4b (dev, `PLAN_gnn4b_DEV.md` section 6): with both trained for 26 400 steps, the graph model (`rgnn_unet_long`) is 2.6-3.1% **worse** at random labels (the pre-declared question failed). Under clustered label layouts it is **better**: `cluster` +3.6 / +4.6 / +4.9%, `route` +3.1 / +3.5 / +4.0% (88 val maps, seed 0; a secondary result).

This round tests that secondary lead on held-out data.

## 2. Claim tested

**Under clustered label layouts (`cluster`: labels at 4 sites; `route`: labels along 3 drive-test routes), a U-Net refiner with a graph head (`rgnn_unet_long`) is more accurate than a 1.5x larger U-Net refiner (`cnn_refine_xl_long`) when both are trained for the same number of steps (26 400) with random labels.**

Not claimed, whatever the result:
- equal compute: the graph model takes about 3.1x the training time and 2.4x the inference time;
- random labels: the dev round found the opposite there;
- measured data: all maps are DPM simulations;
- models trained on clustered labels: they are trained on random labels only and scored on the clustered layouts.

## 3. Models

| Arm | Seeds | Recipe |
|---|---|---|
| `rgnn_unet_long` | 0, 1, 2 | `HP3["rgnn_unet"]`, 26 400 steps, AdamW lr 5e-4, batch 2, warm-up + cosine over the run, best checkpoint on the 12 checkpoint val maps; refines `cnn_idw` on `cnn_feat` seed s |
| `cnn_refine_xl_long` | 0, 1, 2 | `HP3["cnn_refine_xl"]`, the same schedule and selection |

- **Seed 0 of both arms is reused from the dev rounds** (`cnn_refine_xl_long` from GNN v4, `rgnn_unet_long` from GNN v4b; sha256 in `results_gnn4/` and `results_gnn4b/`). They were trained on the training maps and selected on the 12 checkpoint maps, and have never seen a test map.
- Seeds 1 and 2 are trained in this round with the identical recipe.
- Time limits: 400 min for `rgnn_unet_long`, 150 min for `cnn_refine_xl_long`. A seed stopped by its limit is reported; if any seed stops before 26 400 steps, the claim wording drops "equal steps" for it.

## 4. Test set

- **Maps:** the 99 RadioMapSeer test maps (`prereg_rms.json` split).
- **Transmitters:** 2 per map, role `gnn4test`, never scored on that map by any earlier analysis. That excludes the study's 4, GNN v2's 2 and GNN v3's 2 (`rmbench_gnn4c.test_txs4`). The list is in the frozen record and re-derived and compared in every notebook.
- **Layouts:** all 4 GNN v4 layouts with the settings fixed in `rmbench_gnn4.LAYOUT_HP`:
  - primary: `cluster`, `route`;
  - secondary: `random`, `hole`.
- **Labels:** 3 densities (0.5 / 2 / 5% of outdoor pixels) x 2 label draws, role `gnn4ctest`. All arms and seeds see the same labels.
- **Test-map ledger:** after this round the test maps have been scored four times (study, GNN v2, GNN v3, GNN v4c), each time with different transmitters.

## 5. Statistics and decision rule

- Unit = test map (mean over its 2 transmitters, 2 draws and 3 seeds).
- Relative RMSE gain of `rgnn_unet_long` over `cnn_refine_xl_long`, with bootstrap 95% CI over maps and sign-flip p-value, using `R.STAT`.
- **Primary family:** 2 layouts (`cluster`, `route`) x 3 densities = 6 tests, Holm over all 6 together.
- **Secondary family:** `random`, `hole`; 6 tests, Holm within the family. Descriptive, no claim.

A layout **passes** iff `rgnn_unet_long` wins (gain >= 2%, CI lower bound > 0, p_holm < 0.05) at >= 2 of 3 densities and is never significantly worse (p_holm < 0.05 with CI upper bound < 0).

The result is **POSITIVE** iff **both** `cluster` and `route` pass. If only one passes, the result is reported as "positive for that layout only", and the frozen POSITIVE label is not used.

Expectation (for honesty, not a rule): the GNN v3 dev-to-test margins shrank by about a third. The same shrinkage here gives about 2.1-3.3%, close to the 2% bar at 0.5% labels; a pass of both layouts is likely but not certain.

## 6. Gates (run on the 12 checkpoint maps before any test map is read; all must pass)

- **Hidden-pixel gate**, every model and seed, under all 4 layouts. This is the GNN v4b section 5 diagnostic, fixed here as the gate itself.
  - Shifts: 0, 50 and 500 dB on every non-label pixel.
  - The gate fails iff the 500 dB change exceeds 1e-3 dB, or exceeds 4x the 50 dB change.
  - The plain 1e-4 dB threshold is reported but is not the gate: GNN v4b showed 1.4e-4 dB of GPU float noise even with no shift.
- **Shuffled-label check**, `rgnn_unet_long` and `cnn_refine_xl_long` at every seed: the RMSE with shuffled label values must be higher than with the true ones.
- **Weights:**
  - `cnn_feat` files must match `results_rms/models_manifest.json`;
  - the seed-0 long models must match their recorded sha256;
  - the seed 1-2 files written by the training stages are hashed into the training run logs and checked again by the scoring stage.

## 7. Runs (Kaggle `compileartisan`, Tesla T4)

| Notebook | Work | Estimated time |
|---|---|---|
| `rmbench-gnn4c-train-a` | train `rgnn_unet_long` seed 1 and `cnn_refine_xl_long` seed 1 | about 6.4 h |
| `rmbench-gnn4c-train-b` | the same for seed 2 | about 6.4 h |
| `rmbench-gnn4c-score` | load all 6 models, gates, score the test maps, families, decision | about 1.5 h |

- The two training notebooks run in parallel.
- The scoring notebook starts after both, and reads their outputs as kernel sources.
- No test map is loaded by the training notebooks.

## 8. Forking paths (disclosed)

- The claim comes from a secondary result of the GNN v4b dev round, after the pre-declared question of that round failed.
- The layouts and their settings were fixed in GNN v4 before any clustered-layout result. The pass rule is the one used in every round since GNN v2.
- Seed 0 of both arms comes from the dev rounds. Its checkpoint-map scores were seen (0.964 vs 0.952 dB); its test-map scores were not.
- The hidden-pixel gate was changed after GNN v4b to tolerate GPU float noise (section 6). This is disclosed, and fixed before this round.

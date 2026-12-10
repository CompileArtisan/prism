# GNN v2 on RadioMapSeer: confirmatory plan (frozen before the run)

Follows `PLAN_gnn2_DEV.md`, whose pre-written rule sends `rgnn_cnn` to a confirmatory run (Q3 passed on 88 val maps). This file, the module `rmbench_gnn2.py` and `results_gnn2_confirm/prereg_gnn2.json` are committed to git **before** the Kaggle runs; the notebooks refuse to run if the module or the frozen record differ from the committed hashes.

Written 2026-12-10, after the dev results (section 6 of `PLAN_gnn2_DEV.md`) and before any confirmatory result.

## 1. Question

**Primary:** on held-out RadioMapSeer test maps, does the graph refiner `rgnn_cnn` give lower RMSE than the CNN it refines (`cnn_feat`), than a training-free correction of that CNN (`cnn_idw`), and than learned CNN corrections of the same CNN, both small (`cnn_refine`, same size as the GNN) and large (`cnn_refine_l`, 18x the GNN's parameters)?

**Secondary:** is the standalone whole-map GNN `rgnn_full` non-inferior to `cnn_feat` (5% margin), and better than the study's GNN `rgnn_xmap`?

## 2. Arms (no change from the dev run except where marked)

| Arm | Definition | Seeds |
|---|---|---|
| `cnn_feat` | Study CNN with the six features, weights `cnn_feat_s{0,1,2}.pt` from `cnn_weights_backup.zip` (post-hoc retrains of the study's confirmatory models; sha256 checked against `results_rms/models_manifest.json`; retrained with the study's tuned settings if missing) | 0, 1, 2 |
| `cnn_idw` | `cnn_feat` seed s + IDW (p = 1.5, K = 8) of its errors at the labels | 0, 1, 2 |
| `cnn_refine` | U-Net refiner, base 8 (122 105 parameters), same inputs and base as `rgnn_cnn` | 0, 1, 2 |
| `cnn_refine_l` | **New control:** the same U-Net with base 32 (1 930 721 parameters), lr 5e-4 | 0, 1, 2 |
| `rgnn_cnn` | Graph refiner exactly as in the dev run (`GNN_HP`, 108 865 parameters) | 0, 1, 2 |
| `rgnn_full` (secondary) | Whole-map GNN on `rk_side`, exactly as in the dev run | 0, 1, 2 |
| `rgnn_xmap` (secondary) | Study model, weights `results_rms/models/rgnn_xmap_s{0,1,2}.pt` | 0, 1, 2 |
| `rk_side`, `idw` | Study classical arms, tuned settings (`results_rms/classical_hp.json`) | - |

Training seed s of every learned refiner refines `cnn_feat` seed s, so the spread of the base CNN is part of each arm's seed spread. Training as in the dev run: the study's 501 training maps x 8 transmitters, 8 000 steps, batch 2, AdamW, warm-up + cosine, best checkpoint on the study's 12 checkpoint val maps. Safety time limits per (arm, seed): `rgnn_cnn` and `rgnn_full` 100 min, `cnn_refine` 40 min, `cnn_refine_l` 60 min; a run stopped early is reported as such (dev: 76, 70 and 14 min).

## 3. Test set

- The 99 test maps of the RadioUNet loader split (the study's test maps).
- **2 transmitters per map**, role `gnn2test`, excluding the 4 transmitters the study scored on that map. The list is in `prereg_gnn2.json`.
- 3 densities (0.5% / 2% / 5%), **3 label draws** each, label role `gnn2test`.
- Disclosure: the test maps were scored once before, by the study (other transmitters, other label draws, other arms). None of the new arms has seen them; no test map is used for training, checkpointing or any choice.

## 4. Statistics and decision rule

Unit = test map (mean over transmitters, draws and seeds). Relative RMSE gain of A over B (positive = A better), sign-flip p-value (200 000 flips), bootstrap CI over maps (10 000), Holm within each family; the study's `R.STAT` settings.

| Family | Contrasts | Tests |
|---|---|---|
| `primary` | `rgnn_cnn` vs `cnn_feat`, `cnn_idw`, `cnn_refine`, `cnn_refine_l` | 12 |
| `secondary_full` | `rgnn_full` vs `cnn_feat` (non-inferiority, 5% margin), `rgnn_full` vs `rgnn_xmap` | 6 |
| `context` (descriptive) | `cnn_idw`, `cnn_refine`, `cnn_refine_l` vs `cnn_feat`; `cnn_feat` and `rgnn_cnn` vs `rk_side` | 15 |

**Positive result (primary):** against **each** of the four comparators, a win at >= 2 of 3 densities (gain >= 2%, CI lower bound > 0, p_holm < 0.05) and no density where `rgnn_cnn` is significantly worse (CI upper bound < 0, p_holm < 0.05). Anything else is reported as not positive, with the per-comparator counts.

How the outcomes read:
- Positive: a graph refiner improves a strong CNN beyond a training-free correction and beyond learned CNN corrections up to 18x its size.
- Wins against `cnn_feat` and `cnn_idw` but not against `cnn_refine_l`: learning a correction of the CNN helps, but a big enough CNN does it as well; not a GNN-specific result.
- Secondary: `rgnn_full` non-inferior = CI lower bound > -5% at >= 2 of 3 densities; "beats" = a win at >= 2 of 3 and never significantly worse.

## 5. Checks (gates, run on the 12 checkpoint val maps before any test map is read)

1. **Hidden pixels:** for seed 0 of every learned arm, raising the target of every unlabelled pixel by 50 dB must change no prediction by more than 1e-4 dB (3 densities x 12 maps). Fail = stop before the test maps.
2. **Labels are used:** for `rgnn_cnn` seed 0, permuting the label values across label positions must raise the mean RMSE. Fail = stop.
3. **Disjointness:** test maps are not in the training or checkpoint maps; the test transmitters are not the study's test transmitters (asserted in the notebook).

## 6. Runs

Two Kaggle notebooks from the same generator (`make_gnn2_notebooks.py`), both embedding the same module and frozen record:
- `compileartisan/rmbench-gnn2-confirm` (stage `primary`): `cnn_feat`, `cnn_idw`, `cnn_refine`, `cnn_refine_l`, `rgnn_cnn`, `rk_side`, `idw`. About 7 GPU h.
- `compileartisan/rmbench-gnn2-full` (stage `full`): `rgnn_full`, `rgnn_xmap`, `cnn_feat`, `rk_side`. About 4.5 GPU h.

Each writes `results_gnn2_confirm/confirm_<stage>_eval.jsonl` and computes the families whose arms it contains: `primary` and `context` in stage `primary`, `secondary_full` in stage `full`. Every family lies entirely inside one stage, so Holm is applied within a complete family. `cnn_feat` and `rk_side` are scored in both stages on the same transmitters and draws (identical by construction; reported once, from stage `primary`).

## 7. Forking paths and deviations (disclosed)

- The large control `cnn_refine_l` and the two-transmitter, three-draw test design were added after seeing the dev results, to make the primary test harder, not easier.
- Settings of all new arms are the dev-run settings; none were tuned on test or val maps beyond the dev run's single configuration.
- The `cnn_feat` weights are post-hoc retrains (the study's confirmatory CNN weights were lost).
- `rmbench_gnn2.py` changed after the dev run only by additions (the `cnn_refine_l` arm, `REFINERS`, seed-aware executor, test transmitters, checks, families); the dev-run version had sha256 `85d4e673feb39bbb` (commit `79abd24`).
- Technical failures (out of memory, time limit) are fixed and logged in `run_log.json`; a rerun after a technical failure is not a forking path as long as no test result was read.

---

## 8. Results (added after the runs, 2026-12-10; nothing in sections 1-7 was changed)

Runs: `compileartisan/rmbench-gnn2-confirm` (stage `primary`, 10:22-16:41 UTC) and `compileartisan/rmbench-gnn2-full` (stage `full`, 11:20-15:44 UTC), Tesla T4, 10.8 GPU h together. Every arm trained the full 8 000 steps (no time limit reached, `notes` empty). All three `cnn_feat` weight files matched the manifest. Checks: hidden-pixel changes at most 5.3e-5 dB for every trained arm (limit 1e-4); `rgnn_cnn` with shuffled labels 12.72 dB vs 1.25 dB with true labels. All passed, so the test maps were scored. Files: `results_gnn2_confirm/` (`confirm_<stage>_eval.jsonl` = 99 maps x 2 transmitters x 3 densities x 3 draws per predictor; contrasts, RMSE tables, secondary metrics, model info, training histories, run logs).

**Mean RMSE (dB), 99 test maps, mean over 3 seeds:**

| Arm | Params | 0.5% | 2% | 5% |
|---|---|---|---|---|
| `idw` | - | 3.646 | 2.665 | 2.263 |
| `rk_side` | - | 2.927 | 2.419 | 2.169 |
| `rgnn_xmap` | 14 089 | 2.648 | 2.129 | 1.918 |
| `rgnn_full` | 108 865 | 1.779 | 1.437 | 1.296 |
| `cnn_feat` | 10.9 M | 1.715 | 1.425 | 1.326 |
| `cnn_idw` | - | 1.867 | 1.609 | 1.495 |
| `cnn_refine` | 122 105 + CNN | 1.589 | 1.270 | 1.152 |
| `rgnn_cnn` | 108 865 + CNN | 1.538 | 1.229 | 1.107 |
| `cnn_refine_l` | 1 930 721 + CNN | **1.459** | **1.105** | **0.962** |

**Primary decision: NOT POSITIVE.** `rgnn_cnn` wins against `cnn_feat` (+10.6 / +13.9 / +16.7%), `cnn_idw` (+18.2 / +24.2 / +26.5%) and `cnn_refine` (+3.6 / +3.6 / +4.3%, better on 86-89% of maps), all p_holm < 1e-5, but it is **significantly worse than the large CNN refiner** `cnn_refine_l` at every density (-5.3 / -11.1 / -14.8%, CI -6.1 to -4.4 / -12.3 to -9.9 / -16.2 to -13.4; worse on 93-98% of maps). The rule requires a win against all four comparators, so the result is not positive. Read as section 4 says: learning a correction of the CNN helps a lot, but a large enough CNN does it better than the graph; this is not a GNN-specific result. The dev-run advantage over the size-matched refiner (7-8.5%) shrank to 3.6-4.3% on the test maps.

**Secondary decision: `rgnn_full` is non-inferior to `cnn_feat`, does not beat it.** -3.2% (CI -4.1 to -2.3, significantly worse) / -0.4% (CI -1.1 to +0.4, equivalent) / +2.7% (CI +2.0 to +3.5, a win) at 0.5% / 2% / 5%; CI lower bound > -5% at 3 of 3 densities. Against `rgnn_xmap`: +33.2 / +32.6 / +32.3%, better on every map. A whole-map GNN with 1% of the CNN's parameters matches it on held-out maps; this is the confirmed GNN result of this round.

**Other observations (descriptive).** IDW of the CNN's label errors hurts much more on the test maps than on val (-9.6 to -13.8% vs -1.9 to -3.3%). `cnn_refine_l` trained in 21 min per seed against 76 min for `rgnn_cnn`. Training-seed spread of the mean RMSE is small (`rgnn_cnn` 1.275 / 1.281 / 1.317 dB, `cnn_refine_l` 1.185 / 1.161 / 1.181 dB, means over all cells), far below the gaps above.

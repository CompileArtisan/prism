# GNN v3 on RadioMapSeer: confirmatory plan for `rgnn_unet` (frozen before the run)

Follows `PLAN_gnn3_DEV.md`, whose pre-written rule sends `rgnn_unet` to a confirmatory run (it beat `cnn_refine_l` by 5.2-6.8% and the 1.5x larger `cnn_refine_xl` by 3.3-3.5% on 88 val maps, seed 0). This file, `rmbench_gnn3.py` and `results_gnn3_confirm/prereg_gnn3.json` are committed and pushed **before** the Kaggle runs; the notebooks refuse to run if the module or the frozen record differ from the committed hashes.

Written 2026-12-11, after the GNN v3 dev results and before any confirmatory result.

## 1. Questions

**Primary:** on held-out RadioMapSeer test maps, does `rgnn_unet` (a U-Net refiner of the CNN with a graph head: label attention to the 8 nearest labels with line-of-sight edge features, plus local and coarse message passing; 2.04 M parameters) give lower RMSE than U-Net refiners of the same CNN with about the same (`cnn_refine_l`, 1.93 M) and 1.5x as many parameters (`cnn_refine_xl`, 3.01 M)?

**Ablation (decides the wording):** does `rgnn_unet` beat `unet_attn`, the same U-Net with the same two label-attention layers but no graph message passing (1.99 M parameters)?

## 2. Arms

All refine `cnn_idw` built on `cnn_feat` seed s (s = 0, 1, 2), are zero-initialised, and are trained exactly as in the dev round (501 training maps x 8 transmitters, 8 000 steps, batch 2, AdamW lr 5e-4, weight decay 1e-5, warm-up + cosine, best checkpoint on the 12 checkpoint val maps). Settings = `HP3` / `REFINE_L_HP` in `rmbench_gnn3.py` / `rmbench_gnn2.py`, unchanged from the dev round.

| Arm | Parameters | Seeds | Time limit per seed (dev time) |
|---|---|---|---|
| `rgnn_unet` | 2 041 634 | 0, 1, 2 | 120 min (87) |
| `cnn_refine_l` | 1 930 721 | 0, 1, 2 | 40 min (21) |
| `cnn_refine_xl` | 3 014 361 | 0, 1, 2 | 45 min (26) |
| `unet_attn` (ablation) | 1 989 794 | 0, 1, 2 | 60 min (not run before) |
| `cnn_feat` | 10.9 M | 0, 1, 2 (weights from `cnn_weights_backup.zip`, sha256 checked) | - |

## 3. Test set

- The 99 test maps (RadioUNet loader split).
- **2 transmitters per map that no analysis has scored on that map**: role `gnn3test`, excluding the study's 4 and GNN v2's 2 transmitters (list in `prereg_gnn3.json`).
- 3 densities (0.5% / 2% / 5%), 3 label draws each (label role `gnn3test`).
- Disclosure: the test maps have been scored twice before (README test-map ledger); the transmitters and label draws are new; no test map is used for training, checkpointing or any choice.

## 4. Statistics and decision rule

Unit = test map (mean over transmitters, draws and seeds). Relative RMSE gain of A over B, sign-flip p (200 000 flips), bootstrap CI over maps (10 000), Holm within family (`R.STAT`).

| Family | Contrasts | Tests |
|---|---|---|
| `primary` | `rgnn_unet` vs `cnn_refine_l`, vs `cnn_refine_xl` | 6 |
| `ablation` | `rgnn_unet` vs `unet_attn` | 3 |
| `context` (descriptive) | `cnn_refine_xl` vs `cnn_refine_l`, `unet_attn` vs `cnn_refine_l`, `rgnn_unet` vs `cnn_feat` | 9 |

**Positive result (primary):** against **both** `cnn_refine_l` and `cnn_refine_xl`, a win (gain >= 2%, CI lower bound > 0, p_holm < 0.05) at >= 2 of 3 densities and no density where `rgnn_unet` is significantly worse. Otherwise: not positive.

**Wording rule (ablation):**
- Primary positive and ablation `rgnn_unet` wins against `unet_attn` at >= 2 of 3 densities, never significantly worse: "a graph head (label attention plus message passing) on a CNN refiner beats CNN refiners with up to 1.5x its parameters; the message passing contributes beyond label attention alone."
- Primary positive, ablation not: "a label-attention head on a CNN refiner beats larger CNN refiners; graph message passing adds no measurable gain beyond the label attention." (Label attention is message passing on the bipartite label-to-pixel graph, but the claim must name it.)
- Primary not positive: report as such; no GNN-component claim.

## 5. Checks (gates, on the 12 checkpoint val maps, before any test map is read)

1. Hidden pixels: for seed 0 of every trained arm, raising the target of every unlabelled pixel by 50 dB changes no prediction by more than 1e-4 dB. Fail = stop.
2. Labels are used: `rgnn_unet` seed 0 with label values permuted across positions has higher RMSE than with true labels. Fail = stop.
3. Disjointness and new transmitters: asserted in the notebook against the frozen list.

## 6. Runs

Two Kaggle notebooks from `make_gnn3_confirm.py`, embedding the same module and frozen record:
- `compileartisan/rmbench-gnn3-confirm` (stage `primary`): trains `cnn_refine_l`, `cnn_refine_xl`, `rgnn_unet`; scores them and `cnn_feat`; computes `primary` and the `context` contrasts it can. About 7.5 GPU h.
- `compileartisan/rmbench-gnn3-ablation` (stage `ablation`): trains and scores `unet_attn`, scores `cnn_feat`. About 2.5 GPU h.

The `ablation` family and the `unet_attn` context contrast are computed by `python make_gnn3_confirm.py report` on the union of the two eval files. Pairing check: `cnn_feat` (fixed weights) must give the same RMSE in both files for every (map, transmitter, density, draw), within 1e-5 dB, otherwise the ablation is not reported as paired.

## 7. Forking paths and deviations (disclosed)

- `rgnn_unet` was selected in the dev round from two candidate graph arms (the other failed); the selection rule was written before the dev run.
- `unet_attn` is new here; it is an ablation that can only weaken the wording, not create the primary claim.
- The `cnn_feat` weights are post-hoc retrains of the study's lost confirmatory weights.
- `rmbench_gnn3.py` changed after the dev round only by additions (`unet_attn`, `LABEL_ARMS`, `test_txs3`, checks, `merge_stages`, `CONFIRM3_FAMILIES`, `decide_confirm3`); the dev-round module had sha256 `cb742c37f6cbd8de`.
- Technical failures are fixed and logged in `run_log_<stage>.json`; a rerun after a technical failure is not a forking path as long as no test result was read.

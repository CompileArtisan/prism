# GNN v2 on RadioMapSeer: exploratory dev plan (written before any run)

Status: **exploratory**, val maps only. Nothing here is confirmatory. The frozen RadioMapSeer study (`results_rms/prereg_rms.json`, sha256 `7af0fc51771d6ac9`) is not touched: `rmbench_rms.py` is imported unchanged (module sha256 `0896363c77b45520`, checked at start), and no test map is read.

Written: 2026-12-09, before the first real-data run. Code: `rmbench_gnn2.py` (written by `rmbench_gnn2.ipynb`). Kaggle notebook: `compileartisan/rmbench-gnn2`.

## 1. Why

In the confirmatory run the GNNs beat `rk_side` by 10-12%, but a plain CNN beats them by 36-70%. Reading the code and results points to one main cause and one secondary cause:

1. **Receptive field.** The GNNs run on separate 64x64 tiles (stride 64, no overlap; everything outside a tile counts as building). The tuned `gnn_kim` (depth 4, r2 = 32) sees about 22 px around a pixel. At 0.5% labels that area holds about 5 labels before walls cut edges. With no labels, `gnn_kim` already matches IDW at 0.5% (check 5). The GNN LOS error is 3.1-3.8 dB against 2.0-2.1 dB for the CNNs, and large LOS errors need wide context. The CNN sees the whole 256x256 map.
2. **Capacity and search grid.** Tuning chose the top of the grid for width (96), depth (4, `gnn_kim`) and r2 (32). The GNNs have 14-52 k parameters against 10.9 M.

## 2. Arms

All learned arms predict a residual from the per-map trend (as in the study), are trained across the 501 training maps (8 transmitters per map, the study's training pool), 8 000 steps, AdamW, warm-up + cosine, gradient clip 1.0, loss on outdoor non-label pixels, checkpoint selection every 500 steps on the study's 12 checkpoint val maps. **One training seed** (seed 0). Hyper-parameters are fixed here and are **not searched**.

| Arm | What it is | Base it refines |
|---|---|---|
| `idw`, `rk_side` | Classical, the study's tuned settings (`classical_hp.json`) | - |
| `rgnn_xmap` | The study's confirmatory model, seed 0 (`results_rms/models/rgnn_xmap_s0.pt`) | `rk_side` |
| `cnn_feat` | The study's CNN with the six features, seed 0. Weights from `cnn_weights_backup.zip` (a post-hoc retrain, not the confirmatory file); retrained with the study's tuned settings if the zip is missing | - |
| `cnn_idw` | **Control, training-free:** `cnn_feat` + IDW of `cnn_feat`'s errors at the labels (p = 1.5, K = 8, the tuned `rk_side` IDW settings) | `cnn_feat` |
| `rgnn_full` | **New GNN:** whole-map graph (no tiles), local obstruction-aware edges (r2 = 4.5, no LOS-state condition), **label attention** from each pixel to its 8 nearest labels at any distance (edge features: offset, distance, line-of-sight between pixel and label, blocked fraction of the segment, label residual, base error at the label, feature difference), and a **coarse path** (8x8-pixel cells, 4 message-passing layers over cells, r2 = 8 cells, about 90 px of context). Width 64, 4 heads, 2 fine layers, 4 coarse layers, zero-initialised head | `rk_side` |
| `rgnn_cnn` | **New GNN refiner:** the same network as `rgnn_full` | `cnn_idw` |
| `cnn_refine` | **Control for `rgnn_cnn`:** small U-Net (`CompactUNet`, base 8, depth 4; 122 105 parameters against 108 865 for the GNN) with the same inputs as `rgnn_cnn` and the same base, zero-initialised output | `cnn_idw` |

Fixed settings: GNN lr 1e-3, weight decay 1e-5, batch 2 maps; `cnn_refine` lr 5e-4, weight decay 1e-5, batch 2. `cnn_feat` is frozen inside `rgnn_cnn`, `cnn_refine` and `cnn_idw`.

## 3. Evaluation set

- Maps: val maps 12-99 of the RadioUNet loader split (**88 maps**). Val maps 0-11 are the checkpoint maps and are excluded.
- One transmitter per map, drawn with role `gnn2eval` and required to differ from the transmitters the study used on that map for tuning (`tuneval`) and checkpointing (`ckpt`).
- Label densities 0.5% / 2% / 5%, **2 label draws** each, label role `gnn2eval`.
- Caveat stated in advance: the classical, `rgnn_xmap` and `cnn_feat` settings were tuned on the val maps (different transmitters and label draws). That favours the baselines, not the new arms.

## 4. Questions and decision rules (fixed before running)

Unit = map (mean over draws). Relative RMSE gain of A over B (positive = A better), bootstrap CI over maps, sign-flip p (20 000 flips), Holm within each question. "Win at a density" = gain >= 2%, CI lower bound > 0 and p_holm < 0.05. "Significantly worse" = CI upper bound < 0 and p_holm < 0.05.

| Question | Contrasts | Passes if |
|---|---|---|
| **Q1** Does fixing the receptive field help the GNN? | `rgnn_full` vs `rgnn_xmap` | gain >= 5% with CI lower bound > 0 and p_holm < 0.05 at >= 2 of 3 densities |
| **Q2** Can a GNN alone match the CNN? | `rgnn_full` vs `cnn_feat` | **non-inferior:** CI lower bound > -5% at >= 2 of 3 densities. **Beats:** a win at >= 2 of 3 densities and never significantly worse |
| **Q3** Does a graph refiner improve the CNN beyond simple controls? | `rgnn_cnn` vs `cnn_feat`, vs `cnn_idw`, vs `cnn_refine` | a win against **each** of the three at >= 2 of 3 densities, and never significantly worse than any of them |
| Context (descriptive) | `cnn_idw` vs `cnn_feat`, `cnn_refine` vs `cnn_feat`, `cnn_feat` vs `rk_side`, `rgnn_xmap` vs `rk_side`, `rgnn_full` vs `rk_side` | - |

What happens next:
- **Q3 passes:** write a frozen confirmatory plan for `rgnn_cnn` against `cnn_feat`, `cnn_idw` and `cnn_refine` (3 seeds each), scored on the 99 test maps with transmitters the study never used there. Disclose that the test maps were scored once before, by other arms.
- **Q3 fails, Q2 passes (non-inferior or beats):** the same for `rgnn_full` against `cnn_feat`.
- **Both fail:** report the negative result. If Q1 passes, the receptive field was a real cause but not enough; if Q1 fails, it was not the main cause.
- `rgnn_cnn` winning against `cnn_feat` but not against `cnn_idw` means the gain comes from correcting the CNN at the labels, which plain IDW already does; that is **not** a GNN result.
- `rgnn_cnn` winning against `cnn_idw` but not against `cnn_refine` means learning a correction helps, but the graph does not; also **not** a GNN result.

## 5. Forking paths (disclosed)

- The architecture and its settings were chosen by reasoning about the confirmatory results (which used the test maps), not by search on these val maps. No configuration will be changed after seeing these results without labelling the new run as a second exploratory round.
- One seed. Seed spread in the study was 0.01-0.03 dB for `rgnn_xmap` and the CNNs, small against the margins above, but `gnn_kim` reached 0.06-0.09 dB.
- `cnn_feat` here is a post-hoc retrain (the confirmatory CNN weights were lost); its checkpoint val RMSE was within 0.05 dB of the original.
- `cnn_idw`, `rgnn_cnn` and `cnn_refine` find the K nearest labels on the GPU (`torch.topk`); `rk_side` uses `cKDTree`. Where the K-th and (K+1)-th nearest labels are at exactly the same distance (common on the pixel grid) the two can pick a different label; everywhere else they agree to 1e-7 (smoke test). `rk_side` and `rgnn_full`'s base use the study's own code.
- If a run fails for a technical reason (out of memory, timeout) the fix is recorded in the notebook and in this file, and the run is repeated; that is not a forking path as long as no result was seen.

---

## 6. Results (run 2026-12-09, Kaggle `compileartisan/rmbench-gnn2` version 1; added after the run)

Run: Tesla T4, 3.0 GPU h (19:56-22:56 UTC). Nothing was changed after the plan above was written; no fallback was needed (`run_log.json`: no notes, batch 2 for all arms). `cnn_feat` = `cnn_weights_backup.zip`, sha256 matches the manifest (post-hoc retrain). Files: `results_gnn2/` (`dev_eval.jsonl` 4 224 rows = 8 arms x 88 maps x 3 densities x 2 draws; `dev_contrasts.csv`, `dev_rmse_table.csv`, `dev_secondary.csv`, `models_info.csv`, `train_hist.json`, `run_log.json`, `kaggle_run.log`, weights of the three new arms).

**Consistency with the study.** On these val maps `rk_side`, `rgnn_xmap` and `cnn_feat` score 2.83 / 2.36 / 2.12, 2.57 / 2.07 / 1.88 and 1.64 / 1.37 / 1.27 dB, 3-5% below their confirmatory test values (2.95 / 2.45 / 2.20, 2.67 / 2.15 / 1.94, 1.73 / 1.44 / 1.35), the same direction as the study's own val-vs-test gap.

**Mean RMSE (dB), 88 eval maps, 0.5% / 2% / 5% labels:**

| Arm | Params | 0.5% | 2% | 5% |
|---|---|---|---|---|
| `idw` | - | 3.607 | 2.653 | 2.265 |
| `rk_side` | - | 2.830 | 2.362 | 2.123 |
| `rgnn_xmap` (study) | 14 089 | 2.574 | 2.075 | 1.878 |
| `rgnn_full` (new) | 108 865 | 1.697 | 1.389 | 1.262 |
| `cnn_feat` (study) | 10 932 401 | 1.644 | 1.367 | 1.273 |
| `cnn_idw` (control) | - | 1.675 | 1.412 | 1.301 |
| `cnn_refine` (control) | 122 105 (+ CNN) | 1.563 | 1.270 | 1.162 |
| `rgnn_cnn` (new) | 108 865 (+ CNN) | **1.469** | **1.186** | **1.071** |

**Decision (section 4 rules):**
- **Q1 passes.** `rgnn_full` vs `rgnn_xmap`: +34.3 / +33.3 / +33.0% (CI 33.4-35.2 / 32.2-34.4 / 31.8-34.2), better on 100% of maps. Fixing the receptive field was the main cause of the GNN deficit.
- **Q2: non-inferior, does not beat.** `rgnn_full` vs `cnn_feat`: -2.7% (CI -3.9 to -1.6, p_holm < 0.001, worse) / -0.9% (CI -2.1 to +0.3, ns) / +1.6% (CI +0.3 to +3.0, p_holm 0.048, below the 2% win threshold). CI lower bound > -5% at 3 of 3 densities. A GNN with 1% of the CNN's parameters matches it.
- **Q3 passes.** `rgnn_cnn` vs `cnn_feat` +11.2 / +13.7 / +16.4%, vs `cnn_idw` +12.8 / +16.5 / +18.1%, vs `cnn_refine` +6.8 / +7.3 / +8.5% (CI lower bounds 5.7 / 6.1 / 7.2%); p_holm < 0.001 everywhere; better than `cnn_feat` and `cnn_idw` on 100% of maps and than `cnn_refine` on 97-100%. The 5th percentile of the per-map gain over `cnn_refine` is +1.6 to +2.4%.
- Context: IDW of the CNN's label errors **hurts** (`cnn_idw` vs `cnn_feat` -1.9 / -3.3 / -2.1%), so the gain is not plain residual kriging; a learned CNN correction helps (+4.2 / +6.3 / +7.9%), and the graph correction helps about twice as much.
- Secondary metrics: `rgnn_cnn` is lowest in every region (LOS 1.47 / 1.43 / 1.39, NLOS 1.69 / 1.31 / 1.15, within 10 px of a building edge 1.91 / 1.59 / 1.45 dB) and highest on the coverage metric (`bacc_q25` 0.951 / 0.968 / 0.978).

**Caveats.** Exploratory: val maps whose transmitters and label draws are new but whose maps were used to tune the study's arms; one training seed; `cnn_feat` is a retrain. `rgnn_cnn` took 76 min to train against 14 min for `cnn_refine` (same 8 000 steps; `cnn_refine`'s checkpoint curve was flat over the last 1 500 steps, 1.344 -> 1.341 dB, so more steps would likely add little). `cnn_refine` is a small U-Net (122 k parameters); whether a much larger CNN refiner closes the gap was not tested. The hidden-pixel leak test was run on synthetic maps only (smoke test), not on RadioMapSeer. Inference: `rgnn_cnn` 0.15 s per map vs 0.03 s for `cnn_feat` (T4).

**Next step per section 4:** a frozen confirmatory plan for `rgnn_cnn` (Q3 passed).

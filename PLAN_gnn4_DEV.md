# GNN v4 on RadioMapSeer: label layouts and a compute-matched control (exploratory dev plan, written before any run)

Status: **exploratory**, val maps only. Follows the GNN v3 confirmatory result (`PLAN_gnn3_CONFIRM.md` section 8): `rgnn_unet` (U-Net refiner + graph head) beat `cnn_refine_l` by 3.8-6.0% and the 1.5x larger `cnn_refine_xl` by 2.3-3.4% on 99 test maps, with labels scattered uniformly at random. Two weaknesses of that claim motivate this round:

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

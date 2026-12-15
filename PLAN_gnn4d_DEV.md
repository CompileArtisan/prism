# GNN v4d on RadioMapSeer: the clustered-label win at equal training time (exploratory dev plan, written before the run)

Status: **exploratory**, val maps only. Written 2026-12-16, before the run, and pushed to `main` before the notebook is started; the notebook checks this file's sha256 and refuses to run if it changed.

Code: `rmbench_gnn4d.py` (imports `rmbench_rms`, `rmbench_gnn3`, `rmbench_gnn4`, `rmbench_gnn4b` unchanged), smoke test `smoke_gnn4d.py`, notebook generator `make_gnn4d_dev.py`, Kaggle `compileartisan/rmbench-gnn4d-dev`. Weights: the private dataset `compileartisan/prism-gnn4-weights` (hashes checked as in GNN v4b).

## 1. Background and question

GNN v4c (confirmatory, POSITIVE): under clustered labels (`cluster`, `route`), `rgnn_unet_long` beats `cnn_refine_xl_long` by 2.7-5.0% when both are trained for 26 400 steps.

That is equal steps, not equal compute. On a T4, `rgnn_unet_long` takes 17 328 s to train (mean of 3 seeds) and `cnn_refine_xl_long` 5 340 s, a ratio of 3.2x. The obvious objection: a CNN refiner given the same training time would close the gap. GNN v4 showed that more steps help the CNN refiner a lot (16-21% from 8 000 to 26 400 steps at random labels; 3-8% under `cluster` / `route`).

**Question: at equal training time, does `rgnn_unet_long` still beat the CNN refiner under `cluster` and `route`?**

## 2. Arms (seed 0, `cnn_feat` seed 0 underneath)

| Arm | Weights | Steps | Training time (T4) |
|---|---|---|---|
| `cnn_refine_xl_xlong` | **new, trained here** (`HP3["cnn_refine_xl"]`), time limit 420 min | 85 800 (3.25 x 26 400) | about 4.8 h expected |
| `rgnn_unet_long` | GNN v4b (seed 0) | 26 400 | 4.6 h |
| `cnn_refine_xl_long` | GNN v4 (seed 0) | 26 400 | 1.5 h |

- Same recipe for every arm: AdamW lr 5e-4, batch 2, 5% warm-up + cosine over the whole run, gradient clip 1.0, best checkpoint on the 12 checkpoint maps (every 500 steps). Only the step count changes.
- The step count is fixed from the measured times (3.24x), not tuned. The actual training time is reported. If it stops at the time limit, the steps done are reported and the run is still scored.

## 3. Evaluation and decision rule

- **Data:** the GNN v4 / v4b evaluation set: val maps 12-99 (88 maps), the GNN v2 dev transmitter per map, 4 layouts x 3 densities x 2 label draws, the same draws (role `gnn4eval`).
- **Statistics:** unit = map; relative RMSE gain, bootstrap CI, sign-flip p (`G.STAT2`), Holm within family per layout (`G4.run_families4`).
- **Families:**
  - `primary`: `rgnn_unet_long` vs `cnn_refine_xl_xlong`;
  - `context` (descriptive): `cnn_refine_xl_xlong` vs `cnn_refine_xl_long` (what the extra steps buy), and `rgnn_unet_long` vs `cnn_refine_xl_long` (must reproduce the GNN v4b numbers; same weights, maps and draws).
- **Verdict per layout, `cluster` and `route`** (`rmbench_gnn4d.decide`), for the graph model against `cnn_refine_xl_xlong`:
  - `GRAPH_WINS`: wins (gain >= 2%, CI lower bound > 0, p_holm < 0.05) at >= 2 of 3 densities, and never significantly worse.
  - `CNN_WINS`: significantly worse (p_holm < 0.05, CI upper bound < 0) at >= 2 of 3 densities, and never wins.
  - `NEITHER`: otherwise.
- **Overall:** `EQUAL_COMPUTE_LEAD` iff both `cluster` and `route` are `GRAPH_WINS`; otherwise `EQUAL_STEPS_ONLY`. `random` and `hole` are reported with the same verdicts, descriptive only.

What happens next:
- **`EQUAL_COMPUTE_LEAD`:** a frozen confirmatory round. It would train 2 more `cnn_refine_xl_xlong` seeds (about 10 GPU h), then score all 3 seeds of both arms on the 99 test maps with 2 more never-scored transmitters per map. Claim wording: "at equal training time".
- **`EQUAL_STEPS_ONLY`:** the GNN v4c claim stays as worded (equal steps). The README states what equal training time gives the CNN (the per-layout verdicts and gains above), and no further confirmatory round is run on this question.

Expectation written before the run (for honesty, not a rule): the extra steps help the CNN less than the first 3.3x did (diminishing returns; under `cluster` / `route` the first 3.3x gave only 3-8%). The graph model's 3.6-4.9% dev margin (seed 0) probably shrinks to about 1-3%. `NEITHER` at one or both layouts is the most likely outcome, and `EQUAL_COMPUTE_LEAD` is less likely than not.

## 4. Gates (12 checkpoint maps, before any eval map is scored; all must pass)

- **Hidden-pixel gate**, all three arms, under all 4 layouts. It is the GNN v4c gate: shifts of 0, 50 and 500 dB, failing iff the 500 dB change exceeds 1e-3 dB or 4x the 50 dB change.
- **Shuffled-label check**, all three arms: RMSE with shuffled label values must be higher than with the true ones.
- **Weights:** the loaded files must match their recorded sha256 (`results_rms/models_manifest.json`, `results_gnn4/`, `results_gnn4b/`). The new file's sha256 goes into `run_log.json`.

## 5. Forking paths (disclosed)

- This round was chosen after GNN v4c, to test its main limitation; the question is the obvious one, not chosen from data.
- One seed (seed 0), as in every dev round. GNN v4c showed that the size of the effect depends on the seed (seed 2: 0-2%); seed 0 was one of the seeds with a large effect (test maps 3.5-6.5%), so a dev win here is weaker evidence than it looks, and a dev loss is stronger.
- The val maps and label draws have been scored in GNN v4 and v4b; no model was selected on them.
- Equal training time is measured on a T4 with this code; it is not a hardware-independent compute measure (FLOPs were not counted).

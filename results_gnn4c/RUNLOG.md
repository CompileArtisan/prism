# GNN v4c run log

Kept outside `PLAN_gnn4c_CONFIRM.md` because every notebook checks that the plan file is byte-identical to the frozen one.

**Training (2026-12-15, Kaggle `compileartisan`, Tesla T4, `rmbench-gnn4c-train-a` and `-train-b` version 1).** All four models reached the full 26 400 steps; no time-limit notes. Checkpoint-map numbers (12 maps, used for model selection only; no test map was loaded):

| Arm | Seed | Training time | Best ckpt-map RMSE (dB) | sha256 (first 16) |
|---|---|---|---|---|
| `rgnn_unet_long` | 1 | 17 164 s (4.8 h) | 0.954 | `ba2952ce3646ed75` |
| `cnn_refine_xl_long` | 1 | 5 212 s (1.4 h) | 0.940 | `c894251998b256bf` |
| `rgnn_unet_long` | 2 | 18 095 s (5.0 h) | 0.974 | `cbc69ae15e92f1e4` |
| `cnn_refine_xl_long` | 2 | 5 484 s (1.5 h) | 0.967 | `ace20f0c9df9f8bc` |

As with seed 0 (0.964 vs 0.952), the CNN refiner is slightly better on the checkpoint maps (random labels) at every seed. Full hashes are in `results_gnn4c/run_log_train_{a,b}.json`.

**Scoring (`rmbench-gnn4c-score` version 1, 2026-12-15 13:31-14:42 UTC).** All six weight files matched their recorded sha256. All gates passed:
- hidden-pixel: maximum change 1.7e-4 dB, not growing with the shift;
- shuffled labels: RMSE 0.93-0.97 rises to 12.1-12.8 dB.

The test maps were then scored: 28 512 rows (the evaluation took 58 min).

Decision by the frozen rule: **POSITIVE**.
- `cluster` +2.70 / +3.10 / +4.60% (pass, 3 of 3);
- `route` +2.79 / +3.00 / +5.02% (pass, 3 of 3);
- secondary `hole` +7.22 / +5.12 / +3.81%;
- secondary `random` -2.36 / -1.80 / +1.27%.

`python make_gnn4c_confirm.py report` on the downloaded files gives the same decision. Tables: `confirm4c_contrasts.csv`, `confirm4c_contrasts_by_seed.csv`, `confirm4c_rmse_table.csv`, `confirm4c_rmse_by_seed.csv`.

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

**Scoring:** `rmbench-gnn4c-score` version 1 pushed 2026-12-15 13:20 UTC; result pending.

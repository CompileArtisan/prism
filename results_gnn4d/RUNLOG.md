# GNN v4d run log

Kept outside `PLAN_gnn4d_DEV.md` because the notebook checks that the plan file is byte-identical to the pushed one.

**Run:** `compileartisan/rmbench-gnn4d-dev` version 1, 2026-12-16, Tesla T4.
- Training: `cnn_refine_xl_xlong` ran all 85 800 steps in 17 825 s (4.95 h), with no time-limit note. Best checkpoint-map RMSE was 0.837 dB. Weight sha256 is in `cnn_refine_xl_xlong_s0.sha256`.
- Gates: all passed.
  - hidden-pixel (0 / 50 / 500 dB): at most 1.5e-4 dB, not growing with the shift;
  - shuffled labels: RMSE 0.82-0.96 rises to 12.2-12.3 dB.
- Evaluation: 6 336 rows in 11.9 min.

**Decision by the pre-written rule: EQUAL_STEPS_ONLY.**
- `cluster`: NEITHER (+0.55 / -0.60 / -1.95%);
- `route`: CNN_WINS (-0.17 / -3.90 / -9.67%);
- random: CNN_WINS (-19.65 / -16.23 / -11.72%);
- `hole`: CNN_WINS (-10.98 / -19.99 / -18.29%).

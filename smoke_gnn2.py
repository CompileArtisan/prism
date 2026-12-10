"""CPU smoke test of rmbench_gnn2.py on synthetic maps (plumbing and invariants only; says nothing about RadioMapSeer).
Usage: python smoke_gnn2.py [out_dir]   (needs torch, numpy, scipy, pandas)"""
import sys, os, time, json, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import rmbench_rms as R
import rmbench_gnn2 as G
from scipy.spatial import cKDTree

torch = R.torch
torch.set_num_threads(4)
OUT = sys.argv[1] if len(sys.argv) > 1 else "results_gnn2_smoke"
shutil.rmtree(OUT, ignore_errors=True)
cfg = R.smoke_cfg(out_dir=OUT, n_synth_maps=30, split_counts=[14, 8, 8], n_tx_total=12)
cfg["classical_hp"] = json.load(open(Path(__file__).resolve().parent / "results_rms" / "classical_hp.json"))
R.init(cfg)
dev = R._STATE["device"]
sp = R.get_split(cfg)
pool = R.make_pool(cfg, sp["train"])
ckpt = R.make_val_ctxs(cfg, sp["val"], 2, "ckpt")
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, extra, flush=True)


# 1. rk_parts == study rk_side
ctx = R.get_ctx(*pool[0])
lab = R.make_lab(ctx, 0.05, np.random.default_rng(0), "random", min_labels=8)
q, mq, full = G.rk_parts(ctx, lab, cfg["classical_hp"]["rk_side"])
ref = R.rk_side_residual(ctx, lab, q, cfg["classical_hp"]["rk_side"], "ridge")
check("rk_parts == rk_side_residual", np.allclose(full, ref, atol=1e-6))

# 2. two small cnn_feat stand-ins (seeds 0, 1)
hp_c = dict(lr=1e-3, wd=0.0, base=8, depth=3)
cnns = {s: R.train_model("cnn_feat", hp_c, s, 30, cfg, pool, ckpt, verbose=False)[0] for s in (0, 1)}
cnn = cnns[0]
yR = R.predict_learned("cnn_feat", cnn, hp_c, ctx, lab, cfg)
it = G.make_item("cnn_idw", cfg, ctx, lab, with_target=False)
raw = G.cnn_raw(cnn, [it], dev)[0].cpu().numpy().ravel()
o = ctx.out.ravel(); yG = np.zeros_like(yR)
yG[o] = R.trend_map(ctx, lab).ravel()[o] + raw[o] * cfg["res_scale"]
check("cnn input matches rmbench_rms", np.allclose(yR, yG, atol=1e-4))

# 3. cnn_idw vs numpy IDW (pixels without a K-th neighbour tie)
y_ci = G.predict("cnn_idw", None, G.REFINE_HP, cfg, ctx, lab, cnn)
W, qq = ctx.W, np.flatnonzero(o)
err = lab.rlab - raw[lab.idx] * cfg["res_scale"]
hp_rk = cfg["classical_hp"]["rk_side"]
idw = R.idw_predict(R.coords_of(lab.idx, W), err, R.coords_of(qq, W), hp_rk["p"], hp_rk["K"])
d9, _ = cKDTree(R.coords_of(lab.idx, W)).query(R.coords_of(qq, W), k=9)
notie = ~np.isclose(d9[:, 7], d9[:, 8])
check("cnn_idw == cnn_feat + IDW of label errors (no-tie pixels)", np.allclose(y_ci[qq][notie], (yG[qq] + idw)[notie], atol=1e-3))

# 4. every learned arm equals its base at initialisation
HP = {"rgnn_full": dict(G.GNN_HP, width=16, n_coarse=2), "rgnn_cnn": dict(G.GNN_HP, width=16, n_coarse=2),
      "cnn_refine": dict(G.REFINE_HP, base=8, depth=3), "cnn_refine_l": dict(G.REFINE_L_HP, base=16, depth=3)}
yrk = R.predict_classical("rk_side", ctx, lab, cfg)
y0 = G.predict("rgnn_full", G.build_model("rgnn_full", HP["rgnn_full"]).to(dev), HP["rgnn_full"], cfg, ctx, lab)
check("rgnn_full at init == rk_side", np.allclose(y0[o], yrk[o], atol=1e-3))
for a in ("rgnn_cnn", "cnn_refine", "cnn_refine_l"):
    y1 = G.predict(a, G.build_model(a, HP[a]).to(dev), HP[a], cfg, ctx, lab, cnn)
    check(f"{a} at init == cnn_idw", np.allclose(y1, y_ci, atol=1e-4))
check("default cnn_refine_l is the large control", G.n_params(G.build_model("cnn_refine_l", G.default_hp("cnn_refine_l"))) > 1_000_000)

# 5. training (seeds 0 and 1, each refining its own cnn_feat seed)
M = {}
for a in ("rgnn_full", "rgnn_cnn", "cnn_refine", "cnn_refine_l"):
    for s in (0, 1):
        t0 = time.time()
        m, info = G.train(a, HP[a], cfg, pool, ckpt, steps=30, seed=s, cnn=None if a == "rgnn_full" else cnns[s],
                          ckpt_every=15, log_every=10**9, n_threads=1)
        M[(a, s)] = m
        if s == 0:
            check(f"train {a}", np.isfinite(info["best_ckpt_val_rmse"]), f"params {info['params']}, {time.time() - t0:.0f}s")

# 6. checks used as gates in the confirmatory run
for a in ("rgnn_full", "rgnn_cnn", "cnn_refine", "cnn_refine_l"):
    r = G.hidden_pixel_check(a, M[(a, 0)], HP[a], cfg, ckpt, None if a == "rgnn_full" else cnn)
    check(f"hidden-pixel check {a}", r["passed"], f"max change {r['max_abs_change_db']:.2e} dB")
r = G.shuffled_label_check("rgnn_cnn", M[("rgnn_cnn", 0)], HP["rgnn_cnn"], cfg, ckpt, cnn)
check("shuffled-label check runs", np.isfinite(r["rmse_shuffled"]), f"real {r['rmse_real']:.3f} vs shuffled {r['rmse_shuffled']:.3f} dB")

# 7. test transmitters avoid the study's test transmitters
for m in sp["test"]:
    tt = G.test_txs(cfg, m, 2)
    assert len(tt) == 2 and not set(tt) & set(R.pick_tx(cfg, m, cfg["n_tx_test"], "test")), (m, tt)
check("test_txs: 2 per map, none used by the study", True)

# 8. confirmatory executor with seeds, two transmitters per map, families, decision
P = {"rk_side": lambda c, l: R.predict_classical("rk_side", c, l, cfg)}
for s in (0, 1):
    P[f"cnn_feat@{s}"] = (lambda s: lambda c, l: R.predict_learned("cnn_feat", cnns[s], hp_c, c, l, cfg))(s)
    P[f"cnn_idw@{s}"] = (lambda s: lambda c, l: G.predict("cnn_idw", None, G.REFINE_HP, cfg, c, l, cnns[s]))(s)
    for a in ("rgnn_cnn", "cnn_refine", "cnn_refine_l"):
        P[f"{a}@{s}"] = (lambda a, s: lambda c, l: G.predict(a, M[(a, s)], HP[a], cfg, c, l, cnns[s]))(a, s)
op = Path(OUT) / "confirm_eval.jsonl"
df = G.run_eval(cfg, sp["test"], P, op, n_draws=2, role="gnn2test", tx_fn=lambda m: G.test_txs(cfg, m, 2))
df2 = G.run_eval(cfg, sp["test"], P, op, n_draws=2, role="gnn2test", tx_fn=lambda m: G.test_txs(cfg, m, 2))
check("executor rows and resume", len(df) == len(P) * len(sp["test"]) * 2 * 3 * 2 and len(df2) == len(df), f"{len(df)} rows")
check("seed column parsed", set(df[df.arm == "rgnn_cnn"].seed) == {0, 1} and set(df[df.arm == "rk_side"].seed) == {-1})
C = G.confirm_contrasts(df, cfg["alphas"], st=dict(R.STAT, n_perm=2000, n_boot=1000))
print(C[["family", "A", "B", "alpha", "gain_pct", "p_holm"]].round(3).to_string(index=False))
D = G.decide_confirm(C)
print(json.dumps(D))
check("decision computed over 4 primary comparators", set(D["primary"]["per"]) == {"cnn_feat", "cnn_idw", "cnn_refine", "cnn_refine_l"})
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)

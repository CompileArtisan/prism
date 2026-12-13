"""CPU smoke test of rmbench_gnn4.py on synthetic maps (plumbing and invariants only).
Usage: python smoke_gnn4.py [out_dir]"""
import sys, json, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import rmbench_rms as R
import rmbench_gnn2 as G
import rmbench_gnn3 as G3
import rmbench_gnn4 as G4

torch = R.torch
torch.set_num_threads(4)
OUT = sys.argv[1] if len(sys.argv) > 1 else "results_gnn4_smoke"
shutil.rmtree(OUT, ignore_errors=True)
cfg = R.smoke_cfg(out_dir=OUT, n_synth_maps=30, split_counts=[14, 8, 8], n_tx_total=12)
cfg["classical_hp"] = json.load(open(Path(__file__).resolve().parent / "results_rms" / "classical_hp.json"))
R.init(cfg)
sp = R.get_split(cfg)
pool = R.make_pool(cfg, sp["train"])
ckpt = R.make_val_ctxs(cfg, sp["val"], 2, "ckpt")
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, extra, flush=True)


# layouts: label count, label positions outdoor and distinct, test set disjoint from labels, determinism
ctx = R.get_ctx(*pool[0])
for lay in G4.LAYOUTS:
    for ai, a in enumerate(cfg["alphas"]):
        l1 = G4.make_lab_layout(ctx, a, G4.layout_rng(cfg, ctx.m, ctx.t, lay, ai, 0, "t"), lay, cfg["min_labels"])
        l2 = G4.make_lab_layout(ctx, a, G4.layout_rng(cfg, ctx.m, ctx.t, lay, ai, 0, "t"), lay, cfg["min_labels"])
        good = (l1.n == G4._n_labels(ctx, a, cfg["min_labels"]) or lay == "hole") and ctx.out.ravel()[l1.idx].all() \
            and len(np.unique(l1.idx)) == l1.n and not set(l1.idx) & set(l1.test_idx) and len(l1.test_idx) > 0 \
            and np.array_equal(l1.idx, l2.idx) and ctx.out.ravel()[l1.test_idx].all()
        check(f"layout {lay} alpha {a}", good, f"n {l1.n}, test {len(l1.test_idx)}")
rl = G4.make_lab_layout(ctx, 0.02, np.random.default_rng(0), "random", cfg["min_labels"])
rr = R.make_lab(ctx, 0.02, np.random.default_rng(0), "random", min_labels=cfg["min_labels"])
check("random layout == R.make_lab", np.array_equal(rl.idx, rr.idx) and np.allclose(rl.rlab, rr.rlab))

hp_c = dict(lr=1e-3, wd=0.0, base=8, depth=3)
cnn = R.train_model("cnn_feat", hp_c, 0, 30, cfg, pool, ckpt, verbose=False)[0]
HP = {"rgnn_unet": dict(G3.HP3["rgnn_unet"], width=16, n_coarse=2, ubase=8, depth=3),
      "unet_attn": dict(G3.HP3["unet_attn"], width=16, ubase=8, depth=3),
      "cnn_refine_xl": dict(G3.HP3["cnn_refine_xl"], base=16, depth=3),
      "cnn_refine_xl_long": dict(G4.HP4["cnn_refine_xl_long"], base=16, depth=3),
      "cnn_refine_l": dict(G.REFINE_L_HP, base=8, depth=3)}
M = {}
for a in HP:
    trn = G.train if G4.ARM_SRC[a] == "G" else G3.train
    M[a] = trn("cnn_refine_xl" if a == "cnn_refine_xl_long" else a, HP[a], cfg, pool, ckpt, steps=20, cnn=cnn, ckpt_every=10,
               log_every=10**9, n_threads=1)[0]
    G3.save(Path(OUT) / f"{a}.pt", M[a], HP[a], {})
    m2, _, _ = G4.load(Path(OUT) / f"{a}.pt", a)
    lab = G4.make_lab_layout(ctx, 0.05, np.random.default_rng(3), "cluster", cfg["min_labels"])
    check(f"train/save/load {a}", np.allclose(G4.predict(a, m2, HP[a], cfg, ctx, lab, cnn), G4.predict(a, M[a], HP[a], cfg, ctx, lab, cnn), atol=1e-5))

for a in ("rgnn_unet", "cnn_refine_xl_long"):
    r = G4.hidden_pixel_check4(a, M[a], HP[a], cfg, ckpt, cnn)
    check(f"hidden-pixel check4 {a}", r["passed"], f"{r['max_abs_change_db']:.2e}")

P = {"cnn_feat": lambda c, l: R.predict_learned("cnn_feat", cnn, hp_c, c, l, cfg)}
for a in HP:
    P[a] = (lambda a: lambda c, l: G4.predict(a, M[a], HP[a], cfg, c, l, cnn))(a)
txf = lambda m: R.pick_tx(cfg, m, 1, "gnn4eval")
df = G4.run_eval4(cfg, sp["val"], P, Path(OUT) / "dev4_eval.jsonl", G4.LAYOUTS, 2, "gnn4eval", txf)
df2 = G4.run_eval4(cfg, sp["val"], P, Path(OUT) / "dev4_eval.jsonl", G4.LAYOUTS, 2, "gnn4eval", txf)   # resume = no-op
check("run_eval4 rows + resume", len(df) == len(P) * len(sp["val"]) * len(G4.LAYOUTS) * 3 * 2 and len(df2) == len(df))
C = G4.run_families4(df, cfg["alphas"], G4.DEV4_FAMILIES, dict(R.STAT, n_perm=2000, n_boot=500), "exploratory")
D = G4.decide_layouts(C, dict(R.STAT))
print(json.dumps(D)[:400])
check("families4 + decide_layouts", set(C.layout) == set(G4.LAYOUTS) and set(D) == set(G4.LAYOUTS))
g, dg = G4.gap_growth(df)
print(g.round(2).to_string()); check("gap_growth", g.shape == (4, 3) and np.allclose(dg.loc["random"], 0))
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)

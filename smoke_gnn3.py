"""CPU smoke test of rmbench_gnn3.py on synthetic maps (plumbing and invariants only).
Usage: python smoke_gnn3.py [out_dir]"""
import sys, json, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import rmbench_rms as R
import rmbench_gnn2 as G
import rmbench_gnn3 as G3

torch = R.torch
torch.set_num_threads(4)
OUT = sys.argv[1] if len(sys.argv) > 1 else "results_gnn3_smoke"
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


hp_c = dict(lr=1e-3, wd=0.0, base=8, depth=3)
cnn = R.train_model("cnn_feat", hp_c, 0, 30, cfg, pool, ckpt, verbose=False)[0]
HP = {"rgnn_cnn_l": dict(G3.HP3["rgnn_cnn_l"], width=16, n_coarse=2),
      "rgnn_unet": dict(G3.HP3["rgnn_unet"], width=16, n_coarse=2, ubase=8, depth=3),
      "cnn_refine_xl": dict(G3.HP3["cnn_refine_xl"], base=16, depth=3)}
ctx = R.get_ctx(*pool[0])
lab = R.make_lab(ctx, 0.05, np.random.default_rng(0), "random", min_labels=8)
y_ci = G.predict("cnn_idw", None, G.REFINE_HP, cfg, ctx, lab, cnn)
for a in G3.NEW3:
    y = G3.predict(a, G3.build(a, HP[a]).to(R._STATE["device"]), HP[a], cfg, ctx, lab, cnn)
    check(f"{a} at init == cnn_idw", np.allclose(y, y_ci, atol=1e-4))

M = {}
for a in G3.NEW3:
    M[a], info = G3.train(a, HP[a], cfg, pool, ckpt, steps=30, cnn=cnn, ckpt_every=15, log_every=10**9, n_threads=1)
    check(f"train {a}", np.isfinite(info["best_ckpt_val_rmse"]), f"params {info['params']}, base {info['base_ckpt_val_rmse']:.3f} -> {info['best_ckpt_val_rmse']:.3f}")
    G3.save(Path(OUT) / f"{a}.pt", M[a], HP[a], info)
    m2, _, _ = G3.load(Path(OUT) / f"{a}.pt", a)
    check(f"save/load {a}", np.allclose(G3.predict(a, m2, HP[a], cfg, ctx, lab, cnn), G3.predict(a, M[a], HP[a], cfg, ctx, lab, cnn), atol=1e-5))

# hidden pixels: changing the target at unlabelled pixels must not change any prediction
c2 = R.get_ctx(*pool[1])
lab2 = R.make_lab(c2, 0.02, np.random.default_rng(1), "random", min_labels=8)
before = {a: G3.predict(a, M[a], HP[a], cfg, c2, lab2, cnn) for a in M}
keep = c2.y; yy = c2.y.copy().ravel(); msk = np.ones(yy.size, bool); msk[lab2.idx] = False; yy[msk] += 50.0
c2.y = yy.reshape(keep.shape)
after = {a: G3.predict(a, M[a], HP[a], cfg, c2, lab2, cnn) for a in M}
c2.y = keep
for a in M:
    check(f"no leak {a}", np.allclose(before[a], after[a], atol=1e-5))

P = {"cnn_feat": lambda c, l: R.predict_learned("cnn_feat", cnn, hp_c, c, l, cfg)}
cr = G.train("cnn_refine_l", dict(G.REFINE_L_HP, base=8, depth=3), cfg, pool, ckpt, steps=20, cnn=cnn, ckpt_every=10, log_every=10**9, n_threads=1)[0]
P["cnn_refine_l"] = lambda c, l: G.predict("cnn_refine_l", cr, dict(G.REFINE_L_HP, base=8, depth=3), cfg, c, l, cnn)
P["rgnn_cnn"] = lambda c, l: G.predict("cnn_idw", None, G.REFINE_HP, cfg, c, l, cnn)          # stand-in
for a in M:
    P[a] = (lambda a: lambda c, l: G3.predict(a, M[a], HP[a], cfg, c, l, cnn))(a)
df = G.run_eval(cfg, sp["val"], P, Path(OUT) / "dev3_eval.jsonl", n_draws=2, role="gnn3eval")
C = R.run_families(df, cfg["alphas"], "rmse", G3.DEV3_FAMILIES, dict(R.STAT, n_perm=2000, n_boot=1000), "rel", "exploratory")
D = G3.decide_dev(C)
print(json.dumps(D))
check("eval + families + decision", len(df) == len(P) * df["map"].nunique() * 6 and set(D) == {"rgnn_unet", "rgnn_cnn_l"})
# --- confirmatory additions: ablation arm, test transmitters, stage merge, decision ---
ha = dict(G3.HP3["unet_attn"], width=16, ubase=8, depth=3)
check("unet_attn at init == cnn_idw", np.allclose(G3.predict("unet_attn", G3.build("unet_attn", ha).to(R._STATE["device"]), ha, cfg, ctx, lab, cnn), y_ci, atol=1e-4))
ma, info = G3.train("unet_attn", ha, cfg, pool, ckpt, steps=30, cnn=cnn, ckpt_every=15, log_every=10**9, n_threads=1)
check("train unet_attn", np.isfinite(info["best_ckpt_val_rmse"]), f"params {info['params']}")
check("hidden-pixel check3 unet_attn", G3.hidden_pixel_check3("unet_attn", ma, ha, cfg, ckpt, cnn)["passed"])
check("hidden-pixel check3 rgnn_unet", G3.hidden_pixel_check3("rgnn_unet", M["rgnn_unet"], HP["rgnn_unet"], cfg, ckpt, cnn)["passed"])
r = G3.shuffled_label_check3("rgnn_unet", M["rgnn_unet"], HP["rgnn_unet"], cfg, ckpt, cnn)
check("shuffled-label check3 runs", np.isfinite(r["rmse_shuffled"]))
for m in sp["test"]:
    tt = G3.test_txs3(cfg, m, 2)
    used = set(R.pick_tx(cfg, m, cfg["n_tx_test"], "test")) | set(G.test_txs(cfg, m, 2))
    assert len(tt) == 2 and not set(tt) & used, (m, tt)
check("test_txs3: 2 per map, none scored before", True)
txf = lambda m: G3.test_txs3(cfg, m, 2)
PA = {"cnn_feat": P["cnn_feat"], "rgnn_unet": P["rgnn_unet"], "cnn_refine_l": P["cnn_refine_l"], "cnn_refine_xl": P["cnn_refine_xl"]}
PB = {"cnn_feat": P["cnn_feat"], "unet_attn": lambda c, l: G3.predict("unet_attn", ma, ha, cfg, c, l, cnn)}
dA = G.run_eval(cfg, sp["test"], PA, Path(OUT) / "cA.jsonl", n_draws=2, role="gnn3test", tx_fn=txf)
dB = G.run_eval(cfg, sp["test"], PB, Path(OUT) / "cB.jsonl", n_draws=2, role="gnn3test", tx_fn=txf)
dm = G3.merge_stages([dA, dB])
check("merge_stages pairs the stages", len(dm) == len(dA) + len(dB) - len(dB[dB.arm == "cnn_feat"]))
C3 = R.run_families(dm, cfg["alphas"], "rmse", G3.CONFIRM3_FAMILIES, dict(R.STAT, n_perm=2000, n_boot=1000), "rel", "confirmatory")
D3 = G3.decide_confirm3(C3)
print(json.dumps(D3))
check("decide_confirm3", set(D3) == {"primary", "ablation"} and set(D3["primary"]["per"]) == {"cnn_refine_l", "cnn_refine_xl"})
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)

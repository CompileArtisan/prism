"""CPU smoke test of rmbench_gnn4d.py on synthetic maps. Usage: python smoke_gnn4d.py"""
import sys, json, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3, rmbench_gnn4 as G4, rmbench_gnn4d as G4D
R.torch.set_num_threads(4)
OUT = "results_gnn4d_smoke"; shutil.rmtree(OUT, ignore_errors=True)
cfg = R.smoke_cfg(out_dir=OUT, n_synth_maps=30, split_counts=[14, 8, 8], n_tx_total=12)
cfg["classical_hp"] = json.load(open(Path(__file__).resolve().parent / "results_rms" / "classical_hp.json"))
R.init(cfg); sp = R.get_split(cfg); pool = R.make_pool(cfg, sp["train"]); ckpt = R.make_val_ctxs(cfg, sp["val"], 2, "ckpt")
ok = True
def check(n, c, x=""):
    global ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + n, x, flush=True)
check("xlong steps = 3.25 x long", G4D.XLONG_STEPS == round(3.25 * G4.LONG_STEPS))
check("xlong recipe = cnn_refine_xl", G4D.HP4D["cnn_refine_xl_xlong"] == G3.HP3["cnn_refine_xl"])
hp_c = dict(lr=1e-3, wd=0.0, base=8, depth=3)
cnn = R.train_model("cnn_feat", hp_c, 0, 30, cfg, pool, ckpt, verbose=False)[0]
HP = {"rgnn_unet_long": dict(G3.HP3["rgnn_unet"], width=16, n_coarse=2, ubase=8, depth=3),
      "cnn_refine_xl_long": dict(G3.HP3["cnn_refine_xl"], base=16, depth=3),
      "cnn_refine_xl_xlong": dict(G4D.HP4D["cnn_refine_xl_xlong"], base=16, depth=3)}
M = {}
ctx = R.get_ctx(*pool[0])
for a in HP:
    M[a] = G3.train(G4D.BASE[a], HP[a], cfg, pool, ckpt, steps=20, cnn=cnn, ckpt_every=10, log_every=10**9, n_threads=1)[0]
    G3.save(Path(OUT) / f"{a}.pt", M[a], HP[a], {}); m2, _, _ = G4D.load(Path(OUT) / f"{a}.pt", a)
    lab = G4.make_lab_layout(ctx, 0.05, np.random.default_rng(3), "route", cfg["min_labels"])
    check(f"train/save/load {a}", np.allclose(G4D.predict(a, m2, HP[a], cfg, ctx, lab, cnn), G4D.predict(a, M[a], HP[a], cfg, ctx, lab, cnn), atol=1e-5))
    g = G4D.leak_gate(a, M[a], HP[a], cfg, ckpt, cnn); check(f"leak gate {a}", g["passed"], f"{g['c500']:.2e}")
    s = G3.shuffled_label_check3(G4D.BASE[a], M[a], HP[a], cfg, ckpt, cnn); print("  shuffled", a, round(s["rmse_real"], 3), round(s["rmse_shuffled"], 3))
P = {a: (lambda a: lambda c, l: G4D.predict(a, M[a], HP[a], cfg, c, l, cnn))(a) for a in HP}
df = G4.run_eval4(cfg, sp["val"], P, Path(OUT) / "e.jsonl", G4.LAYOUTS, 2, "gnn4eval", lambda m: R.pick_tx(cfg, m, 1, "gnn4eval"))
check("eval rows", len(df) == len(P) * len(sp["val"]) * 4 * 3 * 2)
C = G4.run_families4(df, cfg["alphas"], G4D.DEV4D_FAMILIES, dict(R.STAT, n_perm=2000, n_boot=500), "exploratory")
D = G4D.decide(C, dict(R.STAT)); print(json.dumps(D))
check("families + decide", set(D["per_layout"]) == set(G4.LAYOUTS) and D["overall"] in ("EQUAL_COMPUTE_LEAD", "EQUAL_STEPS_ONLY")
      and set(C.family) == {"primary", "context"} and len(C) == 4 * 3 * 3)
# rule on hand-made contrasts
import pandas as pd
def fake(gains, lo, hi, p):
    return pd.DataFrame([dict(layout=L, family="primary", alpha=a, gain_pct=g, ci_lo=l, ci_hi=h, p_holm=q)
                         for L in ("cluster", "route") for a, g, l, h, q in zip((.005, .02, .05), gains, lo, hi, p)])
st = dict(R.STAT)
check("rule: graph wins", G4D.decide(fake([3, 3, 1], [1, 1, -1], [5, 5, 3], [.01, .01, .3]), st)["overall"] == "EQUAL_COMPUTE_LEAD")
check("rule: cnn wins", G4D.decide(fake([-3, -3, 0], [-5, -5, -1], [-1, -1, 1], [.01, .01, .9]), st)["per_layout"]["cluster"]["verdict"] == "CNN_WINS")
check("rule: neither", G4D.decide(fake([1.5, 1.5, 3], [.5, .5, 1], [3, 3, 5], [.01, .01, .01]), st)["per_layout"]["route"]["verdict"] == "NEITHER")
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)

"""CPU smoke test of rmbench_gnn4b.py on synthetic maps. Usage: python smoke_gnn4b.py"""
import sys, json, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3, rmbench_gnn4 as G4, rmbench_gnn4b as G4B
R.torch.set_num_threads(4)
OUT = "results_gnn4b_smoke"; shutil.rmtree(OUT, ignore_errors=True)
cfg = R.smoke_cfg(out_dir=OUT, n_synth_maps=30, split_counts=[14, 8, 8], n_tx_total=12)
cfg["classical_hp"] = json.load(open(Path(__file__).resolve().parent / "results_rms" / "classical_hp.json"))
R.init(cfg); sp = R.get_split(cfg); pool = R.make_pool(cfg, sp["train"]); ckpt = R.make_val_ctxs(cfg, sp["val"], 2, "ckpt")
ok = True
def check(n, c, x=""):
    global ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + n, x, flush=True)
hp_c = dict(lr=1e-3, wd=0.0, base=8, depth=3)
cnn = R.train_model("cnn_feat", hp_c, 0, 30, cfg, pool, ckpt, verbose=False)[0]
HP = {"rgnn_unet_long": dict(G4B.HP4B["rgnn_unet_long"], width=16, n_coarse=2, ubase=8, depth=3),
      "rgnn_unet": dict(G3.HP3["rgnn_unet"], width=16, n_coarse=2, ubase=8, depth=3),
      "cnn_refine_xl_long": dict(G4B.HP4B["cnn_refine_xl_long"], base=16, depth=3),
      "cnn_refine_xl": dict(G3.HP3["cnn_refine_xl"], base=16, depth=3)}
M = {}
ctx = R.get_ctx(*pool[0])
for a in HP:
    M[a] = G3.train(G4B.BASE[a], HP[a], cfg, pool, ckpt, steps=20, cnn=cnn, ckpt_every=10, log_every=10**9, n_threads=1)[0]
    G3.save(Path(OUT) / f"{a}.pt", M[a], HP[a], {}); m2, _, _ = G4B.load(Path(OUT) / f"{a}.pt", a)
    lab = G4.make_lab_layout(ctx, 0.05, np.random.default_rng(3), "route", cfg["min_labels"])
    check(f"train/save/load {a}", np.allclose(G4B.predict(a, m2, HP[a], cfg, ctx, lab, cnn), G4B.predict(a, M[a], HP[a], cfg, ctx, lab, cnn), atol=1e-5))
r = G4.hidden_pixel_check4("rgnn_unet", M["rgnn_unet_long"], HP["rgnn_unet_long"], cfg, ckpt, cnn)
check("hidden-pixel rgnn_unet_long", r["passed"], f"{r['max_abs_change_db']:.2e}")
P = {a: (lambda a: lambda c, l: G4B.predict(a, M[a], HP[a], cfg, c, l, cnn))(a) for a in HP}
df = G4.run_eval4(cfg, sp["val"], P, Path(OUT) / "e.jsonl", G4.LAYOUTS, 2, "gnn4eval", lambda m: R.pick_tx(cfg, m, 1, "gnn4eval"))
check("eval rows", len(df) == len(P) * len(sp["val"]) * 4 * 3 * 2)
C = G4.run_families4(df, cfg["alphas"], G4B.DEV4B_FAMILIES, dict(R.STAT, n_perm=2000, n_boot=500), "exploratory")
D = G4B.decide(C, dict(R.STAT)); print(json.dumps(D))
check("families + decide", set(D) == set(G4.LAYOUTS) and set(C.family) == {"primary", "context"} and len(C) == 4 * 3 * 5)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)

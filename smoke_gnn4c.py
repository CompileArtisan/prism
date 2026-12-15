"""CPU smoke test of rmbench_gnn4c.py: test transmitters, gates, seeded evaluation, families, decision. Usage: python smoke_gnn4c.py"""
import sys, json, shutil
from pathlib import Path
REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import numpy as np
import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3, rmbench_gnn4 as G4, rmbench_gnn4b as G4B, rmbench_gnn4c as G4C
R.torch.set_num_threads(4)
ok = True
def check(n, c, x=""):
    global ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + n, x, flush=True)

# test transmitters on the real split (no data needed): 2 per map, distinct, never used by study / GNN v2 / GNN v3
rms = json.loads((REPO / "results_rms" / "prereg_rms.json").read_text())
cfg0 = json.loads(json.dumps(rms["cfg"])); R._STATE["cfg"], R._STATE["data"] = cfg0, None
sp0 = R.loader_split()
bad = 0
for m in sp0["test"]:
    t = G4C.test_txs4(cfg0, m, 2)
    used = set(R.pick_tx(cfg0, m, cfg0["n_tx_test"], "test")) | set(G.test_txs(cfg0, m, 2)) | set(G3.test_txs3(cfg0, m, 2))
    bad += len(t) != 2 or len(set(t)) != 2 or bool(set(t) & used) or t != G4C.test_txs4(cfg0, m, 2)
check("test_txs4 on 99 test maps", bad == 0 and len(sp0["test"]) == 99)

OUT = "results_gnn4c_smoke"; shutil.rmtree(OUT, ignore_errors=True)
cfg = R.smoke_cfg(out_dir=OUT, n_synth_maps=30, split_counts=[14, 8, 8], n_tx_total=12)
cfg["classical_hp"] = json.load(open(REPO / "results_rms" / "classical_hp.json"))
R.init(cfg); sp = R.get_split(cfg); pool = R.make_pool(cfg, sp["train"]); ckpt = R.make_val_ctxs(cfg, sp["val"], 2, "ckpt")
hp_c = dict(lr=1e-3, wd=0.0, base=8, depth=3)
CNN = {s: R.train_model("cnn_feat", hp_c, s, 30, cfg, pool, ckpt, verbose=False)[0] for s in (0, 1)}
HP = {"rgnn_unet_long": dict(G4B.HP4B["rgnn_unet_long"], width=16, n_coarse=2, ubase=8, depth=3),
      "cnn_refine_xl_long": dict(G4B.HP4B["cnn_refine_xl_long"], base=16, depth=3)}
M = {}
for a in G4C.ARMS:
    for s in (0, 1):
        m, info = G3.train(G4B.BASE[a], HP[a], cfg, pool, ckpt, steps=20, seed=s, cnn=CNN[s], ckpt_every=10, log_every=10**9, n_threads=1)
        info["arm"] = a; p = Path(OUT) / f"{a}_s{s}.pt"; G3.save(p, m, HP[a], info)
        M[(a, s)], hp2, info2 = G4B.load(p, a)
        check(f"save/load {a} s{s}", {k: hp2[k] for k in HP[a]} == HP[a] and info2.get("steps_done") == 20)
for (a, s), m in M.items():
    g = G4C.leak_gate(a, m, HP[a], cfg, ckpt, CNN[s]); sh = G4C.shuffled_gate(a, m, HP[a], cfg, ckpt, CNN[s])
    check(f"gates {a} s{s}", g["passed"] and "rmse_shuffled" in sh, f"{g} | shuffled {sh['rmse_shuffled']:.2f} vs {sh['rmse_real']:.2f}")
P = {f"{a}@{s}": (lambda a, s: lambda c, l: G4B.predict(a, M[(a, s)], HP[a], cfg, c, l, CNN[s]))(a, s) for a, s in M}
df = G4.run_eval4(cfg, sp["val"], P, Path(OUT) / "e.jsonl", G4.LAYOUTS, 2, "gnn4ctest", lambda m: R.pick_tx(cfg, m, 2, "gnn4ctest"))
check("seeded eval rows", len(df) == len(P) * len(sp["val"]) * 2 * 4 * 3 * 2 and set(df.seed) == {0, 1})
C = G4C.run_confirm_families(df, cfg["alphas"], dict(R.STAT, n_perm=2000, n_boot=500))
D = G4C.decide(C, R.STAT); print(json.dumps(D)[:300])
check("families + decide", len(C) == 12 and set(C.family) == {"primary", "secondary"} and set(D["per_layout"]) == set(G4.LAYOUTS)
      and (C[C.family == "primary"].n_maps == len(sp["val"])).all())
shutil.rmtree(OUT, ignore_errors=True)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)

"""Generate rmbench_gnn4d_dev.ipynb (GNN v4d dev: rgnn_unet_long vs a CNN refiner trained for the same time) and its Kaggle push folder.
    python make_gnn4d_dev.py     -> rmbench_gnn4d_dev.ipynb, kaggle_push/rmbench-gnn4d-dev/
Reuses the bootstrap, config and geometry cells of make_gnn4_dev.py (text-substituted). Account: KAGGLE_USER (default compileartisan);
weights from <user>/prism-gnn4-weights (cnn_feat_s0, GNN v3 weights, cnn_refine_xl_long_s0 from GNN v4, rgnn_unet_long_s0 from GNN v4b).
Plan: PLAN_gnn4d_DEV.md (its sha256 is embedded and checked in the notebook)."""
import hashlib, json, os
from pathlib import Path
import nbformat as nbf

REPO = Path(__file__).resolve().parent
USER = os.environ.get("KAGGLE_USER", "compileartisan")
ns = {"__file__": str(REPO / "make_gnn4_dev.py")}
exec((REPO / "make_gnn4_dev.py").read_text().split("nb = nbf.v4.new_notebook()")[0], ns)
sha = lambda b: hashlib.sha256(b).hexdigest()
MOD4, MOD4B, MOD4D = ns["MOD4"], (REPO / "rmbench_gnn4b.py").read_text(), (REPO / "rmbench_gnn4d.py").read_text()
SHA_G4, SHA_G4B, SHA_G4D = ns["SHA_G4"], sha(MOD4B.encode()), sha(MOD4D.encode())
SHA_PLAN = sha((REPO / "PLAN_gnn4d_DEV.md").read_bytes())


def sub(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


BOOT = sub(ns["BOOT"], 'MAN = json.load(',
           'for _f in ("results_gnn4/cnn_refine_xl_long_s0.sha256", "results_gnn4b/rgnn_unet_long_s0.sha256"):\n'
           '    WSHA.update(dict(l.split()[::-1] for l in open(f"{PRISM}/{_f}").read().splitlines() if l.strip()))\n'
           f'assert h(Path(PRISM, "PLAN_gnn4d_DEV.md").read_bytes()) == "{SHA_PLAN}", "PLAN_gnn4d_DEV.md changed after this notebook was generated"\n'
           'MAN = json.load(')
CONFIG = sub(ns["CONFIG"], 'import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3, rmbench_gnn4 as G4\nfor mod in (R, G, G3, G4)',
             f'assert h(Path("rmbench_gnn4b.py").read_bytes()) == "{SHA_G4B}", "rmbench_gnn4b.py differs from the committed version"\n'
             f'assert h(Path("rmbench_gnn4d.py").read_bytes()) == "{SHA_G4D}", "rmbench_gnn4d.py differs from the committed version"\n'
             'import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3, rmbench_gnn4 as G4, rmbench_gnn4b as G4B, rmbench_gnn4d as G4D\n'
             'for mod in (R, G, G3, G4, G4B, G4D)')
CONFIG = sub(CONFIG, 'out_dir="results_gnn4"', 'out_dir="results_gnn4d"')
CONFIG = sub(CONFIG, f'"module_sha256": "{SHA_G4}"}}',
             f'"module_sha256": "{SHA_G4}", "module4b_sha256": "{SHA_G4B}", "module4d_sha256": "{SHA_G4D}", "plan_sha256": "{SHA_PLAN}"}}')
GEOM = ns["GEOM"]

MODELS = '''# 4. cnn_feat seed 0, rgnn_unet_long (GNN v4b) and cnn_refine_xl_long (GNN v4), seed 0; ckpt-map RMSE as a load check
cnn, hp_c, _ = R.load_model(Path(WDIR) / "cnn_feat_s0.pt", "cnn_feat", cfg)
for q in cnn.parameters(): q.requires_grad_(False)
MODELS, HP = {}, {}
for arm in ["rgnn_unet_long", "cnn_refine_xl_long"]:
    MODELS[arm], HP[arm], _ = G4D.load(Path(WDIR) / f"{arm}_s0.pt", arm)
    sc = G3.ckpt_score(G4D.BASE[arm], MODELS[arm], HP[arm], cfg, ckpt_ctxs, cnn)
    print(f"{arm}: ckpt-map RMSE {sc:.4f} dB")'''

TRAIN = '''# 5. Train cnn_refine_xl_xlong (seed 0, 85 800 steps, the same recipe; time limit 420 min)
arm = "cnn_refine_xl_xlong"; HP[arm] = dict(G4D.HP4D[arm])
p = OUT / "models" / f"{arm}_s0.pt"
MODELS[arm], info = G3.train("cnn_refine_xl", HP[arm], cfg, pool, ckpt_ctxs, G4D.XLONG_STEPS, seed=0, cnn=cnn,
                             ckpt_every=cfg["ckpt_every"], log_every=5000, max_minutes=G4D.TIME_LIMIT_MIN)
info["arm"] = arm
G3.save(p, MODELS[arm], HP[arm], info)
RUN_LOG["weights_sha256"] = {p.name: h(p.read_bytes())}
if info["steps_done"] < G4D.XLONG_STEPS:
    RUN_LOG["notes"].append(f"{arm}: stopped at {info['steps_done']} steps (time limit)")
pd.DataFrame([{k: v for k, v in info.items() if k != "hist"}]).to_csv(OUT / "models_info.csv", index=False)
json.dump({arm: info["hist"]}, open(OUT / "train_hist.json", "w"))
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log.json", "w"), indent=1)
print({k: v for k, v in info.items() if k not in ("hist", "hp")})'''

CHECKS = '''# 6. Gates (PLAN_gnn4d_DEV.md section 4): leak gate (0 / 50 / 500 dB) and shuffled labels, every arm
chk = []
for arm in MODELS:
    c = G4D.leak_gate(arm, MODELS[arm], HP[arm], cfg, ckpt_ctxs, cnn); c["gate"] = "hidden_pixel"; chk.append(c)
    s = G3.shuffled_label_check3(G4D.BASE[arm], MODELS[arm], HP[arm], cfg, ckpt_ctxs, cnn); s.update(arm=arm, gate="shuffled_labels"); chk.append(s)
for c in chk: print(c)
RUN_LOG["checks"] = chk
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log.json", "w"), indent=1)
assert all(c["passed"] for c in chk), "a gate failed"
print("ALL GATES PASSED")'''

EVAL = '''# 7. Evaluate: 88 eval maps x 4 layouts x 3 densities x 2 draws (the GNN v4 / v4b draws: role gnn4eval)
PRED = {arm: (lambda a: lambda c, l: G4D.predict(a, MODELS[a], HP[a], cfg, c, l, cnn))(arm) for arm in MODELS}
t0 = time.time()
df = G4.run_eval4(cfg, EVAL_MAPS, PRED, OUT / "dev4d_eval.jsonl", G4.LAYOUTS, 2, "gnn4eval", lambda m: [EVAL_TX[m]])
assert len(df) == len(PRED) * 88 * len(G4.LAYOUTS) * 3 * 2, len(df)
print(f"eval done in {(time.time() - t0) / 60:.1f} min: {len(df)} rows")
tab = df.groupby(["layout", "arm", "alpha"]).rmse.mean().unstack()
print("\\nmean RMSE (dB), 88 eval maps:"); print(tab.round(3).to_string()); tab.to_csv(OUT / "dev4d_rmse_table.csv")
df.groupby(["layout", "arm", "alpha"])[["mae", "rmse_los", "rmse_nlos", "rmse_edge10", "bacc_q25", "n_test"]].mean().to_csv(OUT / "dev4d_secondary.csv")
print("inference s per call:", df.groupby("arm").t_sec.mean().round(3).to_dict())'''

DECIDE = '''# 8. Contrasts per layout and the pre-written rule (PLAN_gnn4d_DEV.md section 3)
C = G4.run_families4(df, cfg["alphas"], G4D.DEV4D_FAMILIES, G.STAT2, "exploratory")
C.to_csv(OUT / "dev4d_contrasts.csv", index=False)
print(C[["layout", "family", "A", "B", "alpha", "mean_A", "mean_B", "gain_pct", "ci_lo", "ci_hi", "p_holm", "verdict", "frac_maps_A_better"]].round(3).to_string(index=False))
DEC = G4D.decide(C, G.STAT2)
print("\\nDECISION:", json.dumps(DEC, indent=1))
RUN_LOG.update(decision=DEC, finished_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log.json", "w"), indent=1)
if os.path.islink(OUT / "cache_real"): os.unlink(OUT / "cache_real")
print("outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))'''

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell("# GNN v4d dev: rgnn_unet_long vs a CNN refiner trained for the same time (val maps)\n\nPlan and decision rule: `PLAN_gnn4d_DEV.md` (written and pushed before this run). Generated by `make_gnn4d_dev.py`."),
            nbf.v4.new_code_cell(BOOT), nbf.v4.new_code_cell("%%writefile rmbench_gnn4.py\n" + MOD4),
            nbf.v4.new_code_cell("%%writefile rmbench_gnn4b.py\n" + MOD4B), nbf.v4.new_code_cell("%%writefile rmbench_gnn4d.py\n" + MOD4D)] + \
           [nbf.v4.new_code_cell(c) for c in (CONFIG, GEOM, MODELS, TRAIN, CHECKS, EVAL, DECIDE)]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, REPO / "rmbench_gnn4d_dev.ipynb")
push = REPO / "kaggle_push" / "rmbench-gnn4d-dev"; push.mkdir(parents=True, exist_ok=True)
nbf.write(nb, push / "rmbench_gnn4d_dev.ipynb")
(push / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"{USER}/rmbench-gnn4d-dev", title="rmbench_gnn4d_dev", code_file="rmbench_gnn4d_dev.ipynb", language="python",
    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, keywords=[],
    dataset_sources=["compileartisan/radiomapseer", f"{USER}/prism-gnn4-weights"], kernel_sources=[], competition_sources=[],
    model_sources=[], machine_shape="NvidiaTeslaT4"), indent=1))
print("written rmbench_gnn4d_dev.ipynb | gnn4d sha", SHA_G4D[:16], "| plan sha", SHA_PLAN[:16], "| account", USER)

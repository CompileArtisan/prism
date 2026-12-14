"""Generate rmbench_gnn4b_dev.ipynb (GNN v4b dev: rgnn_unet vs the CNN refiner at equal training steps) and its Kaggle push folder.
    python make_gnn4b_dev.py     -> rmbench_gnn4b_dev.ipynb, kaggle_push/rmbench-gnn4b-dev/
Reuses the bootstrap, config and geometry cells of make_gnn4_dev.py (text-substituted). Account: KAGGLE_USER (default compileartisan);
weights from <user>/prism-gnn4-weights (GNN v3 weights + cnn_refine_xl_long_s0.pt from the GNN v4 run)."""
import hashlib, json, os
from pathlib import Path
import nbformat as nbf

REPO = Path(__file__).resolve().parent
USER = os.environ.get("KAGGLE_USER", "compileartisan")
STAGE = os.environ.get("GNN4B_STAGE", "train")   # "train" = version 1; "eval" = version 2 (PLAN_gnn4b_DEV.md section 5)
ns = {"__file__": str(REPO / "make_gnn4_dev.py")}
exec((REPO / "make_gnn4_dev.py").read_text().split("nb = nbf.v4.new_notebook()")[0], ns)
sha = lambda b: hashlib.sha256(b).hexdigest()
MOD4, MOD4B = ns["MOD4"], (REPO / "rmbench_gnn4b.py").read_text()
SHA_G4, SHA_G4B = ns["SHA_G4"], sha(MOD4B.encode())


def sub(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


BOOT = sub(ns["BOOT"], 'MAN = json.load(', 'WSHA.update(dict(l.split()[::-1] for l in open(f"{PRISM}/results_gnn4/cnn_refine_xl_long_s0.sha256").read().splitlines() if l.strip()))\nMAN = json.load(')
CONFIG = sub(ns["CONFIG"], 'import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3, rmbench_gnn4 as G4\nfor mod in (R, G, G3, G4)',
             f'assert h(Path("rmbench_gnn4b.py").read_bytes()) == "{SHA_G4B}", "rmbench_gnn4b.py differs from the committed version"\n'
             'import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3, rmbench_gnn4 as G4, rmbench_gnn4b as G4B\nfor mod in (R, G, G3, G4, G4B)')
CONFIG = sub(CONFIG, 'out_dir="results_gnn4"', 'out_dir="results_gnn4b"')
CONFIG = sub(CONFIG, f'"module_sha256": "{SHA_G4}"}}', f'"module_sha256": "{SHA_G4}", "module4b_sha256": "{SHA_G4B}"}}')
GEOM = ns["GEOM"]

MODELS = '''# 4. cnn_feat seed 0, GNN v3 weights (seed 0) and cnn_refine_xl_long (GNN v4); ckpt-map RMSE as a load check
cnn, hp_c, _ = R.load_model(Path(WDIR) / "cnn_feat_s0.pt", "cnn_feat", cfg)
for q in cnn.parameters(): q.requires_grad_(False)
MODELS, HP = {}, {}
for arm in ["cnn_refine_xl", "rgnn_unet", "cnn_refine_xl_long"]:
    MODELS[arm], HP[arm], _ = G4B.load(Path(WDIR) / f"{arm}_s0.pt", arm)
    sc = G3.ckpt_score(G4B.BASE[arm], MODELS[arm], HP[arm], cfg, ckpt_ctxs, cnn)
    print(f"{arm}: ckpt-map RMSE {sc:.4f} dB")'''

TRAIN = '''# 5. Train rgnn_unet_long (seed 0, 26 400 steps, as cnn_refine_xl_long; time limit 480 min)
arm = "rgnn_unet_long"; HP[arm] = dict(G4B.HP4B[arm])
p = OUT / "models" / f"{arm}_s0.pt"
if p.exists():
    MODELS[arm], _, info = G4B.load(p, arm)
else:
    MODELS[arm], info = G3.train("rgnn_unet", HP[arm], cfg, pool, ckpt_ctxs, G4B.LONG_STEPS, seed=0, cnn=cnn,
                                 ckpt_every=cfg["ckpt_every"], log_every=2000, max_minutes=480)
    info["arm"] = arm
    G3.save(p, MODELS[arm], HP[arm], info)
    if info["steps_done"] < G4B.LONG_STEPS:
        RUN_LOG["notes"].append(f"{arm}: stopped at {info['steps_done']} steps (time limit)")
    pd.DataFrame([{k: v for k, v in info.items() if k != "hist"}]).to_csv(OUT / "models_info.csv", index=False)
    json.dump({arm: info["hist"]}, open(OUT / "train_hist.json", "w"))
print({k: v for k, v in info.items() if k not in ("hist", "hp")})'''

CHECKS = '''# 6. Hidden-pixel check under every layout (gate); rgnn_unet_long has the rgnn_unet architecture
chk = [G4.hidden_pixel_check4("rgnn_unet", MODELS["rgnn_unet_long"], HP["rgnn_unet_long"], cfg, ckpt_ctxs, cnn)]
chk[0]["arm"] = "rgnn_unet_long"
for c in chk: print(c)
RUN_LOG["checks"] = chk
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log.json", "w"), indent=1)
assert all(c["passed"] for c in chk), "a check failed"
print("ALL CHECKS PASSED")'''

EVAL = '''# 7. Evaluate: 88 eval maps x 4 layouts x 3 densities x 2 draws (the same draws as GNN v4: role gnn4eval)
PRED = {arm: (lambda a: lambda c, l: G4B.predict(a, MODELS[a], HP[a], cfg, c, l, cnn))(arm) for arm in MODELS}
t0 = time.time()
df = G4.run_eval4(cfg, EVAL_MAPS, PRED, OUT / "dev4b_eval.jsonl", G4.LAYOUTS, 2, "gnn4eval", lambda m: [EVAL_TX[m]])
assert len(df) == len(PRED) * 88 * len(G4.LAYOUTS) * 3 * 2, len(df)
print(f"eval done in {(time.time() - t0) / 60:.1f} min: {len(df)} rows")
tab = df.groupby(["layout", "arm", "alpha"]).rmse.mean().unstack()
print("\\nmean RMSE (dB), 88 eval maps:"); print(tab.round(3).to_string()); tab.to_csv(OUT / "dev4b_rmse_table.csv")
df.groupby(["layout", "arm", "alpha"])[["mae", "rmse_los", "rmse_nlos", "rmse_edge10", "bacc_q25", "n_test"]].mean().to_csv(OUT / "dev4b_secondary.csv")
print("inference s per call:", df.groupby("arm").t_sec.mean().round(3).to_dict())'''

DECIDE = '''# 8. Contrasts per layout and the pre-written rule (PLAN_gnn4b_DEV.md section 3)
C = G4.run_families4(df, cfg["alphas"], G4B.DEV4B_FAMILIES, G.STAT2, "exploratory")
C.to_csv(OUT / "dev4b_contrasts.csv", index=False)
print(C[["layout", "family", "A", "B", "alpha", "mean_A", "mean_B", "gain_pct", "ci_lo", "ci_hi", "p_holm", "verdict", "frac_maps_A_better"]].round(3).to_string(index=False))
DEC = G4B.decide(C, G.STAT2)
print("\\nDECISION (primary = random):", json.dumps(DEC, indent=1))
RUN_LOG.update(decision=DEC, finished_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log.json", "w"), indent=1)
if os.path.islink(OUT / "cache_real"): os.unlink(OUT / "cache_real")
print("outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))'''

if STAGE == "eval":
    BOOT = sub(BOOT, 'MAN = json.load(', 'WSHA.update(dict(l.split()[::-1] for l in open(f"{PRISM}/results_gnn4b/rgnn_unet_long_s0.sha256").read().splitlines() if l.strip()))\nMAN = json.load(')
    TRAIN = '''# 5. Load rgnn_unet_long trained by version 1 (hash-checked in cell 1); no retraining (PLAN_gnn4b_DEV.md section 5)
arm = "rgnn_unet_long"; HP[arm] = dict(G4B.HP4B[arm])
MODELS[arm], hp_saved, info = G4B.load(Path(WDIR) / f"{arm}_s0.pt", arm)
assert {k: hp_saved[k] for k in HP[arm]} == HP[arm], hp_saved
print(arm, "ckpt-map RMSE", round(G3.ckpt_score("rgnn_unet", MODELS[arm], HP[arm], cfg, ckpt_ctxs, cnn), 4), "dB")'''
    CHECKS = '''# 6. Hidden-pixel diagnostic (PLAN_gnn4b_DEV.md section 5): shifts 0, 50, 500 dB under all layouts
chk = {}
for sh in (0.0, 50.0, 500.0):
    chk[sh] = G4.hidden_pixel_check4("rgnn_unet", MODELS["rgnn_unet_long"], HP["rgnn_unet_long"], cfg, ckpt_ctxs, cnn, shift=sh)
    chk[sh]["arm"] = "rgnn_unet_long"; print(sh, chk[sh])
c50, c500 = chk[50.0]["max_abs_change_db"], chk[500.0]["max_abs_change_db"]
leak = (c500 > 1e-3) or (c500 > 4 * c50)
RUN_LOG["checks"] = [dict(v, shift=k) for k, v in chk.items()]
RUN_LOG["diagnostic"] = dict(c0=chk[0.0]["max_abs_change_db"], c50=c50, c500=c500, leak=bool(leak))
RUN_LOG["notes"].append("version 2: gate of version 1 failed as written (1.22e-4 > 1e-4 dB); diagnostic of PLAN section 5 applied")
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log.json", "w"), indent=1)
assert not leak, "diagnostic says leak"
print("DIAGNOSTIC: numerical noise, no leak")'''

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell("# GNN v4b dev: rgnn_unet vs the CNN refiner at equal training steps (val maps)\n\nPlan and decision rule: `PLAN_gnn4b_DEV.md` (written before this run). Generated by `make_gnn4b_dev.py`."),
            nbf.v4.new_code_cell(BOOT), nbf.v4.new_code_cell("%%writefile rmbench_gnn4.py\n" + MOD4),
            nbf.v4.new_code_cell("%%writefile rmbench_gnn4b.py\n" + MOD4B)] + \
           [nbf.v4.new_code_cell(c) for c in (CONFIG, GEOM, MODELS, TRAIN, CHECKS, EVAL, DECIDE)]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, REPO / "rmbench_gnn4b_dev.ipynb")
push = REPO / "kaggle_push" / "rmbench-gnn4b-dev"; push.mkdir(parents=True, exist_ok=True)
nbf.write(nb, push / "rmbench_gnn4b_dev.ipynb")
(push / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"{USER}/rmbench-gnn4b-dev", title="rmbench_gnn4b_dev", code_file="rmbench_gnn4b_dev.ipynb", language="python",
    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, keywords=[],
    dataset_sources=["compileartisan/radiomapseer", f"{USER}/prism-gnn4-weights"], kernel_sources=[], competition_sources=[],
    model_sources=[], machine_shape="NvidiaTeslaT4"), indent=1))
print("written rmbench_gnn4b_dev.ipynb | gnn4b sha", SHA_G4B[:16], "| account", USER)

"""Generate rmbench_gnn3_dev.ipynb (GNN v3 capacity round, dev) and its Kaggle push folder.
    python make_gnn3_notebook.py      -> rmbench_gnn3_dev.ipynb, kaggle_push/rmbench-gnn3-dev/"""
import hashlib, json
from pathlib import Path
import nbformat as nbf

REPO = Path(__file__).resolve().parent
sha = lambda b: hashlib.sha256(b).hexdigest()
MOD3 = (REPO / "rmbench_gnn3.py").read_text()
SHA_RMS = sha((REPO / "rmbench_rms.py").read_bytes())
SHA_G2 = sha((REPO / "rmbench_gnn2.py").read_bytes())
SHA_G3 = sha(MOD3.encode())

BOOT = f'''# 1. Bootstrap: frozen modules from GitHub (hash-checked), RadioUNet, dataset, CNN weights
import os, glob, shutil, subprocess, sys, json, time, hashlib, zipfile
from pathlib import Path
os.chdir("/kaggle/working")
SCRATCH = "/kaggle/temp" if (os.path.isdir("/kaggle/temp") and os.access("/kaggle/temp", os.W_OK)) else "/tmp"
PRISM = f"{{SCRATCH}}/prism"
if not os.path.exists(PRISM):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/CompileArtisan/prism.git", PRISM], check=True)
print("prism commit:", subprocess.run(["git", "-C", PRISM, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
h = lambda b: hashlib.sha256(b).hexdigest()
for f, want in [("rmbench_rms.py", "{SHA_RMS}"), ("rmbench_gnn2.py", "{SHA_G2}")]:
    shutil.copy(f"{{PRISM}}/{{f}}", f)
    assert h(Path(f).read_bytes()) == want, f"{{f}} differs from the expected (frozen) version"
RADIOUNET = f"{{SCRATCH}}/RadioUNet"
if not os.path.exists(RADIOUNET):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/RonLevie/RadioUNet.git", RADIOUNET], check=True)
cands = glob.glob("/kaggle/input/**/png/buildings_complete", recursive=True)
assert cands, "RadioMapSeer not found under /kaggle/input"
DATA_ROOT = os.path.dirname(os.path.dirname(cands[0]))
ZIPS = glob.glob("/kaggle/input/**/cnn_weights_backup.zip", recursive=True)
sys.path.insert(0, "/kaggle/working")
print("DATA_ROOT =", DATA_ROOT, "| cnn zip:", ZIPS, "| cpus:", os.cpu_count())'''

CONFIG = f'''# 2. Config (frozen study config, paths changed) and module check
import importlib
import numpy as np, pandas as pd
assert h(Path("rmbench_gnn3.py").read_bytes()) == "{SHA_G3}", "rmbench_gnn3.py differs from the committed version"
import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3
importlib.reload(R); importlib.reload(G); importlib.reload(G3)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
rms = json.load(open(f"{{PRISM}}/results_rms/prereg_rms.json"))
cfg = json.loads(json.dumps(rms["cfg"]))
cfg.update(data_root=DATA_ROOT, radiounet_repo=RADIOUNET, out_dir="results_gnn3", n_jobs=1, device="auto")
cfg["classical_hp"] = json.load(open(f"{{PRISM}}/results_rms/classical_hp.json"))
OUT = Path(cfg["out_dir"]); (OUT / "models").mkdir(parents=True, exist_ok=True)
os.makedirs(f"{{SCRATCH}}/cache_real", exist_ok=True)
if not os.path.lexists(OUT / "cache_real"):
    os.symlink(f"{{SCRATCH}}/cache_real", OUT / "cache_real")
R.init(cfg)
DEV = R._STATE["device"]
splits = R.loader_split()
CKPT_MAPS, EVAL_MAPS = splits["val"][:cfg["ckpt_val_maps"]], splits["val"][cfg["ckpt_val_maps"]:]
assert len(EVAL_MAPS) == 88 and not set(EVAL_MAPS) & (set(splits["test"]) | set(splits["train"]))
HP = {{a: dict(G3.HP3[a]) for a in G3.NEW3}}
HP["cnn_refine_l"] = dict(G.REFINE_L_HP)
print("device", DEV, R.torch.cuda.get_device_name(0) if R.torch.cuda.is_available() else "")
for a, hp in HP.items(): print(a, hp)
RUN_LOG = {{"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "notes": [], "module_sha256": "{SHA_G3}"}}'''

GEOM = '''# 3. Geometry cache (training pool, checkpoint maps, eval maps)
pool = R.make_pool(cfg, splits["train"])
EVAL_TX = {m: G.eval_tx(cfg, m) for m in EVAL_MAPS}
assert all(t is not None for t in EVAL_TX.values())
need = {m: R.pick_tx(cfg, m, cfg["n_tx_train"], "train") for m in splits["train"]}
for m in CKPT_MAPS: need[m] = R.pick_tx(cfg, m, 1, "ckpt")
for m in EVAL_MAPS: need[m] = [EVAL_TX[m]]
t0 = time.time()
G.precompute_parallel(cfg, list(need), lambda m: need[m], os.cpu_count() or 1)
ckpt_ctxs = R.make_val_ctxs(cfg, CKPT_MAPS, len(CKPT_MAPS), "ckpt")
print(f"geometry done in {(time.time() - t0) / 60:.1f} min")'''

BASES = '''# 4. cnn_feat seed 0 (zip, manifest check) and the GNN v2 dev rgnn_cnn weights (git)
man = json.load(open(f"{PRISM}/results_rms/models_manifest.json"))
p = OUT / "models" / "cnn_feat_s0.pt"
for z in ZIPS:
    with zipfile.ZipFile(z) as zf:
        if not p.exists() and p.name in zf.namelist():
            zf.extract(p.name, OUT / "models")
assert p.exists(), "cnn_feat_s0.pt not found in cnn_weights_backup.zip"
assert h(p.read_bytes()) == man["cnn_feat_s0.pt"]["sha256"]
cnn, hp_c, _ = R.load_model(p, "cnn_feat", cfg)
for q in cnn.parameters(): q.requires_grad_(False)
rgnn_cnn, hp_rc, _ = G.load(f"{PRISM}/results_gnn2/models/rgnn_cnn_s0.pt", "rgnn_cnn")
print("cnn_feat ckpt-map RMSE", round(R.val_score("cnn_feat", cnn, hp_c, cfg, ckpt_ctxs, "ckpt"), 3), "| rgnn_cnn dev ckpt", round(G.ckpt_score("rgnn_cnn", rgnn_cnn, hp_rc, cfg, ckpt_ctxs, cnn), 3))'''

QUICK = '''# 5. Quick GPU check (20 steps): memory and speed; out of memory at batch 2 -> batch 1 (technical fix, logged)
for arm in ["rgnn_cnn_l", "rgnn_unet", "cnn_refine_xl"]:
    try:
        R.torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        _, inf = G3.train(arm, HP[arm], cfg, pool, ckpt_ctxs[:2], steps=20, cnn=cnn, ckpt_every=10**9, log_every=10)
        print(f"{arm}: {inf['params']} params, {(time.time() - t0) / 20:.2f} s/step incl. 2 ckpt scorings, peak {R.torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    except R.torch.cuda.OutOfMemoryError:
        R.torch.cuda.empty_cache(); HP[arm]["batch"] = 1
        RUN_LOG["notes"].append(f"{arm}: out of memory at batch 2, using batch 1"); print(RUN_LOG["notes"][-1])'''

TRAIN = '''# 6. Train (seed 0, 8000 steps; resumable inside the session)
MAXMIN = {"cnn_refine_l": 40, "cnn_refine_xl": 60, "rgnn_unet": 150, "rgnn_cnn_l": 180}
MODELS, INFO = {}, {}
for arm in ["cnn_refine_l", "cnn_refine_xl", "rgnn_unet", "rgnn_cnn_l"]:
    p = OUT / "models" / f"{arm}_s0.pt"
    old = arm == "cnn_refine_l"
    if p.exists():
        MODELS[arm], _, INFO[arm] = (G.load(p, arm) if old else G3.load(p, arm)); print("loaded", p); continue
    R.log(f"training {arm} hp={HP[arm]}")
    fn = G.train if old else G3.train
    MODELS[arm], INFO[arm] = fn(arm, HP[arm], cfg, pool, ckpt_ctxs, cfg["final_steps"], seed=0, cnn=cnn, ckpt_every=cfg["ckpt_every"],
                                log_every=1000, max_minutes=MAXMIN[arm])
    G.save(p, MODELS[arm], HP[arm], INFO[arm])
    if INFO[arm]["steps_done"] < cfg["final_steps"]:
        RUN_LOG["notes"].append(f"{arm}: stopped at {INFO[arm]['steps_done']} steps (time limit)")
info_df = pd.DataFrame([{k: v for k, v in i.items() if k != "hist"} for i in INFO.values()])
info_df.to_csv(OUT / "models_info.csv", index=False)
json.dump({a: i["hist"] for a, i in INFO.items()}, open(OUT / "train_hist.json", "w"))
print(info_df[["arm", "params", "steps_done", "train_sec", "base_ckpt_val_rmse", "best_ckpt_val_rmse"]].to_string(index=False))'''

EVAL = '''# 7. Evaluate on the 88 eval maps (GNN v2 dev transmitters, 2 new label draws)
PRED = {
    "cnn_feat": lambda c, l: R.predict_learned("cnn_feat", cnn, hp_c, c, l, cfg),
    "cnn_idw": lambda c, l: G.predict("cnn_idw", None, G.REFINE_HP, cfg, c, l, cnn),
    "rgnn_cnn": lambda c, l: G.predict("rgnn_cnn", rgnn_cnn, hp_rc, cfg, c, l, cnn),
    "cnn_refine_l": lambda c, l: G.predict("cnn_refine_l", MODELS["cnn_refine_l"], HP["cnn_refine_l"], cfg, c, l, cnn),
}
for arm in G3.NEW3:
    PRED[arm] = (lambda a: lambda c, l: G3.predict(a, MODELS[a], HP[a], cfg, c, l, cnn))(arm)
t0 = time.time()
df = G.run_eval(cfg, EVAL_MAPS, PRED, OUT / "dev3_eval.jsonl", n_draws=2, role="gnn3eval", tx_fn=lambda m: [EVAL_TX[m]])
print(f"eval done in {(time.time() - t0) / 60:.1f} min: {len(df)} rows")
order = ["cnn_feat", "cnn_idw", "rgnn_cnn", "rgnn_cnn_l", "cnn_refine_l", "rgnn_unet", "cnn_refine_xl"]
tab = df.groupby(["arm", "alpha"]).rmse.mean().unstack().loc[order]
print("\\nmean RMSE (dB), 88 eval maps:"); print(tab.round(3).to_string()); tab.to_csv(OUT / "dev3_rmse_table.csv")
df.groupby(["arm", "alpha"])[["mae", "rmse_los", "rmse_nlos", "rmse_edge10", "bacc_q25"]].mean().to_csv(OUT / "dev3_secondary.csv")
print("inference s per call:", df.groupby("arm").t_sec.mean().round(3).to_dict())'''

DECIDE = '''# 8. Contrasts and the pre-written decision rule (PLAN_gnn3_DEV.md section 4)
C = R.run_families(df, cfg["alphas"], "rmse", G3.DEV3_FAMILIES, G.STAT2, "rel", "exploratory")
C.to_csv(OUT / "dev3_contrasts.csv", index=False)
print(C[["family", "A", "B", "alpha", "mean_A", "mean_B", "gain_pct", "ci_lo", "ci_hi", "p_holm", "verdict", "frac_maps_A_better"]].round(3).to_string(index=False))
DEC = G3.decide_dev(C)
print("\\nDECISION:", json.dumps(DEC, indent=1))
RUN_LOG.update(decision=DEC, finished_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log.json", "w"), indent=1)
if os.path.islink(OUT / "cache_real"): os.unlink(OUT / "cache_real")
(OUT / "models" / "cnn_feat_s0.pt").unlink()
print("outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))'''

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell("# GNN v3 capacity round (dev, val maps)\n\nPlan and decision rule: `PLAN_gnn3_DEV.md` (written before this run). Generated by `make_gnn3_notebook.py`."),
            nbf.v4.new_code_cell(BOOT), nbf.v4.new_code_cell("%%writefile rmbench_gnn3.py\n" + MOD3)] + \
           [nbf.v4.new_code_cell(c) for c in (CONFIG, GEOM, BASES, QUICK, TRAIN, EVAL, DECIDE)]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, REPO / "rmbench_gnn3_dev.ipynb")
push = REPO / "kaggle_push" / "rmbench-gnn3-dev"; push.mkdir(parents=True, exist_ok=True)
nbf.write(nb, push / "rmbench_gnn3_dev.ipynb")
(push / "kernel-metadata.json").write_text(json.dumps(dict(
    id="compileartisan/rmbench-gnn3-dev", title="rmbench_gnn3_dev", code_file="rmbench_gnn3_dev.ipynb", language="python",
    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, keywords=[],
    dataset_sources=["compileartisan/radiomapseer"], kernel_sources=["compileartisan/rmbench-rms"], competition_sources=[],
    model_sources=[], machine_shape="NvidiaTeslaT4"), indent=1))
print("written rmbench_gnn3_dev.ipynb | gnn3 sha", SHA_G3[:16], "| gnn2 sha", SHA_G2[:16])

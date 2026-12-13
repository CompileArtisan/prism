"""Generate rmbench_gnn4_dev.ipynb (GNN v4 dev: label layouts + compute-matched control) and its Kaggle push folder.
    python make_gnn4_dev.py      -> rmbench_gnn4_dev.ipynb, kaggle_push/rmbench-gnn4-dev/
Runs on the Kaggle account in KAGGLE_USER (default sanjushreerajan); weights come from the private dataset <user>/prism-gnn4-weights."""
import hashlib, json, os
from pathlib import Path
import nbformat as nbf

REPO = Path(__file__).resolve().parent
USER = os.environ.get("KAGGLE_USER", "sanjushreerajan")
sha = lambda b: hashlib.sha256(b).hexdigest()
MOD4 = (REPO / "rmbench_gnn4.py").read_text()
SHA = {f: sha((REPO / f).read_bytes()) for f in ("rmbench_rms.py", "rmbench_gnn2.py", "rmbench_gnn3.py")}
SHA_G4 = sha(MOD4.encode())

BOOT = f'''# 1. Bootstrap: frozen modules from GitHub (hash-checked), RadioUNet, dataset, weights
import os, glob, shutil, subprocess, sys, json, time, hashlib
from pathlib import Path
os.chdir("/kaggle/working")
SCRATCH = "/kaggle/temp" if (os.path.isdir("/kaggle/temp") and os.access("/kaggle/temp", os.W_OK)) else "/tmp"
PRISM = f"{{SCRATCH}}/prism"
if not os.path.exists(PRISM):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/CompileArtisan/prism.git", PRISM], check=True)
print("prism commit:", subprocess.run(["git", "-C", PRISM, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
h = lambda b: hashlib.sha256(b).hexdigest()
for f, want in {json.dumps(SHA)}.items():
    shutil.copy(f"{{PRISM}}/{{f}}", f)
    assert h(Path(f).read_bytes()) == want, f"{{f}} differs from the expected (frozen) version"
RADIOUNET = f"{{SCRATCH}}/RadioUNet"
if not os.path.exists(RADIOUNET):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/RonLevie/RadioUNet.git", RADIOUNET], check=True)
cands = glob.glob("/kaggle/input/**/png/buildings_complete", recursive=True)
assert cands, "RadioMapSeer not found under /kaggle/input"
DATA_ROOT = os.path.dirname(os.path.dirname(cands[0]))
WDIR = os.path.dirname(glob.glob("/kaggle/input/**/rgnn_unet_s0.pt", recursive=True)[0])
WSHA = dict(l.split()[::-1] for l in open(f"{{PRISM}}/results_gnn4/weights_sha256.txt").read().splitlines() if l.strip())
MAN = json.load(open(f"{{PRISM}}/results_rms/models_manifest.json"))
for f in sorted(os.listdir(WDIR)):
    if f.endswith(".pt"):
        want = MAN[f]["sha256"] if f.startswith("cnn_feat") else WSHA[f]
        assert h(Path(WDIR, f).read_bytes()) == want, f"weight file {{f}} differs from the recorded sha256"
sys.path.insert(0, "/kaggle/working")
print("DATA_ROOT =", DATA_ROOT, "| weights:", WDIR, sorted(os.listdir(WDIR)), "| cpus:", os.cpu_count())'''

CONFIG = f'''# 2. Config (frozen study config, paths changed) and module check
import importlib
import numpy as np, pandas as pd
assert h(Path("rmbench_gnn4.py").read_bytes()) == "{SHA_G4}", "rmbench_gnn4.py differs from the committed version"
import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3, rmbench_gnn4 as G4
for mod in (R, G, G3, G4): importlib.reload(mod)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
rms = json.load(open(f"{{PRISM}}/results_rms/prereg_rms.json"))
cfg = json.loads(json.dumps(rms["cfg"]))
cfg.update(data_root=DATA_ROOT, radiounet_repo=RADIOUNET, out_dir="results_gnn4", n_jobs=1, device="auto")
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
print("device", DEV, R.torch.cuda.get_device_name(0) if R.torch.cuda.is_available() else "", "| layouts", G4.LAYOUTS, G4.LAYOUT_HP)
RUN_LOG = {{"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "notes": [], "module_sha256": "{SHA_G4}"}}'''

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

MODELS = '''# 4. cnn_feat seed 0 and the GNN v3 confirmatory weights (seed 0); ckpt-map RMSE as a load check
cnn, hp_c, _ = R.load_model(Path(WDIR) / "cnn_feat_s0.pt", "cnn_feat", cfg)
for q in cnn.parameters(): q.requires_grad_(False)
MODELS, HP = {}, {}
for arm in ["cnn_refine_l", "cnn_refine_xl", "unet_attn", "rgnn_unet"]:
    MODELS[arm], HP[arm], _ = G4.load(Path(WDIR) / f"{arm}_s0.pt", arm)
    sc = (G.ckpt_score(arm, MODELS[arm], HP[arm], cfg, ckpt_ctxs, cnn) if G4.ARM_SRC[arm] == "G"
          else G3.ckpt_score(arm, MODELS[arm], HP[arm], cfg, ckpt_ctxs, cnn))
    print(f"{arm}: ckpt-map RMSE {sc:.4f} dB")'''

TRAIN = '''# 5. Train cnn_refine_xl_long (seed 0, 26 400 steps = 3.3 x 8 000; resumable inside the session)
arm = "cnn_refine_xl_long"; HP[arm] = dict(G4.HP4[arm])
p = OUT / "models" / f"{arm}_s0.pt"
if p.exists():
    MODELS[arm], _, info = G4.load(p, arm)
else:
    MODELS[arm], info = G3.train("cnn_refine_xl", HP[arm], cfg, pool, ckpt_ctxs, G4.LONG_STEPS, seed=0, cnn=cnn,
                                 ckpt_every=cfg["ckpt_every"], log_every=2000, max_minutes=180)
    info["arm"] = arm
    G3.save(p, MODELS[arm], HP[arm], info)
    if info["steps_done"] < G4.LONG_STEPS:
        RUN_LOG["notes"].append(f"{arm}: stopped at {info['steps_done']} steps (time limit)")
    pd.DataFrame([{k: v for k, v in info.items() if k != "hist"}]).to_csv(OUT / "models_info.csv", index=False)
    json.dump({arm: info["hist"]}, open(OUT / "train_hist.json", "w"))
print({k: v for k, v in info.items() if k not in ("hist", "hp")})'''

CHECKS = '''# 6. Hidden-pixel check under every layout (gate)
chk = [G4.hidden_pixel_check4(a, MODELS[a], HP[a], cfg, ckpt_ctxs, cnn) for a in ("rgnn_unet", "cnn_refine_xl_long")]
for c in chk: print(c)
RUN_LOG["checks"] = chk
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log.json", "w"), indent=1)
assert all(c["passed"] for c in chk), "a check failed"
print("ALL CHECKS PASSED")'''

EVAL = '''# 7. Evaluate: 88 eval maps x 4 layouts x 3 densities x 2 new draws
PRED = {"cnn_feat": lambda c, l: R.predict_learned("cnn_feat", cnn, hp_c, c, l, cfg)}
for arm in MODELS:
    PRED[arm] = (lambda a: lambda c, l: G4.predict(a, MODELS[a], HP[a], cfg, c, l, cnn))(arm)
t0 = time.time()
df = G4.run_eval4(cfg, EVAL_MAPS, PRED, OUT / "dev4_eval.jsonl", G4.LAYOUTS, 2, "gnn4eval", lambda m: [EVAL_TX[m]])
assert len(df) == len(PRED) * 88 * len(G4.LAYOUTS) * 3 * 2, len(df)
print(f"eval done in {(time.time() - t0) / 60:.1f} min: {len(df)} rows")
order = ["cnn_feat", "cnn_refine_l", "cnn_refine_xl", "cnn_refine_xl_long", "unet_attn", "rgnn_unet"]
tab = df.groupby(["layout", "arm", "alpha"]).rmse.mean().unstack()
print("\\nmean RMSE (dB), 88 eval maps:"); print(tab.round(3).to_string()); tab.to_csv(OUT / "dev4_rmse_table.csv")
df.groupby(["layout", "arm", "alpha"])[["mae", "rmse_los", "rmse_nlos", "rmse_edge10", "bacc_q25", "n_test"]].mean().to_csv(OUT / "dev4_secondary.csv")
print("inference s per call:", df.groupby("arm").t_sec.mean().round(3).to_dict())'''

DECIDE = '''# 8. Contrasts per layout and the pre-written rule (PLAN_gnn4_DEV.md section 4)
C = G4.run_families4(df, cfg["alphas"], G4.DEV4_FAMILIES, G.STAT2, "exploratory")
C.to_csv(OUT / "dev4_contrasts.csv", index=False)
print(C[["layout", "family", "A", "B", "alpha", "mean_A", "mean_B", "gain_pct", "ci_lo", "ci_hi", "p_holm", "verdict", "frac_maps_A_better"]].round(3).to_string(index=False))
DEC = G4.decide_layouts(C, G.STAT2)
g, dg = G4.gap_growth(df)
print("\\ngain of rgnn_unet over cnn_refine_xl (%):"); print(g.round(2).to_string())
print("minus the random-layout gain:"); print(dg.round(2).to_string())
g.to_csv(OUT / "dev4_gap.csv")
print("\\nDECISION:", json.dumps(DEC, indent=1))
RUN_LOG.update(decision=DEC, gap=R.jsonable(g.round(3).to_dict()), finished_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log.json", "w"), indent=1)
if os.path.islink(OUT / "cache_real"): os.unlink(OUT / "cache_real")
print("outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))'''

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell("# GNN v4 dev: label layouts and a compute-matched CNN control (val maps)\n\nPlan and decision rule: `PLAN_gnn4_DEV.md` (written before this run). Generated by `make_gnn4_dev.py`."),
            nbf.v4.new_code_cell(BOOT), nbf.v4.new_code_cell("%%writefile rmbench_gnn4.py\n" + MOD4)] + \
           [nbf.v4.new_code_cell(c) for c in (CONFIG, GEOM, MODELS, TRAIN, CHECKS, EVAL, DECIDE)]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, REPO / "rmbench_gnn4_dev.ipynb")
push = REPO / "kaggle_push" / "rmbench-gnn4-dev"; push.mkdir(parents=True, exist_ok=True)
nbf.write(nb, push / "rmbench_gnn4_dev.ipynb")
(push / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"{USER}/rmbench-gnn4-dev", title="rmbench_gnn4_dev", code_file="rmbench_gnn4_dev.ipynb", language="python",
    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, keywords=[],
    dataset_sources=["compileartisan/radiomapseer", f"{USER}/prism-gnn4-weights"], kernel_sources=[], competition_sources=[],
    model_sources=[], machine_shape="NvidiaTeslaT4"), indent=1))
print("written rmbench_gnn4_dev.ipynb | gnn4 sha", SHA_G4[:16], "| account", USER)

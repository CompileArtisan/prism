"""Freeze the GNN v2 confirmatory record and generate its two Kaggle notebooks.

    python make_gnn2_notebooks.py freeze     # writes results_gnn2_confirm/prereg_gnn2.json (+ .sha256); commit before pushing
    python make_gnn2_notebooks.py notebooks  # writes rmbench_gnn2_confirm.ipynb and rmbench_gnn2_full.ipynb (+ kaggle push folders)

The notebooks embed rmbench_gnn2.py and the frozen record verbatim and check both hashes at run time."""
import hashlib, json, sys, time
from pathlib import Path
import nbformat as nbf

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
OUTD = REPO / "results_gnn2_confirm"
PREREG = OUTD / "prereg_gnn2.json"
sha = lambda b: hashlib.sha256(b).hexdigest()


def freeze():
    import rmbench_rms as R
    import rmbench_gnn2 as G
    rms = json.loads((REPO / "results_rms" / "prereg_rms.json").read_text())
    cfg = json.loads(json.dumps(rms["cfg"]))
    R._STATE["cfg"], R._STATE["data"] = cfg, None            # transmitter choice needs no data (existence is asserted on Kaggle)
    sp = R.loader_split()
    assert sp["test"] == rms["splits"]["test"]
    test_tx = {str(m): G.test_txs(cfg, m, 2) for m in sp["test"]}
    rec = dict(
        title="GNN v2 on RadioMapSeer: confirmatory run",
        frozen_at_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        plan_file="PLAN_gnn2_CONFIRM.md", plan_sha256=sha((REPO / "PLAN_gnn2_CONFIRM.md").read_bytes()),
        module_sha256=sha((REPO / "rmbench_gnn2.py").read_bytes()),
        rmbench_rms_sha256=sha((REPO / "rmbench_rms.py").read_bytes()),
        dev_module_sha256_prefix="85d4e673feb39bbb", dev_commit="79abd24",
        seeds=[0, 1, 2], alphas=cfg["alphas"], n_draws=3, label_role="gnn2test", n_tx_per_map=2,
        test_maps=sp["test"], test_tx=test_tx, ckpt_maps=sp["val"][:cfg["ckpt_val_maps"]],
        hp={a: G.default_hp(a) for a in ["rgnn_cnn", "rgnn_full", "cnn_refine", "cnn_refine_l"]},
        steps=cfg["final_steps"], max_minutes={"rgnn_cnn": 100, "rgnn_full": 100, "cnn_refine": 40, "cnn_refine_l": 60},
        stages={"primary": dict(train=["rgnn_cnn", "cnn_refine", "cnn_refine_l"],
                                score=["idw", "rk_side", "cnn_feat", "cnn_idw", "cnn_refine", "cnn_refine_l", "rgnn_cnn"]),
                "full": dict(train=["rgnn_full"], score=["rk_side", "cnn_feat", "rgnn_xmap", "rgnn_full"])},
        families={k: dict(v, pairs=[list(p) for p in v["pairs"]]) for k, v in G.CONFIRM_FAMILIES.items()},
        stat=dict(R.STAT),
        rule=("primary POSITIVE iff, against each of cnn_feat, cnn_idw, cnn_refine, cnn_refine_l: wins (gain>=2%, ci_lo>0, p_holm<0.05) "
              "at >=2 of 3 densities and never significantly worse (ci_hi<0, p_holm<0.05)"),
        checks=["hidden-pixel change <= 1e-4 dB for seed 0 of every trained arm (12 ckpt maps x 3 densities)",
                "rgnn_cnn seed 0: shuffled-label RMSE > real-label RMSE"],
    )
    OUTD.mkdir(exist_ok=True)
    txt = json.dumps(rec, indent=1, sort_keys=True)
    PREREG.write_text(txt)
    (OUTD / "prereg_gnn2.json.sha256").write_text(sha(txt.encode()) + "\n")
    print("frozen", PREREG, sha(txt.encode())[:16], "| module", rec["module_sha256"][:16], "| plan", rec["plan_sha256"][:16])


BOOT = r'''# 1. Bootstrap: code from GitHub (frozen study module, hash-checked), RadioUNet, dataset, CNN weights
import os, glob, shutil, subprocess, sys, json, time, hashlib, zipfile
from pathlib import Path
os.chdir("/kaggle/working")
SCRATCH = "/kaggle/temp" if (os.path.isdir("/kaggle/temp") and os.access("/kaggle/temp", os.W_OK)) else "/tmp"
PRISM = f"{SCRATCH}/prism"
if not os.path.exists(PRISM):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/CompileArtisan/prism.git", PRISM], check=True)
print("prism commit:", subprocess.run(["git", "-C", PRISM, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
shutil.copy(f"{PRISM}/rmbench_rms.py", "rmbench_rms.py")
RADIOUNET = f"{SCRATCH}/RadioUNet"
if not os.path.exists(RADIOUNET):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/RonLevie/RadioUNet.git", RADIOUNET], check=True)
cands = glob.glob("/kaggle/input/**/png/buildings_complete", recursive=True)
assert cands, "RadioMapSeer not found under /kaggle/input"
DATA_ROOT = os.path.dirname(os.path.dirname(cands[0]))
ZIPS = glob.glob("/kaggle/input/**/cnn_weights_backup.zip", recursive=True)
sys.path.insert(0, "/kaggle/working")
print("DATA_ROOT =", DATA_ROOT, "| cnn zip:", ZIPS, "| scratch:", SCRATCH, "| cpus:", os.cpu_count())'''

FROZEN = r'''# 2. Frozen record: embedded verbatim; the module and the study module must match its hashes
STAGE = "__STAGE__"
PREREG_TEXT = __PREREG_LITERAL__
PREREG_SHA = "__PREREG_SHA__"
h = lambda b: hashlib.sha256(b).hexdigest()
assert h(PREREG_TEXT.encode()) == PREREG_SHA, "frozen record changed"
PRE = json.loads(PREREG_TEXT)
assert h(Path("rmbench_gnn2.py").read_bytes()) == PRE["module_sha256"], "rmbench_gnn2.py differs from the frozen module"
assert h(Path("rmbench_rms.py").read_bytes()) == PRE["rmbench_rms_sha256"], "rmbench_rms.py differs from the frozen study module"
OUT = Path("results_gnn2_confirm"); (OUT / "models").mkdir(parents=True, exist_ok=True)
(OUT / "prereg_gnn2.json").write_text(PREREG_TEXT)
print("stage", STAGE, "| frozen record", PREREG_SHA[:16], "| module", PRE["module_sha256"][:16], "| frozen at", PRE["frozen_at_utc"])'''

CONFIG = r'''# 3. Config = the frozen study config (paths changed); tuned classical settings; test transmitters re-derived and compared
import importlib
import numpy as np, pandas as pd
import rmbench_rms as R, rmbench_gnn2 as G
importlib.reload(R); importlib.reload(G)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
rms = json.load(open(f"{PRISM}/results_rms/prereg_rms.json"))
cfg = json.loads(json.dumps(rms["cfg"]))
cfg.update(data_root=DATA_ROOT, radiounet_repo=RADIOUNET, out_dir=str(OUT), n_jobs=1, device="auto")
cfg["classical_hp"] = json.load(open(f"{PRISM}/results_rms/classical_hp.json"))
learned_hp = json.load(open(f"{PRISM}/results_rms/learned_hp.json"))
os.makedirs(f"{SCRATCH}/cache_real", exist_ok=True)
if not os.path.lexists(OUT / "cache_real"):
    os.symlink(f"{SCRATCH}/cache_real", OUT / "cache_real")
R.init(cfg)
DEV = R._STATE["device"]
splits = R.loader_split()
TEST_MAPS, CKPT_MAPS = PRE["test_maps"], PRE["ckpt_maps"]
assert TEST_MAPS == splits["test"] and CKPT_MAPS == splits["val"][:cfg["ckpt_val_maps"]]
assert not set(TEST_MAPS) & (set(splits["train"]) | set(CKPT_MAPS))
TEST_TX = {int(m): v for m, v in PRE["test_tx"].items()}
for m in TEST_MAPS:
    assert G.test_txs(cfg, m, PRE["n_tx_per_map"]) == TEST_TX[m], f"test transmitters differ on map {m}"
    assert not set(TEST_TX[m]) & set(R.pick_tx(cfg, m, cfg["n_tx_test"], "test"))
cfg["alphas"] = PRE["alphas"]
SEEDS, TRAIN, SCORE = PRE["seeds"], PRE["stages"][STAGE]["train"], PRE["stages"][STAGE]["score"]
print("device", DEV, R.torch.cuda.get_device_name(0) if R.torch.cuda.is_available() else "")
print("test maps", len(TEST_MAPS), "x", PRE["n_tx_per_map"], "tx | seeds", SEEDS, "| train", TRAIN, "| score", SCORE)
RUN_LOG = {"stage": STAGE, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "notes": []}'''

GEOM = r'''# 4. Geometry cache: training pool, checkpoint maps, test maps (label-free features only)
pool = R.make_pool(cfg, splits["train"])
need = {m: R.pick_tx(cfg, m, cfg["n_tx_train"], "train") for m in splits["train"]}
for m in CKPT_MAPS: need[m] = R.pick_tx(cfg, m, 1, "ckpt")
for m in TEST_MAPS: need[m] = TEST_TX[m]
t0 = time.time()
G.precompute_parallel(cfg, list(need), lambda m: need[m], os.cpu_count() or 1)
ckpt_ctxs = R.make_val_ctxs(cfg, CKPT_MAPS, len(CKPT_MAPS), "ckpt")
print(f"geometry done in {(time.time() - t0) / 60:.1f} min | pool {len(pool)} (map, tx) pairs")'''

BASES = r'''# 5. Base models: cnn_feat seeds 0-2 (zip, sha256 vs manifest; retrain if missing); rgnn_xmap seeds 0-2 (stage full)
man = json.load(open(f"{PRISM}/results_rms/models_manifest.json"))
CNN, HP_C = {}, {}
RUN_LOG["cnn_feat_source"] = {}
for s in SEEDS:
    p = OUT / "models" / f"cnn_feat_s{s}.pt"
    if not p.exists():
        for z in ZIPS:
            with zipfile.ZipFile(z) as zf:
                if p.name in zf.namelist():
                    zf.extract(p.name, OUT / "models"); break
    if p.exists():
        RUN_LOG["cnn_feat_source"][s] = "zip, manifest match: %s" % (h(p.read_bytes()) == man[p.name]["sha256"])
        CNN[s], HP_C[s], _ = R.load_model(p, "cnn_feat", cfg)
    else:
        RUN_LOG["cnn_feat_source"][s] = "retrained in this run"
        HP_C[s] = learned_hp["cnn_feat"]
        CNN[s], inf = R.train_model("cnn_feat", HP_C[s], s, cfg["final_steps"], cfg, pool, ckpt_ctxs)
        R.save_model(p, CNN[s], HP_C[s], inf)
    for q in CNN[s].parameters():
        q.requires_grad_(False)
    print(f"cnn_feat s{s}: {RUN_LOG['cnn_feat_source'][s]} | ckpt-map RMSE {R.val_score('cnn_feat', CNN[s], HP_C[s], cfg, ckpt_ctxs, 'ckpt'):.3f} dB")
XMAP = {}
if "rgnn_xmap" in SCORE:
    for s in SEEDS:
        XMAP[s] = R.load_model(f"{PRISM}/results_rms/models/rgnn_xmap_s{s}.pt", "rgnn_xmap", cfg)[:2]'''

TRAINC = r'''# 6. Train the stage's arms, 3 seeds; seed s refines cnn_feat seed s (resumable inside the session)
MODELS, INFO, HP = {}, {}, {a: dict(PRE["hp"][a]) for a in TRAIN}
for s in SEEDS:
    for arm in TRAIN:
        p = OUT / "models" / f"{arm}_s{s}.pt"
        if p.exists():
            MODELS[(arm, s)], _, INFO[(arm, s)] = G.load(p, arm); print("loaded", p); continue
        R.log(f"training {arm} seed {s}")
        MODELS[(arm, s)], INFO[(arm, s)] = G.train(arm, HP[arm], cfg, pool, ckpt_ctxs, PRE["steps"], seed=s,
                                                   cnn=None if arm == "rgnn_full" else CNN[s], ckpt_every=cfg["ckpt_every"],
                                                   log_every=1000, max_minutes=PRE["max_minutes"][arm])
        G.save(p, MODELS[(arm, s)], HP[arm], INFO[(arm, s)])
        if INFO[(arm, s)]["steps_done"] < PRE["steps"]:
            RUN_LOG["notes"].append(f"{arm} seed {s}: stopped at {INFO[(arm, s)]['steps_done']} steps (time limit)")
info_df = pd.DataFrame([{k: v for k, v in i.items() if k != "hist"} for i in INFO.values()])
info_df.to_csv(OUT / f"models_info_{STAGE}.csv", index=False)
json.dump({f"{k[0]}_s{k[1]}": v["hist"] for k, v in INFO.items()}, open(OUT / f"train_hist_{STAGE}.json", "w"))
print(info_df[["arm", "seed", "params", "steps_done", "train_sec", "base_ckpt_val_rmse", "best_ckpt_val_rmse"]].to_string(index=False))'''

CHECKS = r'''# 7. Checks (gates) on the checkpoint val maps, before any test map is read
chk = []
for arm in TRAIN:
    chk.append(G.hidden_pixel_check(arm, MODELS[(arm, 0)], HP[arm], cfg, ckpt_ctxs, None if arm == "rgnn_full" else CNN[0]))
if "rgnn_cnn" in TRAIN:
    chk.append(G.shuffled_label_check("rgnn_cnn", MODELS[("rgnn_cnn", 0)], HP["rgnn_cnn"], cfg, ckpt_ctxs, CNN[0]))
for c in chk: print(c)
RUN_LOG["checks"] = chk
json.dump(R.jsonable(RUN_LOG), open(OUT / f"run_log_{STAGE}.json", "w"), indent=1)
assert all(c["passed"] for c in chk), "a check failed: the test maps are not scored"
print("ALL CHECKS PASSED")'''

EVALC = r'''# 8. Score the test maps (2 transmitters x 3 densities x 3 draws per map; resumable)
P = {}
if "idw" in SCORE:     P["idw"] = lambda c, l: R.predict_classical("idw", c, l, cfg)
if "rk_side" in SCORE: P["rk_side"] = lambda c, l: R.predict_classical("rk_side", c, l, cfg)
for s in SEEDS:
    P[f"cnn_feat@{s}"] = (lambda s: lambda c, l: R.predict_learned("cnn_feat", CNN[s], HP_C[s], c, l, cfg))(s)
    if "cnn_idw" in SCORE:
        P[f"cnn_idw@{s}"] = (lambda s: lambda c, l: G.predict("cnn_idw", None, G.REFINE_HP, cfg, c, l, CNN[s]))(s)
    if "rgnn_xmap" in SCORE:
        P[f"rgnn_xmap@{s}"] = (lambda s: lambda c, l: R.predict_learned("rgnn_xmap", XMAP[s][0], XMAP[s][1], c, l, cfg))(s)
    for arm in TRAIN:
        P[f"{arm}@{s}"] = (lambda a, s: lambda c, l: G.predict(a, MODELS[(a, s)], HP[a], cfg, c, l, None if a == "rgnn_full" else CNN[s]))(arm, s)
print("predictors:", list(P))
t0 = time.time()
df = G.run_eval(cfg, TEST_MAPS, P, OUT / f"confirm_{STAGE}_eval.jsonl", n_draws=PRE["n_draws"], role=PRE["label_role"],
                tx_fn=lambda m: TEST_TX[int(m)])
print(f"scoring done in {(time.time() - t0) / 60:.1f} min: {len(df)} rows, {df['map'].nunique()} maps")
expect = len(P) * len(TEST_MAPS) * PRE["n_tx_per_map"] * len(PRE["alphas"]) * PRE["n_draws"]
assert len(df) == expect, (len(df), expect)
tab = df.groupby(["arm", "alpha"]).rmse.mean().unstack()
print("\nmean RMSE (dB), test maps:"); print(tab.round(3).to_string()); tab.to_csv(OUT / f"confirm_{STAGE}_rmse_table.csv")
seedsd = df[df.seed >= 0].groupby(["arm", "seed", "alpha"]).rmse.mean().groupby(["arm", "alpha"]).std().unstack()
print("\ntraining-seed spread (std of mean RMSE over seeds, dB):"); print(seedsd.round(3).to_string())
df.groupby(["arm", "alpha"])[["mae", "rmse_los", "rmse_nlos", "rmse_edge10", "bacc_q25"]].mean().to_csv(OUT / f"confirm_{STAGE}_secondary.csv")'''

DECIDE = r'''# 9. Confirmatory contrasts (families inside this stage) and the frozen decision rule
fams = {k: dict(v, pairs=[tuple(p) for p in v["pairs"]]) for k, v in PRE["families"].items()}
C = G.confirm_contrasts(df, PRE["alphas"], fams, PRE["stat"])
C.to_csv(OUT / f"confirm_{STAGE}_contrasts.csv", index=False)
print(C[["family", "A", "B", "alpha", "n_maps", "mean_A", "mean_B", "gain_pct", "ci_lo", "ci_hi", "p_holm", "verdict", "frac_maps_A_better"]].round(3).to_string(index=False))
DEC = G.decide_confirm(C, PRE["stat"])
print("\nDECISION:", json.dumps(DEC, indent=1))
RUN_LOG["decision"] = DEC
RUN_LOG["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
json.dump(R.jsonable(RUN_LOG), open(OUT / f"run_log_{STAGE}.json", "w"), indent=1)
if os.path.islink(OUT / "cache_real"):
    os.unlink(OUT / "cache_real")
for p in (OUT / "models").glob("cnn_feat_s*.pt"):
    p.unlink()                                          # copies of the zip; keep the output small
print("outputs:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))'''


def notebooks():
    txt = PREREG.read_text()
    assert (OUTD / "prereg_gnn2.json.sha256").read_text().strip() == sha(txt.encode()), "prereg sha file out of date"
    pre = json.loads(txt)
    mod = (REPO / "rmbench_gnn2.py").read_text()
    assert sha(mod.encode()) == pre["module_sha256"], "module changed after the freeze"
    for stage, slug, title in [("primary", "rmbench-gnn2-confirm", "rmbench_gnn2_confirm"), ("full", "rmbench-gnn2-full", "rmbench_gnn2_full")]:
        nb = nbf.v4.new_notebook()
        C, M = nbf.v4.new_code_cell, nbf.v4.new_markdown_cell
        nb.cells = [
            M(f"# GNN v2 confirmatory run, stage `{stage}`\n\nFrozen plan: `PLAN_gnn2_CONFIRM.md`; frozen record `results_gnn2_confirm/prereg_gnn2.json` "
              f"(sha256 `{sha(txt.encode())[:16]}`). Generated by `make_gnn2_notebooks.py`; do not edit by hand."),
            C(BOOT), C("%%writefile rmbench_gnn2.py\n" + mod),
            C(FROZEN.replace("__STAGE__", stage).replace("__PREREG_LITERAL__", repr(txt)).replace("__PREREG_SHA__", sha(txt.encode()))),
            C(CONFIG), C(GEOM), C(BASES), C(TRAINC), C(CHECKS), C(EVALC), C(DECIDE)]
        nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        nb.metadata["language_info"] = {"name": "python"}
        nbf.write(nb, REPO / f"{title}.ipynb")
        push = REPO / "kaggle_push" / slug
        push.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, push / f"{title}.ipynb")
        (push / "kernel-metadata.json").write_text(json.dumps(dict(
            id=f"compileartisan/{slug}", title=title, code_file=f"{title}.ipynb", language="python", kernel_type="notebook",
            is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, keywords=[],
            dataset_sources=["compileartisan/radiomapseer"], kernel_sources=["compileartisan/rmbench-rms"],
            competition_sources=[], model_sources=[], machine_shape="NvidiaTeslaT4"), indent=1))
        print("written", title, "->", push)


if __name__ == "__main__":
    {"freeze": freeze, "notebooks": notebooks}[sys.argv[1]]()

"""GNN v3 confirmatory run: freeze the record, generate the two Kaggle notebooks, and build the merged report.

    python make_gnn3_confirm.py freeze      # results_gnn3_confirm/prereg_gnn3.json (+ .sha256); commit and push before running
    python make_gnn3_confirm.py notebooks   # rmbench_gnn3_confirm.ipynb, rmbench_gnn3_ablation.ipynb (+ kaggle_push/ folders)
    python make_gnn3_confirm.py report      # after both runs: merge eval files, all families, decision -> results_gnn3_confirm/"""
import hashlib, json, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
OUTD = REPO / "results_gnn3_confirm"
PREREG = OUTD / "prereg_gnn3.json"
sha = lambda b: hashlib.sha256(b).hexdigest()


def freeze():
    import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3
    rms = json.loads((REPO / "results_rms" / "prereg_rms.json").read_text())
    cfg = json.loads(json.dumps(rms["cfg"]))
    R._STATE["cfg"], R._STATE["data"] = cfg, None
    sp = R.loader_split()
    assert sp["test"] == rms["splits"]["test"]
    rec = dict(
        title="GNN v3 on RadioMapSeer: confirmatory run for rgnn_unet",
        frozen_at_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        plan_file="PLAN_gnn3_CONFIRM.md", plan_sha256=sha((REPO / "PLAN_gnn3_CONFIRM.md").read_bytes()),
        module_sha256=sha((REPO / "rmbench_gnn3.py").read_bytes()),
        rmbench_gnn2_sha256=sha((REPO / "rmbench_gnn2.py").read_bytes()),
        rmbench_rms_sha256=sha((REPO / "rmbench_rms.py").read_bytes()),
        dev_module_sha256_prefix="cb742c37f6cbd8de",
        seeds=[0, 1, 2], alphas=cfg["alphas"], n_draws=3, label_role="gnn3test", n_tx_per_map=2,
        test_maps=sp["test"], test_tx={str(m): G3.test_txs3(cfg, m, 2) for m in sp["test"]},
        ckpt_maps=sp["val"][:cfg["ckpt_val_maps"]],
        hp={"rgnn_unet": G3.HP3["rgnn_unet"], "cnn_refine_xl": G3.HP3["cnn_refine_xl"], "unet_attn": G3.HP3["unet_attn"],
            "cnn_refine_l": G.REFINE_L_HP},
        steps=cfg["final_steps"], max_minutes={"rgnn_unet": 120, "cnn_refine_l": 40, "cnn_refine_xl": 45, "unet_attn": 60},
        stages={"primary": dict(train=["cnn_refine_l", "cnn_refine_xl", "rgnn_unet"], score=["cnn_feat", "cnn_refine_l", "cnn_refine_xl", "rgnn_unet"]),
                "ablation": dict(train=["unet_attn"], score=["cnn_feat", "unet_attn"])},
        families={k: dict(v, pairs=[list(p) for p in v["pairs"]]) for k, v in G3.CONFIRM3_FAMILIES.items()},
        stat=dict(R.STAT),
        rule=("primary POSITIVE iff, against both cnn_refine_l and cnn_refine_xl: wins (gain>=2%, ci_lo>0, p_holm<0.05) at >=2 of 3 "
              "densities and never significantly worse; ablation graph_adds iff rgnn_unet wins against unet_attn at >=2 of 3 and never worse"),
    )
    OUTD.mkdir(exist_ok=True)
    txt = json.dumps(rec, indent=1, sort_keys=True)
    PREREG.write_text(txt)
    (OUTD / "prereg_gnn3.json.sha256").write_text(sha(txt.encode()) + "\n")
    print("frozen", sha(txt.encode())[:16], "| module", rec["module_sha256"][:16], "| plan", rec["plan_sha256"][:16])


BOOT = r'''# 1. Bootstrap: frozen modules from GitHub (hash-checked), RadioUNet, dataset, CNN weights
import os, glob, shutil, subprocess, sys, json, time, hashlib, zipfile
from pathlib import Path
os.chdir("/kaggle/working")
SCRATCH = "/kaggle/temp" if (os.path.isdir("/kaggle/temp") and os.access("/kaggle/temp", os.W_OK)) else "/tmp"
PRISM = f"{SCRATCH}/prism"
if not os.path.exists(PRISM):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/CompileArtisan/prism.git", PRISM], check=True)
print("prism commit:", subprocess.run(["git", "-C", PRISM, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
for f in ["rmbench_rms.py", "rmbench_gnn2.py"]:
    shutil.copy(f"{PRISM}/{f}", f)
RADIOUNET = f"{SCRATCH}/RadioUNet"
if not os.path.exists(RADIOUNET):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/RonLevie/RadioUNet.git", RADIOUNET], check=True)
cands = glob.glob("/kaggle/input/**/png/buildings_complete", recursive=True)
assert cands, "RadioMapSeer not found under /kaggle/input"
DATA_ROOT = os.path.dirname(os.path.dirname(cands[0]))
ZIPS = glob.glob("/kaggle/input/**/cnn_weights_backup.zip", recursive=True)
sys.path.insert(0, "/kaggle/working")
print("DATA_ROOT =", DATA_ROOT, "| cnn zip:", ZIPS, "| cpus:", os.cpu_count())'''

FROZEN = r'''# 2. Frozen record (embedded verbatim) and module hashes
STAGE = "__STAGE__"
PREREG_TEXT = __PREREG_LITERAL__
h = lambda b: hashlib.sha256(b).hexdigest()
assert h(PREREG_TEXT.encode()) == "__PREREG_SHA__", "frozen record changed"
PRE = json.loads(PREREG_TEXT)
for f, k in [("rmbench_gnn3.py", "module_sha256"), ("rmbench_gnn2.py", "rmbench_gnn2_sha256"), ("rmbench_rms.py", "rmbench_rms_sha256")]:
    assert h(Path(f).read_bytes()) == PRE[k], f"{f} differs from the frozen version"
OUT = Path("results_gnn3_confirm"); (OUT / "models").mkdir(parents=True, exist_ok=True)
(OUT / "prereg_gnn3.json").write_text(PREREG_TEXT)
print("stage", STAGE, "| frozen", PRE["frozen_at_utc"], "| module", PRE["module_sha256"][:16])'''

CONFIG = r'''# 3. Config; test transmitters re-derived and compared with the frozen list
import importlib
import numpy as np, pandas as pd
import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3
importlib.reload(R); importlib.reload(G); importlib.reload(G3)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
rms = json.load(open(f"{PRISM}/results_rms/prereg_rms.json"))
cfg = json.loads(json.dumps(rms["cfg"]))
cfg.update(data_root=DATA_ROOT, radiounet_repo=RADIOUNET, out_dir=str(OUT), n_jobs=1, device="auto")
cfg["classical_hp"] = json.load(open(f"{PRISM}/results_rms/classical_hp.json"))
cfg["alphas"] = PRE["alphas"]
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
    assert G3.test_txs3(cfg, m, PRE["n_tx_per_map"]) == TEST_TX[m], f"test transmitters differ on map {m}"
SEEDS, TRAIN, SCORE, HP = PRE["seeds"], PRE["stages"][STAGE]["train"], PRE["stages"][STAGE]["score"], PRE["hp"]
OLD = ("cnn_refine_l",)          # arms implemented in rmbench_gnn2
print("device", DEV, R.torch.cuda.get_device_name(0) if R.torch.cuda.is_available() else "", "| train", TRAIN, "| score", SCORE)
RUN_LOG = {"stage": STAGE, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "notes": []}'''

GEOM = r'''# 4. Geometry cache
pool = R.make_pool(cfg, splits["train"])
need = {m: R.pick_tx(cfg, m, cfg["n_tx_train"], "train") for m in splits["train"]}
for m in CKPT_MAPS: need[m] = R.pick_tx(cfg, m, 1, "ckpt")
for m in TEST_MAPS: need[m] = TEST_TX[m]
t0 = time.time()
G.precompute_parallel(cfg, list(need), lambda m: need[m], os.cpu_count() or 1)
ckpt_ctxs = R.make_val_ctxs(cfg, CKPT_MAPS, len(CKPT_MAPS), "ckpt")
print(f"geometry done in {(time.time() - t0) / 60:.1f} min")'''

BASES = r'''# 5. cnn_feat seeds 0-2 from the zip (sha256 vs manifest; no retraining in this run)
man = json.load(open(f"{PRISM}/results_rms/models_manifest.json"))
CNN, HP_C = {}, {}
for s in SEEDS:
    p = OUT / "models" / f"cnn_feat_s{s}.pt"
    for z in ZIPS:
        with zipfile.ZipFile(z) as zf:
            if not p.exists() and p.name in zf.namelist():
                zf.extract(p.name, OUT / "models")
    assert p.exists() and h(p.read_bytes()) == man[p.name]["sha256"], f"{p.name} missing or not the manifest file"
    CNN[s], HP_C[s], _ = R.load_model(p, "cnn_feat", cfg)
    for q in CNN[s].parameters(): q.requires_grad_(False)
print("cnn_feat seeds loaded:", list(CNN))'''

TRAINC = r'''# 6. Train (3 seeds; seed s refines cnn_feat seed s; resumable inside the session)
MODELS, INFO = {}, {}
for s in SEEDS:
    for arm in TRAIN:
        p = OUT / "models" / f"{arm}_s{s}.pt"
        if p.exists():
            MODELS[(arm, s)], _, INFO[(arm, s)] = (G.load(p, arm) if arm in OLD else G3.load(p, arm)); continue
        R.log(f"training {arm} seed {s}")
        fn = G.train if arm in OLD else G3.train
        MODELS[(arm, s)], INFO[(arm, s)] = fn(arm, dict(HP[arm]), cfg, pool, ckpt_ctxs, PRE["steps"], seed=s, cnn=CNN[s],
                                              ckpt_every=cfg["ckpt_every"], log_every=2000, max_minutes=PRE["max_minutes"][arm])
        G.save(p, MODELS[(arm, s)], HP[arm], INFO[(arm, s)])
        if INFO[(arm, s)]["steps_done"] < PRE["steps"]:
            RUN_LOG["notes"].append(f"{arm} seed {s}: stopped at {INFO[(arm, s)]['steps_done']} steps (time limit)")
info_df = pd.DataFrame([{k: v for k, v in i.items() if k != "hist"} for i in INFO.values()])
info_df.to_csv(OUT / f"models_info_{STAGE}.csv", index=False)
json.dump({f"{k[0]}_s{k[1]}": v["hist"] for k, v in INFO.items()}, open(OUT / f"train_hist_{STAGE}.json", "w"))
print(info_df[["arm", "seed", "params", "steps_done", "train_sec", "base_ckpt_val_rmse", "best_ckpt_val_rmse"]].to_string(index=False))'''

CHECKS = r'''# 7. Checks (gates) on the checkpoint maps before any test map is read
pred_fn = lambda arm: (lambda m_, hp_, c, l, cn: G.predict(arm, m_, hp_, cfg, c, l, cn)) if arm in OLD else (lambda m_, hp_, c, l, cn: G3.predict(arm, m_, hp_, cfg, c, l, cn))
chk = []
for arm in TRAIN:
    if arm in OLD:
        chk.append(G.hidden_pixel_check(arm, MODELS[(arm, 0)], HP[arm], cfg, ckpt_ctxs, CNN[0]))
    else:
        chk.append(G3.hidden_pixel_check3(arm, MODELS[(arm, 0)], HP[arm], cfg, ckpt_ctxs, CNN[0]))
if "rgnn_unet" in TRAIN:
    chk.append(G3.shuffled_label_check3("rgnn_unet", MODELS[("rgnn_unet", 0)], HP["rgnn_unet"], cfg, ckpt_ctxs, CNN[0]))
for c in chk: print(c)
RUN_LOG["checks"] = chk
json.dump(R.jsonable(RUN_LOG), open(OUT / f"run_log_{STAGE}.json", "w"), indent=1)
assert all(c["passed"] for c in chk), "a check failed: the test maps are not scored"
print("ALL CHECKS PASSED")'''

EVALC = r'''# 8. Score the test maps (2 never-scored transmitters x 3 densities x 3 draws per map; resumable)
P = {}
for s in SEEDS:
    P[f"cnn_feat@{s}"] = (lambda s: lambda c, l: R.predict_learned("cnn_feat", CNN[s], HP_C[s], c, l, cfg))(s)
    for arm in TRAIN:
        if arm in OLD:
            P[f"{arm}@{s}"] = (lambda a, s: lambda c, l: G.predict(a, MODELS[(a, s)], HP[a], cfg, c, l, CNN[s]))(arm, s)
        else:
            P[f"{arm}@{s}"] = (lambda a, s: lambda c, l: G3.predict(a, MODELS[(a, s)], HP[a], cfg, c, l, CNN[s]))(arm, s)
t0 = time.time()
df = G.run_eval(cfg, TEST_MAPS, P, OUT / f"confirm_{STAGE}_eval.jsonl", n_draws=PRE["n_draws"], role=PRE["label_role"],
                tx_fn=lambda m: TEST_TX[int(m)])
expect = len(P) * len(TEST_MAPS) * PRE["n_tx_per_map"] * len(PRE["alphas"]) * PRE["n_draws"]
assert len(df) == expect, (len(df), expect)
print(f"scoring done in {(time.time() - t0) / 60:.1f} min: {len(df)} rows")
tab = df.groupby(["arm", "alpha"]).rmse.mean().unstack()
print("\nmean RMSE (dB), test maps:"); print(tab.round(3).to_string()); tab.to_csv(OUT / f"confirm_{STAGE}_rmse_table.csv")
df.groupby(["arm", "alpha"])[["mae", "rmse_los", "rmse_nlos", "rmse_edge10", "bacc_q25"]].mean().to_csv(OUT / f"confirm_{STAGE}_secondary.csv")'''

DECIDE = r'''# 9. Contrasts available in this stage; the merged ablation is computed by make_gnn3_confirm.py report
fams = {k: dict(v, pairs=[tuple(p) for p in v["pairs"] if p[0] in set(df.arm) and p[1] in set(df.arm)]) for k, v in PRE["families"].items()}
fams = {k: v for k, v in fams.items() if v["pairs"] and (k != "ablation")}
if fams:
    C = R.run_families(df, PRE["alphas"], "rmse", fams, PRE["stat"], "rel", "confirmatory")
    C.to_csv(OUT / f"confirm_{STAGE}_contrasts.csv", index=False)
    print(C[["family", "A", "B", "alpha", "mean_A", "mean_B", "gain_pct", "ci_lo", "ci_hi", "p_holm", "verdict", "frac_maps_A_better"]].round(3).to_string(index=False))
    DEC = G3.decide_confirm3(C, PRE["stat"]); print("\nDECISION:", json.dumps(DEC, indent=1)); RUN_LOG["decision"] = DEC
RUN_LOG["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
json.dump(R.jsonable(RUN_LOG), open(OUT / f"run_log_{STAGE}.json", "w"), indent=1)
if os.path.islink(OUT / "cache_real"): os.unlink(OUT / "cache_real")
for p in (OUT / "models").glob("cnn_feat_s*.pt"): p.unlink()
print("outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))'''


def notebooks():
    import nbformat as nbf
    txt = PREREG.read_text()
    assert (OUTD / "prereg_gnn3.json.sha256").read_text().strip() == sha(txt.encode())
    pre = json.loads(txt)
    mod = (REPO / "rmbench_gnn3.py").read_text()
    assert sha(mod.encode()) == pre["module_sha256"], "module changed after the freeze"
    for stage, slug in [("primary", "rmbench-gnn3-confirm"), ("ablation", "rmbench-gnn3-ablation")]:
        title = slug.replace("-", "_")
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(f"# GNN v3 confirmatory run, stage `{stage}`\n\nFrozen plan `PLAN_gnn3_CONFIRM.md`, record sha256 `{sha(txt.encode())[:16]}`. Generated by `make_gnn3_confirm.py`."),
                    nbf.v4.new_code_cell(BOOT), nbf.v4.new_code_cell("%%writefile rmbench_gnn3.py\n" + mod),
                    nbf.v4.new_code_cell(FROZEN.replace("__STAGE__", stage).replace("__PREREG_LITERAL__", repr(txt)).replace("__PREREG_SHA__", sha(txt.encode())))] + \
                   [nbf.v4.new_code_cell(c) for c in (CONFIG, GEOM, BASES, TRAINC, CHECKS, EVALC, DECIDE)]
        nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        nb.metadata["language_info"] = {"name": "python"}
        nbf.write(nb, REPO / f"{title}.ipynb")
        push = REPO / "kaggle_push" / slug; push.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, push / f"{title}.ipynb")
        (push / "kernel-metadata.json").write_text(json.dumps(dict(
            id=f"compileartisan/{slug}", title=title, code_file=f"{title}.ipynb", language="python", kernel_type="notebook",
            is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, keywords=[],
            dataset_sources=["compileartisan/radiomapseer"], kernel_sources=["compileartisan/rmbench-rms"],
            competition_sources=[], model_sources=[], machine_shape="NvidiaTeslaT4"), indent=1))
        print("written", title)


def report():
    import pandas as pd
    import rmbench_rms as R, rmbench_gnn3 as G3
    pre = json.loads(PREREG.read_text())
    dfs = [R.read_jsonl(OUTD / f"confirm_{s}_eval.jsonl") for s in ("primary", "ablation")]
    df = G3.merge_stages(dfs)
    fams = {k: dict(v, pairs=[tuple(p) for p in v["pairs"]]) for k, v in pre["families"].items()}
    C = R.run_families(df, pre["alphas"], "rmse", fams, pre["stat"], "rel", "confirmatory")
    C.to_csv(OUTD / "confirm_all_contrasts.csv", index=False)
    D = G3.decide_confirm3(C, pre["stat"])
    tab = df.groupby(["arm", "alpha"]).rmse.mean().unstack()
    tab.to_csv(OUTD / "confirm_all_rmse_table.csv")
    (OUTD / "decision.json").write_text(json.dumps(D, indent=1))
    pd.set_option("display.width", 220)
    print(tab.round(3).to_string())
    print(C[["family", "A", "B", "alpha", "gain_pct", "ci_lo", "ci_hi", "p_holm", "verdict", "frac_maps_A_better"]].round(3).to_string(index=False))
    print(json.dumps(D, indent=1))


if __name__ == "__main__":
    {"freeze": freeze, "notebooks": notebooks, "report": report}[sys.argv[1]]()

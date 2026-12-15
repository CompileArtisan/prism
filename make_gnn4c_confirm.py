"""GNN v4c confirmatory run (PLAN_gnn4c_CONFIRM.md): freeze the record, generate the three Kaggle notebooks, build the report.

    python make_gnn4c_confirm.py freeze      # results_gnn4c/prereg_gnn4c.json (+ .sha256); commit and push to main before running
    python make_gnn4c_confirm.py notebooks   # rmbench_gnn4c_{train_a,train_b,score}.ipynb (+ kaggle_push/ folders)
    python make_gnn4c_confirm.py report      # after the score run: tables from results_gnn4c/ (downloaded)"""
import hashlib, json, os, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
OUTD = REPO / "results_gnn4c"
PREREG = OUTD / "prereg_gnn4c.json"
USER = os.environ.get("KAGGLE_USER", "compileartisan")
MODS = ["rmbench_rms.py", "rmbench_gnn2.py", "rmbench_gnn3.py", "rmbench_gnn4.py", "rmbench_gnn4b.py", "rmbench_gnn4c.py"]
sha = lambda b: hashlib.sha256(b).hexdigest()
STAGES = {"train_a": dict(train=[["rgnn_unet_long", 1], ["cnn_refine_xl_long", 1]]),
          "train_b": dict(train=[["rgnn_unet_long", 2], ["cnn_refine_xl_long", 2]]),
          "score": dict(train=[])}
SLUG = {k: f"rmbench-gnn4c-{k.replace('_', '-')}" for k in STAGES}


def freeze():
    import rmbench_rms as R, rmbench_gnn3 as G3, rmbench_gnn4 as G4, rmbench_gnn4b as G4B, rmbench_gnn4c as G4C
    rms = json.loads((REPO / "results_rms" / "prereg_rms.json").read_text())
    cfg = json.loads(json.dumps(rms["cfg"]))
    R._STATE["cfg"], R._STATE["data"] = cfg, None
    sp = R.loader_split()
    assert sp["test"] == rms["splits"]["test"]
    seed0 = {}
    for f in ("results_gnn4/cnn_refine_xl_long_s0.sha256", "results_gnn4b/rgnn_unet_long_s0.sha256"):
        h_, name = (REPO / f).read_text().split()
        seed0[name] = h_
    rec = dict(
        title="GNN v4c on RadioMapSeer: confirmatory run, rgnn_unet_long vs cnn_refine_xl_long under clustered label layouts",
        frozen_at_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        plan_file="PLAN_gnn4c_CONFIRM.md", plan_sha256=sha((REPO / "PLAN_gnn4c_CONFIRM.md").read_bytes()),
        module_sha256={m: sha((REPO / m).read_bytes()) for m in MODS},
        seeds=[0, 1, 2], alphas=cfg["alphas"], n_draws=2, label_role="gnn4ctest", n_tx_per_map=2,
        layouts=list(G4.LAYOUTS), layout_hp=G4.LAYOUT_HP, primary_layouts=list(G4C.PRIMARY_LAYOUTS),
        secondary_layouts=list(G4C.SECONDARY_LAYOUTS),
        test_maps=sp["test"], test_tx={str(m): G4C.test_txs4(cfg, m, 2) for m in sp["test"]},
        ckpt_maps=sp["val"][:cfg["ckpt_val_maps"]],
        hp={a: G4B.HP4B[a] for a in G4C.ARMS}, base_arm={a: G4B.BASE[a] for a in G4C.ARMS},
        steps=G4B.LONG_STEPS, max_minutes={"rgnn_unet_long": 400, "cnn_refine_xl_long": 150},
        seed0_sha256=seed0, stages=STAGES,
        stat=dict(R.STAT),
        rule=("POSITIVE iff under both cluster and route rgnn_unet_long wins against cnn_refine_xl_long (gain>=2%, ci_lo>0, "
              "p_holm<0.05; Holm over the 6 primary tests) at >=2 of 3 densities and is never significantly worse; "
              "one layout passing = positive for that layout only"),
        gates=("hidden-pixel: shifts 0/50/500 dB under all layouts, fail iff c500>1e-3 or c500>4*c50, every model and seed; "
               "shuffled labels must raise RMSE, every model and seed; weight sha256 checks"),
    )
    OUTD.mkdir(exist_ok=True)
    txt = json.dumps(rec, indent=1, sort_keys=True)
    PREREG.write_text(txt)
    (OUTD / "prereg_gnn4c.json.sha256").write_text(sha(txt.encode()) + "\n")
    print("frozen", sha(txt.encode())[:16], "| plan", rec["plan_sha256"][:16], "| test maps", len(rec["test_maps"]))


BOOT = r'''# 1. Bootstrap: modules from GitHub (hash-checked against the frozen record in cell 2), RadioUNet, dataset, weights
import os, glob, shutil, subprocess, sys, json, time, hashlib
from pathlib import Path
os.chdir("/kaggle/working")
SCRATCH = "/kaggle/temp" if (os.path.isdir("/kaggle/temp") and os.access("/kaggle/temp", os.W_OK)) else "/tmp"
PRISM = f"{SCRATCH}/prism"
if not os.path.exists(PRISM):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/CompileArtisan/prism.git", PRISM], check=True)
print("prism commit:", subprocess.run(["git", "-C", PRISM, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
for f in __MODS__:
    shutil.copy(f"{PRISM}/{f}", f)
RADIOUNET = f"{SCRATCH}/RadioUNet"
if not os.path.exists(RADIOUNET):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/RonLevie/RadioUNet.git", RADIOUNET], check=True)
cands = glob.glob("/kaggle/input/**/png/buildings_complete", recursive=True)
assert cands, "RadioMapSeer not found under /kaggle/input"
DATA_ROOT = os.path.dirname(os.path.dirname(cands[0]))
W = glob.glob("/kaggle/input/**/cnn_feat_s0.pt", recursive=True)
assert len(W) == 1, W
WDIR = os.path.dirname(W[0])
sys.path.insert(0, "/kaggle/working")
print("DATA_ROOT =", DATA_ROOT, "| weights:", WDIR, sorted(os.listdir(WDIR)), "| cpus:", os.cpu_count())'''

FROZEN = r'''# 2. Frozen record (embedded verbatim) and module hashes
STAGE = "__STAGE__"
PREREG_TEXT = __PREREG_LITERAL__
h = lambda b: hashlib.sha256(b).hexdigest()
assert h(PREREG_TEXT.encode()) == "__PREREG_SHA__", "frozen record changed"
PRE = json.loads(PREREG_TEXT)
for f, want in PRE["module_sha256"].items():
    assert h(Path(f).read_bytes()) == want, f"{f} differs from the frozen version"
assert h(Path(PRISM, PRE["plan_file"]).read_bytes()) == PRE["plan_sha256"], "plan changed after the freeze"
OUT = Path("results_gnn4c"); (OUT / "models").mkdir(parents=True, exist_ok=True)
(OUT / "prereg_gnn4c.json").write_text(PREREG_TEXT)
print("stage", STAGE, "| frozen", PRE["frozen_at_utc"])'''

CONFIG = r'''# 3. Config; test transmitters re-derived and compared with the frozen list
import importlib
import numpy as np, pandas as pd
import rmbench_rms as R, rmbench_gnn2 as G, rmbench_gnn3 as G3, rmbench_gnn4 as G4, rmbench_gnn4b as G4B, rmbench_gnn4c as G4C
for mod in (R, G, G3, G4, G4B, G4C): importlib.reload(mod)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
rms = json.load(open(f"{PRISM}/results_rms/prereg_rms.json"))
cfg = json.loads(json.dumps(rms["cfg"]))
cfg.update(data_root=DATA_ROOT, radiounet_repo=RADIOUNET, out_dir=str(OUT), n_jobs=1, device="auto")
cfg["classical_hp"] = json.load(open(f"{PRISM}/results_rms/classical_hp.json"))
cfg["alphas"] = PRE["alphas"]
assert G4.LAYOUT_HP == PRE["layout_hp"] and list(G4.LAYOUTS) == PRE["layouts"]
os.makedirs(f"{SCRATCH}/cache_real", exist_ok=True)
if not os.path.lexists(OUT / "cache_real"):
    os.symlink(f"{SCRATCH}/cache_real", OUT / "cache_real")
R.init(cfg)
splits = R.loader_split()
TEST_MAPS, CKPT_MAPS = PRE["test_maps"], PRE["ckpt_maps"]
assert TEST_MAPS == splits["test"] and CKPT_MAPS == splits["val"][:cfg["ckpt_val_maps"]]
assert not set(TEST_MAPS) & (set(splits["train"]) | set(CKPT_MAPS))
TEST_TX = {int(m): v for m, v in PRE["test_tx"].items()}
if STAGE == "score":
    for m in TEST_MAPS:
        assert G4C.test_txs4(cfg, m, PRE["n_tx_per_map"]) == TEST_TX[m], f"test transmitters differ on map {m}"
SEEDS, HP = PRE["seeds"], PRE["hp"]
TRAIN = [tuple(x) for x in PRE["stages"][STAGE]["train"]]
print("device", R._STATE["device"], R.torch.cuda.get_device_name(0) if R.torch.cuda.is_available() else "", "| train", TRAIN)
RUN_LOG = {"stage": STAGE, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "notes": []}'''

GEOM = r'''# 4. Geometry cache (training stages: training pool + checkpoint maps; scoring stage: checkpoint maps + test maps)
need = {m: R.pick_tx(cfg, m, 1, "ckpt") for m in CKPT_MAPS}
if STAGE == "score":
    for m in TEST_MAPS: need[m] = TEST_TX[m]
else:
    for m in splits["train"]: need[m] = R.pick_tx(cfg, m, cfg["n_tx_train"], "train")
t0 = time.time()
G.precompute_parallel(cfg, list(need), lambda m: need[m], os.cpu_count() or 1)
pool = R.make_pool(cfg, splits["train"]) if STAGE != "score" else None
ckpt_ctxs = R.make_val_ctxs(cfg, CKPT_MAPS, len(CKPT_MAPS), "ckpt")
print(f"geometry done in {(time.time() - t0) / 60:.1f} min")'''

BASES = r'''# 5. cnn_feat seeds (sha256 vs manifest; never retrained)
man = json.load(open(f"{PRISM}/results_rms/models_manifest.json"))
need_s = sorted({s for _, s in TRAIN}) if STAGE != "score" else SEEDS
CNN, HP_C = {}, {}
for s in need_s:
    p = Path(WDIR) / f"cnn_feat_s{s}.pt"
    assert h(p.read_bytes()) == man[p.name]["sha256"], f"{p.name} is not the manifest file"
    CNN[s], HP_C[s], _ = R.load_model(p, "cnn_feat", cfg)
    for q in CNN[s].parameters(): q.requires_grad_(False)
print("cnn_feat seeds:", list(CNN))'''

TRAINC = r'''# 6. Train this stage's models (26 400 steps each; resumable inside the session); sha256 of every saved file goes to the run log
INFO, SHA = {}, {}
for arm, s in TRAIN:
    p = OUT / "models" / f"{arm}_s{s}.pt"
    if not p.exists():
        R.log(f"training {arm} seed {s}")
        model, info = G3.train(PRE["base_arm"][arm], dict(HP[arm]), cfg, pool, ckpt_ctxs, PRE["steps"], seed=s, cnn=CNN[s],
                               ckpt_every=cfg["ckpt_every"], log_every=2000, max_minutes=PRE["max_minutes"][arm])
        info["arm"] = arm
        G3.save(p, model, HP[arm], info)
        if info["steps_done"] < PRE["steps"]:
            RUN_LOG["notes"].append(f"{arm} seed {s}: stopped at {info['steps_done']} steps (time limit)")
    _, _, INFO[(arm, s)] = G4B.load(p, arm)
    SHA[p.name] = h(p.read_bytes())
    RUN_LOG["weights_sha256"] = SHA
    json.dump(R.jsonable(RUN_LOG), open(OUT / f"run_log_{STAGE}.json", "w"), indent=1)
info_df = pd.DataFrame([{k: v for k, v in i.items() if k != "hist"} for i in INFO.values()])
info_df.to_csv(OUT / f"models_info_{STAGE}.csv", index=False)
json.dump({f"{k[0]}_s{k[1]}": v.get("hist") for k, v in INFO.items()}, open(OUT / f"train_hist_{STAGE}.json", "w"))
print(info_df[[c for c in ["arm", "seed", "params", "steps_done", "train_sec", "base_ckpt_val_rmse", "best_ckpt_val_rmse"] if c in info_df]].to_string(index=False))
RUN_LOG["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
json.dump(R.jsonable(RUN_LOG), open(OUT / f"run_log_{STAGE}.json", "w"), indent=1)
if os.path.islink(OUT / "cache_real"): os.unlink(OUT / "cache_real")
print("outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))'''

LOADS = r'''# 6. Load all 6 models: seed 0 from the weights dataset (frozen sha256), seeds 1-2 from the training notebooks (sha256 in their run logs)
MODELS, SHA = {}, {}
logs = {}
for st in ("train_a", "train_b"):
    f = glob.glob(f"/kaggle/input/**/run_log_{st}.json", recursive=True)
    assert f, f"run_log_{st}.json not found (kernel source missing?)"
    logs.update(json.load(open(f[0]))["weights_sha256"])
for arm in G4C.ARMS:
    for s in SEEDS:
        name = f"{arm}_s{s}.pt"
        if s == 0:
            p = Path(WDIR) / name; want = PRE["seed0_sha256"][name]
        else:
            c = [q for q in glob.glob(f"/kaggle/input/**/results_gnn4c/models/{name}", recursive=True)]
            assert c, f"{name} not found"; p = Path(c[0]); want = logs[name]
        SHA[name] = h(p.read_bytes())
        assert SHA[name] == want, f"{name}: sha256 differs"
        MODELS[(arm, s)], hp_saved, info = G4B.load(p, arm)
        assert {k: hp_saved[k] for k in HP[arm]} == HP[arm], (name, hp_saved)
        RUN_LOG["notes"] += [f"{name}: steps_done {info.get('steps_done')}"] if info.get("steps_done", PRE["steps"]) < PRE["steps"] else []
        print(name, "steps", info.get("steps_done"), "| ckpt RMSE", round(info.get("best_ckpt_val_rmse", float("nan")), 4))
RUN_LOG["weights_sha256"] = SHA'''

CHECKS = r'''# 7. Gates on the checkpoint maps, before any test map is read
chk = []
for (arm, s), m in MODELS.items():
    chk.append(dict(G4C.leak_gate(arm, m, HP[arm], cfg, ckpt_ctxs, CNN[s]), seed=s, gate="hidden_pixel"))
    chk.append(dict(G4C.shuffled_gate(arm, m, HP[arm], cfg, ckpt_ctxs, CNN[s]), seed=s, gate="shuffled_labels"))
    print(chk[-2]); print(chk[-1])
RUN_LOG["checks"] = chk
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log_score.json", "w"), indent=1)
assert all(c["passed"] for c in chk), "a gate failed: the test maps are not scored"
print("ALL GATES PASSED")'''

EVALC = r'''# 8. Score the test maps: 99 maps x 2 never-scored transmitters x 4 layouts x 3 densities x 2 draws, 6 models (resumable)
P = {f"{arm}@{s}": (lambda a, s: lambda c, l: G4B.predict(a, MODELS[(a, s)], HP[a], cfg, c, l, CNN[s]))(arm, s) for arm, s in MODELS}
t0 = time.time()
df = G4.run_eval4(cfg, TEST_MAPS, P, OUT / "confirm4c_eval.jsonl", G4.LAYOUTS, PRE["n_draws"], PRE["label_role"], lambda m: TEST_TX[int(m)])
expect = len(P) * len(TEST_MAPS) * PRE["n_tx_per_map"] * len(G4.LAYOUTS) * len(PRE["alphas"]) * PRE["n_draws"]
assert len(df) == expect, (len(df), expect)
print(f"scoring done in {(time.time() - t0) / 60:.1f} min: {len(df)} rows")
tab = df.groupby(["layout", "arm", "alpha"]).rmse.mean().unstack()
print("\nmean RMSE (dB), test maps:"); print(tab.round(3).to_string()); tab.to_csv(OUT / "confirm4c_rmse_table.csv")
df.groupby(["layout", "arm", "seed", "alpha"]).rmse.mean().unstack().to_csv(OUT / "confirm4c_rmse_by_seed.csv")
df.groupby(["layout", "arm", "alpha"])[["mae", "rmse_los", "rmse_nlos", "rmse_edge10", "bacc_q25", "n_test"]].mean().to_csv(OUT / "confirm4c_secondary.csv")
print("inference s per call:", df.groupby("arm").t_sec.mean().round(3).to_dict())'''

DECIDE = r'''# 9. Families and the frozen rule
C = G4C.run_confirm_families(df, PRE["alphas"], PRE["stat"], "confirmatory")
C.to_csv(OUT / "confirm4c_contrasts.csv", index=False)
print(C[["family", "layout", "A", "B", "alpha", "mean_A", "mean_B", "gain_pct", "ci_lo", "ci_hi", "p_holm", "verdict", "frac_maps_A_better"]].round(3).to_string(index=False))
DEC = G4C.decide(C, PRE["stat"])
print("\nDECISION:", json.dumps(DEC, indent=1))
per_seed = []
for s in SEEDS:
    Cs = G4C.run_confirm_families(df[df.seed == s], PRE["alphas"], dict(PRE["stat"], n_perm=2000, n_boot=500), "per-seed")
    Cs.insert(0, "seed", s); per_seed.append(Cs)
pd.concat(per_seed).to_csv(OUT / "confirm4c_contrasts_by_seed.csv", index=False)
RUN_LOG.update(decision=DEC, finished_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
json.dump(R.jsonable(RUN_LOG), open(OUT / "run_log_score.json", "w"), indent=1)
if os.path.islink(OUT / "cache_real"): os.unlink(OUT / "cache_real")
print("outputs:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))'''


def notebooks():
    import nbformat as nbf
    txt = PREREG.read_text()
    assert (OUTD / "prereg_gnn4c.json.sha256").read_text().strip() == sha(txt.encode())
    pre = json.loads(txt)
    for m, want in pre["module_sha256"].items():
        assert sha((REPO / m).read_bytes()) == want, f"{m} changed after the freeze"
    assert sha((REPO / pre["plan_file"]).read_bytes()) == pre["plan_sha256"], "plan changed after the freeze"
    for stage, slug in SLUG.items():
        title = slug.replace("-", "_")
        body = [CONFIG, GEOM, BASES] + ([TRAINC] if stage != "score" else [LOADS, CHECKS, EVALC, DECIDE])
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(f"# GNN v4c confirmatory run, stage `{stage}`\n\nFrozen plan `PLAN_gnn4c_CONFIRM.md`, record sha256 `{sha(txt.encode())[:16]}`. Generated by `make_gnn4c_confirm.py`."),
                    nbf.v4.new_code_cell(BOOT.replace("__MODS__", repr(MODS))),
                    nbf.v4.new_code_cell(FROZEN.replace("__STAGE__", stage).replace("__PREREG_LITERAL__", repr(txt)).replace("__PREREG_SHA__", sha(txt.encode())))] + \
                   [nbf.v4.new_code_cell(c) for c in body]
        nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        nb.metadata["language_info"] = {"name": "python"}
        nbf.write(nb, REPO / f"{title}.ipynb")
        push = REPO / "kaggle_push" / slug; push.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, push / f"{title}.ipynb")
        (push / "kernel-metadata.json").write_text(json.dumps(dict(
            id=f"{USER}/{slug}", title=title, code_file=f"{title}.ipynb", language="python", kernel_type="notebook",
            is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, keywords=[],
            dataset_sources=["compileartisan/radiomapseer", f"{USER}/prism-gnn4-weights"],
            kernel_sources=[f"{USER}/{SLUG['train_a']}", f"{USER}/{SLUG['train_b']}"] if stage == "score" else [],
            competition_sources=[], model_sources=[], machine_shape="NvidiaTeslaT4"), indent=1))
        print("written", title)


def report():
    import pandas as pd
    C = pd.read_csv(OUTD / "confirm4c_contrasts.csv")
    pd.set_option("display.width", 220)
    print(pd.read_csv(OUTD / "confirm4c_rmse_table.csv").round(3).to_string(index=False))
    print(C[["family", "layout", "alpha", "gain_pct", "ci_lo", "ci_hi", "p_holm", "frac_maps_A_better"]].round(3).to_string(index=False))
    print(json.dumps(json.loads((OUTD / "run_log_score.json").read_text())["decision"], indent=1))


if __name__ == "__main__":
    {"freeze": freeze, "notebooks": notebooks, "report": report}[sys.argv[1]]()

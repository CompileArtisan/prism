"""rmbench_gnn3.py -- GNN v3 (capacity round) on RadioMapSeer (plan: PLAN_gnn3_DEV.md).

Imports rmbench_rms and rmbench_gnn2 (neither is modified; rmbench_gnn2 is frozen by the GNN v2 confirmatory record).
New arms, all refining `cnn_idw` (= cnn_feat + IDW of its label errors), zero-initialised so that each equals its base at step 0:
  rgnn_cnn_l    : the GNN v2 refiner scaled up (width 128, 8 coarse layers).
  rgnn_unet     : hybrid -- the large U-Net refiner (cnn_refine_l's network) whose last-layer features feed a GNN v2 head
                  (label attention to the K nearest labels with line-of-sight edge features, local + coarse message passing).
                  Output = base + U-Net correction + GNN correction.
  cnn_refine_xl : control -- the U-Net refiner with base 40 (about 3 M parameters), i.e. more parameters than rgnn_unet.
Comparators reused from GNN v2: cnn_refine_l (U-Net base 32), rgnn_cnn (dev weights), cnn_feat, cnn_idw.
"""
import math, time
import numpy as np
import rmbench_rms as R
import rmbench_gnn2 as G

torch, nn, TF = R.torch, R.nn, R.TF

GRAPH_KEYS = dict(heads=4, pool=8, fine_r2=4.5, coarse_r2=8.0, k_lab=8, seg_samples=32)
HP3 = {
    "rgnn_cnn_l": dict(GRAPH_KEYS, width=128, n_local=2, n_coarse=8, lr=1e-3, wd=1e-5, batch=2),
    "rgnn_unet": dict(GRAPH_KEYS, width=64, n_local=2, n_coarse=4, ubase=32, depth=4, lr=5e-4, wd=1e-5, batch=2),
    "cnn_refine_xl": dict(base=40, depth=4, lr=5e-4, wd=1e-5, batch=2, k_lab=8),
    "unet_attn": dict(GRAPH_KEYS, width=64, ubase=32, depth=4, lr=5e-4, wd=1e-5, batch=2),     # confirmatory ablation
}
NEW3 = ["rgnn_cnn_l", "rgnn_unet", "cnn_refine_xl"]              # dev-round arms
GRAPH_ARMS = ("rgnn_cnn_l", "rgnn_unet")
LABEL_ARMS = GRAPH_ARMS + ("unet_attn",)                           # arms that need label-edge features
DEV3_FAMILIES = {
    "primary": dict(pairs=[("rgnn_unet", "cnn_refine_l"), ("rgnn_unet", "cnn_refine_xl"),
                           ("rgnn_cnn_l", "cnn_refine_l"), ("rgnn_cnn_l", "cnn_refine_xl")]),
    "context": dict(pairs=[("cnn_refine_xl", "cnn_refine_l"), ("rgnn_cnn_l", "rgnn_cnn"), ("rgnn_unet", "rgnn_cnn"),
                           ("cnn_refine_l", "cnn_feat"), ("rgnn_unet", "cnn_feat")]),
}


def unet_features(m, x):
    """R.CompactUNet.forward without the final 1x1 conv: last decoder features (B, base, H, W)."""
    skips = []
    for i, e in enumerate(m.enc):
        x = e(x)
        if i < len(m.enc) - 1:
            skips.append(x); x = TF.max_pool2d(x, 2)
    for u, d in zip(m.up, m.dec):
        x = u(x); x = d(torch.cat([x, skips.pop()], 1))
    return x


class UNetGNN(nn.Module):
    def __init__(s, ubase=32, depth=4, width=64, heads=4, n_local=2, n_coarse=4, **_):
        super().__init__()
        s.unet = R.CompactUNet(11, base=ubase, depth=depth)
        nn.init.zeros_(s.unet.out.weight); nn.init.zeros_(s.unet.out.bias)
        s.gnn = G.GNN2(cin=10 + ubase, width=width, heads=heads, n_local=n_local, n_coarse=n_coarse)   # head zero-initialised

    def forward(s, P, items, dev):
        f = unet_features(s.unet, G.refine_input(P, items, dev))                  # (B, ubase, H, W)
        corr_u = s.unet.out(f)[:, 0].reshape(P["B"], -1)[P["b_of"], P["pix"]]
        fn = f.permute(0, 2, 3, 1).reshape(P["B"], P["H"] * P["W"], -1)[P["b_of"], P["pix"]]
        P2 = dict(P, x=torch.cat([P["x"], fn], 1))
        return corr_u + s.gnn(P2)


class UNetAttn(nn.Module):
    """Ablation of UNetGNN: the same U-Net and the same two label-attention layers, but NO graph message passing
       (no local edges, no coarse path). Output = base + U-Net correction + attention-head correction."""
    def __init__(s, ubase=32, depth=4, width=64, heads=4, **_):
        super().__init__()
        s.unet = R.CompactUNet(11, base=ubase, depth=depth)
        nn.init.zeros_(s.unet.out.weight); nn.init.zeros_(s.unet.out.bias)
        s.enc = nn.Sequential(nn.Linear(10 + ubase, width), nn.ELU(), nn.Linear(width, width))
        s.lab1 = G.LabelAttention(width, G.N_LABF, heads)
        s.mid = nn.Sequential(nn.Linear(width, width), nn.ELU(), nn.Linear(width, width))
        s.lab2 = G.LabelAttention(width, G.N_LABF, heads)
        s.head = nn.Linear(width, 1)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)

    def forward(s, P, items, dev):
        f = unet_features(s.unet, G.refine_input(P, items, dev))
        corr_u = s.unet.out(f)[:, 0].reshape(P["B"], -1)[P["b_of"], P["pix"]]
        fn = f.permute(0, 2, 3, 1).reshape(P["B"], P["H"] * P["W"], -1)[P["b_of"], P["pix"]]
        h = s.lab1(s.enc(torch.cat([P["x"], fn], 1)), P["labf"])
        h = s.lab2(h + s.mid(h), P["labf"])
        return corr_u + s.head(h).squeeze(-1)


def build(arm, hp):
    if arm == "rgnn_cnn_l":
        return G.GNN2(**{k: hp[k] for k in ("width", "heads", "n_local", "n_coarse")})
    if arm == "rgnn_unet":
        return UNetGNN(**{k: hp[k] for k in ("ubase", "depth", "width", "heads", "n_local", "n_coarse")})
    if arm == "unet_attn":
        return UNetAttn(**{k: hp[k] for k in ("ubase", "depth", "width", "heads")})
    if arm == "cnn_refine_xl":
        m = R.CompactUNet(11, base=int(hp["base"]), depth=int(hp["depth"]))
        nn.init.zeros_(m.out.weight); nn.init.zeros_(m.out.bias)
        return m
    raise ValueError(arm)


def _prep(arm, items, hp, cfg, dev, cnn):
    """G.prepare with the GNN v2 arm whose inputs match: graph arms -> 'rgnn_cnn' (graph + label edges), XL -> 'cnn_refine'."""
    if arm in GRAPH_ARMS:
        return G.prepare("rgnn_cnn", items, hp, cfg, dev, cnn, want_graph=True)
    if arm == "unet_attn":
        return G.prepare("rgnn_cnn", items, hp, cfg, dev, cnn, want_graph=False)     # label edges, no graph
    return G.prepare("cnn_refine", items, hp, cfg, dev, cnn, want_graph=False)


def forward(arm, model, P, items, dev):
    if arm == "rgnn_cnn_l":
        return P["base"] + model(P)
    if arm in ("rgnn_unet", "unet_attn"):
        return P["base"] + model(P, items, dev)
    o = model(G.refine_input(P, items, dev))[:, 0]
    return P["base"] + o.reshape(P["B"], -1)[P["b_of"], P["pix"]]


def predict(arm, model, hp, cfg, ctx, lab, cnn):
    dev = R._STATE["device"]
    model.eval()
    it = G.make_item("rgnn_cnn", cfg, ctx, lab, with_target=False)
    with torch.no_grad():
        P = _prep(arm, [it], hp, cfg, dev, cnn)
        v = forward(arm, model, P, [it], dev)
    res = np.zeros(ctx.H * ctx.W, np.float32)
    res[P["pix"].cpu().numpy()] = (v * cfg["res_scale"]).cpu().numpy()
    yhat = np.zeros(ctx.H * ctx.W, np.float32)
    o = ctx.out.ravel()
    yhat[o] = R.trend_map(ctx, lab).ravel()[o] + res[o]
    return yhat


def ckpt_score(arm, model, hp, cfg, ctxs, cnn):
    v = []
    for ctx in ctxs:
        for ai, a in enumerate(cfg["alphas"]):
            lab = R.make_lab(ctx, a, R.label_draw_rng(cfg, ctx.m, ctx.t, ai, 0, "ckpt"), "random", min_labels=cfg["min_labels"])
            v.append(R.compute_metrics(ctx, lab, predict(arm, model, hp, cfg, ctx, lab, cnn))["rmse"])
    return float(np.mean(v))


def train(arm, hp, cfg, pool, ckpt_ctxs, steps, seed=0, cnn=None, ckpt_every=500, n_threads=2, log_every=500, max_minutes=None):
    """Same recipe as G.train (AdamW, 5% warm-up + cosine, clip 1.0, loss on outdoor non-label pixels, best checkpoint)."""
    dev = R._STATE["device"]
    torch.manual_seed(seed); np.random.seed(seed % (2**31))
    model = build(arm, hp).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["wd"])
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    B = int(hp["batch"])

    def make(rng):
        its = []
        for _ in range(B):
            m, t = pool[int(rng.integers(len(pool)))]
            ctx = R.get_ctx_ts(m, t)
            lab = R.make_lab(ctx, R.alpha_train(rng, cfg), rng, "random", min_labels=cfg["min_labels"])
            its.append(G.make_item("rgnn_cnn", cfg, ctx, lab))
        return its

    pf = R.Prefetch(make, n_threads, seed)
    t0, hist = time.time(), []
    v0 = ckpt_score(arm, model, hp, cfg, ckpt_ctxs, cnn)
    hist.append((0, float("nan"), v0)); R.log(f"  {arm} step 0 (base only) val_rmse {v0:.3f} dB")
    best, best_state, step = v0, {k: x.detach().clone() for k, x in model.state_dict().items()}, 0
    try:
        for step in range(1, steps + 1):
            model.train()
            items = pf.get()
            P = _prep(arm, items, hp, cfg, dev, cnn)
            out = forward(arm, model, P, items, dev)
            lm = P["lossm"]
            loss = ((out - P["target"]) ** 2)[lm].mean() if lm.any() else out.sum() * 0.0
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if step % log_every == 0:
                mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                R.log(f"  {arm} step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s, peak {mem:.1f} GiB)")
            if step % ckpt_every == 0 or step == steps:
                v = ckpt_score(arm, model, hp, cfg, ckpt_ctxs, cnn)
                hist.append((step, float(loss.item()), v))
                R.log(f"  {arm} step {step}/{steps} val_rmse {v:.3f} dB (best {min(best, v):.3f})")
                if v < best:
                    best, best_state = v, {k: x.detach().clone() for k, x in model.state_dict().items()}
            if max_minutes and (time.time() - t0) / 60 > max_minutes:
                R.log(f"  {arm}: stopping at step {step}, time limit {max_minutes} min reached")
                break
    finally:
        pf.close()
    model.load_state_dict(best_state); model.eval()
    return model, dict(arm=arm, seed=seed, hp=hp, steps_done=step, steps=steps, params=G.n_params(model),
                       train_sec=time.time() - t0, best_ckpt_val_rmse=float(best), base_ckpt_val_rmse=v0, hist=hist)


def save(path, model, hp, info):
    G.save(path, model, hp, info)


def load(path, arm):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build(arm, ck["hp"]); m.load_state_dict(ck["state"])
    return m.to(R._STATE["device"]).eval(), ck["hp"], ck["info"]


def decide_dev(C, st=None):
    """PLAN_gnn3_DEV.md section 4: an arm passes iff it wins (gain>=2%, ci_lo>0, p_holm<0.05) against BOTH CNN refiners at
       >=2 of 3 densities and is never significantly worse than either."""
    a_ = (st or G.STAT2)["alpha"]
    win = lambda r: (r.p_holm < a_) & (r.gain_pct >= 2.0) & (r.ci_lo > 0)
    worse = lambda r: (r.p_holm < a_) & (r.ci_hi < 0)
    out = {}
    P = C[C.family == "primary"]
    for A in ("rgnn_unet", "rgnn_cnn_l"):
        per = {}
        for B in ("cnn_refine_l", "cnn_refine_xl"):
            r = P[(P.A == A) & (P.B == B)]
            per[B] = dict(n_win=int(win(r).sum()), n_worse=int(worse(r).sum()), n_dens=len(r))
        out[A] = dict(pass_=bool(all(v["n_dens"] == 3 and v["n_win"] >= 2 and v["n_worse"] == 0 for v in per.values())), per=per)
    return out


# =====================================================================================
# Confirmatory run (PLAN_gnn3_CONFIRM.md)
# =====================================================================================
CONFIRM3_FAMILIES = {
    "primary": dict(pairs=[("rgnn_unet", "cnn_refine_l"), ("rgnn_unet", "cnn_refine_xl")]),
    "ablation": dict(pairs=[("rgnn_unet", "unet_attn")]),
    "context": dict(pairs=[("cnn_refine_xl", "cnn_refine_l"), ("unet_attn", "cnn_refine_l"), ("rgnn_unet", "cnn_feat")]),
}


def test_txs3(cfg, m, n=2):
    """n transmitters per test map (role gnn3test) never scored on that map before: not the study's 4, not GNN v2's 2."""
    used = set(R.pick_tx(cfg, m, cfg["n_tx_test"], "test")) | set(G.test_txs(cfg, m, 2))
    out = []
    for t in R.pick_tx(cfg, m, n + len(used) + 4, "gnn3test"):
        if t not in used and (R._STATE["data"] is None or R._STATE["data"].exists(m, t, cfg["sim"])):
            out.append(t)
        if len(out) == n:
            break
    return out


def hidden_pixel_check3(arm, model, hp, cfg, ctxs, cnn, shift=50.0, atol=1e-4):
    worst = 0.0
    for ctx in ctxs:
        for ai, a in enumerate(cfg["alphas"]):
            lab = R.make_lab(ctx, a, R.label_draw_rng(cfg, ctx.m, ctx.t, ai, 0, "hidden_check"), "random", min_labels=cfg["min_labels"])
            y0 = predict(arm, model, hp, cfg, ctx, lab, cnn)
            keep = ctx.y
            yy = ctx.y.copy().ravel(); msk = np.ones(yy.size, bool); msk[lab.idx] = False; yy[msk] += shift
            ctx.y = yy.reshape(keep.shape)
            try:
                y1 = predict(arm, model, hp, cfg, ctx, lab, cnn)
            finally:
                ctx.y = keep
            worst = max(worst, float(np.abs(y1 - y0).max()))
    return dict(arm=arm, max_abs_change_db=worst, passed=bool(worst <= atol))


def shuffled_label_check3(arm, model, hp, cfg, ctxs, cnn):
    real, shuf = [], []
    for ctx in ctxs:
        for ai, a in enumerate(cfg["alphas"]):
            lab = R.make_lab(ctx, a, R.label_draw_rng(cfg, ctx.m, ctx.t, ai, 0, "shuffle_check"), "random", min_labels=cfg["min_labels"])
            real.append(R.compute_metrics(ctx, lab, predict(arm, model, hp, cfg, ctx, lab, cnn))["rmse"])
            labs = R.make_lab(ctx, a, R.label_draw_rng(cfg, ctx.m, ctx.t, ai, 0, "shuffle_check"), "random", label_mode="shuffle",
                              min_labels=cfg["min_labels"])
            shuf.append(R.compute_metrics(ctx, labs, predict(arm, model, hp, cfg, ctx, labs, cnn))["rmse"])
    return dict(arm=arm, rmse_real=float(np.mean(real)), rmse_shuffled=float(np.mean(shuf)), passed=bool(np.mean(shuf) > np.mean(real)))


def merge_stages(dfs, key_check_arm="cnn_feat", atol=1e-5):
    """Union of the stage files. The shared arm (cnn_feat, fixed weights) must agree row by row across stages; then one copy is kept."""
    import pandas as pd
    keys = ["name", "map", "tx", "alpha", "draw"]
    chk = [d[d.arm == key_check_arm].set_index(keys).rmse for d in dfs]
    for c in chk[1:]:
        j = chk[0].to_frame("a").join(c.to_frame("b"), how="inner")
        assert len(j) == len(chk[0]) and np.allclose(j.a, j.b, atol=atol), "stages are not paired (shared arm differs)"
    return pd.concat(dfs).drop_duplicates(subset=keys, keep="first").reset_index(drop=True)


def decide_confirm3(C, st=None):
    a_ = (st or R.STAT)["alpha"]
    win = lambda r: (r.p_holm < a_) & (r.gain_pct >= 2.0) & (r.ci_lo > 0)
    worse = lambda r: (r.p_holm < a_) & (r.ci_hi < 0)
    out = {}
    P = C[C.family == "primary"]
    if len(P):
        per = {}
        for B in ("cnn_refine_l", "cnn_refine_xl"):
            r = P[P.B == B]
            per[B] = dict(n_win=int(win(r).sum()), n_worse=int(worse(r).sum()), n_dens=len(r))
        out["primary"] = dict(POSITIVE=bool(len(per) == 2 and all(v["n_dens"] == 3 and v["n_win"] >= 2 and v["n_worse"] == 0
                                                                    for v in per.values())), per=per)
    A = C[C.family == "ablation"]
    if len(A):
        out["ablation"] = dict(graph_adds=bool(win(A).sum() >= 2 and worse(A).sum() == 0), n_win=int(win(A).sum()),
                               n_worse=int(worse(A).sum()), n_dens=len(A))
    return out

"""rmbench_gnn2.py -- exploratory follow-up to the RadioMapSeer study (plan: PLAN_gnn2_DEV.md).

Imports rmbench_rms (never modifies it) and adds:
  rgnn_full  : residual GNN on the rk_side base. Whole-map graph (no tiles), local obstruction-aware edges,
               label attention from every pixel to its K nearest labels (any distance, obstruction-aware edge
               features), and a coarse message-passing path over 8x8-pixel cells.
  rgnn_cnn   : the same GNN refining `cnn_idw`.
  cnn_refine : control for rgnn_cnn -- a small U-Net with the same inputs and the same base.
  cnn_idw    : training-free control -- cnn_feat + IDW of cnn_feat's errors at the labels.
Units: everything inside the networks is a residual from the per-map trend divided by cfg["res_scale"].
"""
import json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import rmbench_rms as R

torch, nn, TF = R.torch, R.nn, R.TF
from torch.utils.checkpoint import checkpoint as _ckpt

NEW_ARMS = ["rgnn_full", "rgnn_cnn", "cnn_refine"]
REFINERS = ("cnn_refine", "cnn_refine_l")          # learned CNN controls (small / large)
CNN_BASED = ("rgnn_cnn", "cnn_refine", "cnn_refine_l", "cnn_idw")
GNN_HP = dict(width=64, heads=4, n_local=2, n_coarse=4, pool=8, fine_r2=4.5, coarse_r2=8.0, k_lab=8, seg_samples=32,
              lr=1e-3, wd=1e-5, batch=2)
REFINE_HP = dict(base=8, depth=4, lr=5e-4, wd=1e-5, batch=2, k_lab=8)     # k_lab: K of the cnn_idw base
REFINE_L_HP = dict(REFINE_HP, base=32)              # confirmatory large control (about 1.9 M parameters)
N_LABF = 14          # label-edge feature size (see prepare)
QUESTIONS = {
    "Q1_fix": dict(pairs=[("rgnn_full", "rgnn_xmap")]),
    "Q2_vs_cnn": dict(pairs=[("rgnn_full", "cnn_feat")], ni_margin=5.0),
    "Q3_refine": dict(pairs=[("rgnn_cnn", "cnn_feat"), ("rgnn_cnn", "cnn_idw"), ("rgnn_cnn", "cnn_refine")]),
    "context": dict(pairs=[("cnn_idw", "cnn_feat"), ("cnn_refine", "cnn_feat"), ("cnn_feat", "rk_side"),
                           ("rgnn_xmap", "rk_side"), ("rgnn_full", "rk_side")]),
}
STAT2 = dict(R.STAT, n_perm=20000, n_boot=10000)


def default_hp(arm):
    if arm == "cnn_refine_l":
        return dict(REFINE_L_HP)
    return dict(REFINE_HP) if arm == "cnn_refine" else dict(GNN_HP)


# =====================================================================================
# CPU side: one (map, tx, label draw) -> arrays
# =====================================================================================
def rk_parts(ctx, lab, hp):
    """rk_side split into its ridge mean and the full rk_side residual at every outdoor pixel.
       Same maths as R.rk_side_residual (ridge on the 6 features + IDW of what the ridge leaves)."""
    q = np.flatnonzero(ctx.out.ravel())
    if lab.n < 3:
        z = np.zeros(len(q))
        return q, z, z
    Fl = ctx.F.reshape(6, -1)
    Xl = Fl[:, lab.idx].T.astype(np.float64)
    Xq = Fl[:, q].T.astype(np.float64)
    w, b = R.ridge_fit(Xl, lab.rlab, hp["ridge"])
    ml, mq = Xl @ w + b, Xq @ w + b
    full = mq + R.idw_predict(R.coords_of(lab.idx, ctx.W), lab.rlab - ml, R.coords_of(q, ctx.W), hp["p"], hp["K"])
    return q, mq, full


def make_item(arm, cfg, ctx, lab, with_target=True):
    sc, H, W = cfg["res_scale"], ctx.H, ctx.W
    sparse = np.zeros(H * W, np.float32); mask = np.zeros(H * W, np.float32)
    sparse[lab.idx] = (lab.rlab / sc).astype(np.float32); mask[lab.idx] = 1.0
    it = dict(bld=ctx.bld, los=ctx.los, F=ctx.F, txy=ctx.txy, sparse=sparse.reshape(H, W), mask=mask.reshape(H, W),
              lab_idx=lab.idx.astype(np.int64), rlab=(lab.rlab / sc).astype(np.float32))
    if with_target:
        it["target"] = ((ctx.y - R.trend_map(ctx, lab)) / sc).astype(np.float32)
        it["lossm"] = ctx.out & (it["mask"] == 0)
    if arm == "rgnn_full":
        q, mq, full = rk_parts(ctx, lab, cfg["classical_hp"]["rk_side"])
        pre = np.zeros(H * W, np.float32); base = np.zeros(H * W, np.float32)
        pre[q] = mq / sc; base[q] = full / sc
        it["pre"], it["base"] = pre.reshape(H, W), base.reshape(H, W)
    return it


# =====================================================================================
# GPU side: batch -> graph tensors
# =====================================================================================
def cnn_input(items, dev):
    """Same channels as rmbench_rms.collate / predict_learned for cnn_feat: bld, tx one-hot, sparse, mask, 6 features."""
    B, (H, W) = len(items), items[0]["bld"].shape
    x = torch.zeros(B, 4 + 6, H, W, device=dev)
    for i, it in enumerate(items):
        x[i, 0] = torch.from_numpy(it["bld"].astype(np.float32)).to(dev)
        x[i, 1, it["txy"][0], it["txy"][1]] = 1.0
        x[i, 2] = torch.from_numpy(it["sparse"]).to(dev)
        x[i, 3] = torch.from_numpy(it["mask"]).to(dev)
        x[i, 4:] = torch.from_numpy(np.ascontiguousarray(it["F"])).to(dev)
    return x


def knn(qc, lc, K, chunk=8192):
    ds, ix = [], []
    for s in range(0, len(qc), chunk):
        d, i = torch.cdist(qc[s:s + chunk], lc).topk(K, dim=1, largest=False)
        ds.append(d); ix.append(i)
    return torch.cat(ds), torch.cat(ix)


def idw_from_knn(d, v, p):
    """Matches R.idw_predict: w = 1 / max(d, 1e-3)^p over the K nearest labels."""
    w = 1.0 / d.clamp_min(1e-3) ** p
    return (w * v).sum(1) / w.sum(1)


def segment_block(bldb, p0, p1, S):
    """Fraction of S samples on the segment p0 -> p1 (px coords) that hit a building, per (node, label)."""
    H, W = bldb.shape
    t = (torch.arange(S, device=p0.device, dtype=torch.float32) + 0.5) / S
    out = torch.empty(p0.shape[:2], device=p0.device)
    for s in range(0, p0.shape[0], 8192):
        a, b = p0[s:s + 8192], p1[s:s + 8192]
        pts = a[:, :, None, :] + t[None, None, :, None] * (b - a)[:, :, None, :]
        iy = pts[..., 0].round().long().clamp(0, H - 1); ix = pts[..., 1].round().long().clamp(0, W - 1)
        out[s:s + 8192] = bldb[iy, ix].float().mean(-1)
    return out


@torch.no_grad()
def cnn_raw(cnn, items, dev):
    cnn.eval()
    return cnn(cnn_input(items, dev))[:, 0]                      # (B,H,W), residual / sc


@torch.no_grad()
def prepare(arm, items, hp, cfg, dev, cnn=None, want_graph=True):
    """Nodes = outdoor pixels of every map in the batch (order = R.build_graph node_flat).
       Returns node inputs, base, label-edge features, fine + coarse graphs and (if present) targets."""
    B, (H, W) = len(items), items[0]["bld"].shape
    T = lambda k, dt=None: torch.from_numpy(np.stack([it[k] for it in items])).to(dev) if dt is None else \
        torch.from_numpy(np.stack([it[k] for it in items]).astype(dt)).to(dev)
    bld = T("bld"); los = T("los")
    p_idw = cfg["classical_hp"]["rk_side"]["p"]
    raw = cnn_raw(cnn, items, dev) if arm in CNN_BASED else None
    if want_graph:
        g = R.build_graph(bld, los, hp["fine_r2"], same_los=False)
        nf = g["node_flat"]
    else:
        g = None
        nf = (~bld).reshape(-1).nonzero().squeeze(1)
    b_of, pix = nf // (H * W), nf % (H * W)
    N, K = len(nf), int(hp["k_lab"])
    Fall = T("F", np.float32).permute(0, 2, 3, 1).reshape(B, H * W, 6)
    sparse = T("sparse").reshape(B, -1); mask = T("mask").reshape(B, -1)
    base = torch.zeros(N, device=dev); pre = torch.zeros(N, device=dev)
    labf = torch.zeros(N, K, N_LABF, device=dev)
    starts = torch.searchsorted(b_of, torch.arange(B + 1, device=dev))
    for b, it in enumerate(items):
        s0, s1 = int(starts[b]), int(starts[b + 1])
        pb = pix[s0:s1]
        qc = torch.stack([pb // W, pb % W], 1).float()
        li = torch.from_numpy(it["lab_idx"]).to(dev)
        rl = torch.from_numpy(it["rlab"]).to(dev)
        lc = torch.stack([li // W, li % W], 1).float()
        Ke = min(K, len(li))
        d, ii = knn(qc, lc, Ke)
        if Ke < K:                                                 # pad by repeating the farthest label
            d = torch.cat([d, d[:, -1:].expand(-1, K - Ke)], 1); ii = torch.cat([ii, ii[:, -1:].expand(-1, K - Ke)], 1)
        if arm in CNN_BASED:
            rb = raw[b].reshape(-1)
            err = rl - rb[li]                                      # cnn_feat's error at each label
            pre[s0:s1] = rb[pb]
            base[s0:s1] = rb[pb] + idw_from_knn(d, err[ii], p_idw)  # = cnn_idw
        else:
            prb = torch.from_numpy(it["pre"]).to(dev).reshape(-1)
            err = rl - prb[li]                                     # what the ridge mean leaves at each label
            pre[s0:s1] = prb[pb]
            base[s0:s1] = torch.from_numpy(it["base"]).to(dev).reshape(-1)[pb]
        if arm in REFINERS or arm == "cnn_idw":
            continue
        lp = lc[ii]                                                # (n,K,2)
        off = lp - qc[:, None, :]
        frac = segment_block(bld[b], qc[:, None, :].expand_as(lp), lp, int(hp["seg_samples"]))
        Fn = Fall[b, pb]                                           # (n,6)
        Fl = Fall[b, li][ii]                                       # (n,K,6)
        labf[s0:s1] = torch.cat([rl[ii][..., None], err[ii][..., None], off / 64.0, d[..., None] / 64.0,
                                 (torch.log1p(d) / math.log(256.0))[..., None], (frac == 0).float()[..., None],
                                 frac[..., None], Fl - Fn[:, None, :]], -1)
    x = torch.cat([sparse[b_of, pix][:, None], mask[b_of, pix][:, None], Fall[b_of, pix], base[:, None], pre[:, None]], 1)
    P = dict(x=x, base=base, pre=pre, labf=labf, b_of=b_of, pix=pix, B=B, H=H, W=W)
    if g is not None:
        P.update(ei=g["ei"], ea=g["ea"])
        Pc = int(hp["pool"]); Hc, Wc = H // Pc, W // Pc
        cell = b_of * (Hc * Wc) + (pix // W) // Pc * Wc + (pix % W) // Pc
        occ = torch.zeros(B * Hc * Wc, dtype=torch.bool, device=dev); occ[cell] = True
        occ = occ.view(B, Hc, Wc)
        gc = R.build_graph(~occ, torch.ones_like(occ), hp["coarse_r2"], same_los=False)
        cid = torch.full((B * Hc * Wc,), -1, dtype=torch.long, device=dev)
        cid[gc["node_flat"]] = torch.arange(gc["n_nodes"], device=dev)
        P.update(node2c=cid[cell], n_c=gc["n_nodes"], ei_c=gc["ei"], ea_c=gc["ea"])
    if "target" in items[0]:
        P["target"] = T("target").reshape(B, -1)[b_of, pix]
        P["lossm"] = T("lossm").reshape(B, -1)[b_of, pix]
    return P


def node_maps(P, v):
    """Scatter a per-node vector to (B,H,W) maps (0 at buildings)."""
    out = torch.zeros(P["B"], P["H"] * P["W"], device=v.device)
    out[P["b_of"], P["pix"]] = v
    return out.view(P["B"], P["H"], P["W"])


# =====================================================================================
# Networks
# =====================================================================================
class Block(nn.Module):
    """GATv2 (from rmbench_rms) + residual + LayerNorm."""
    def __init__(s, w, heads):
        super().__init__()
        s.g = R.GATv2(w, w // heads, heads, edge_dim=1)
        s.n = nn.LayerNorm(w)

    def forward(s, h, ei, ea):
        return s.n(h + TF.elu(s.g(h, ei, ea)))


class LabelAttention(nn.Module):
    """Each node attends over its K nearest labels; messages are built from the label-edge features only."""
    def __init__(s, w, e_dim, heads):
        super().__init__()
        s.h = heads
        s.msg = nn.Sequential(nn.Linear(e_dim, w), nn.ELU(), nn.Linear(w, w))
        s.q, s.k, s.v, s.o = nn.Linear(w, w), nn.Linear(w, w), nn.Linear(w, w), nn.Linear(w, w)
        s.n = nn.LayerNorm(w)

    def forward(s, h, lf):
        N, K, _ = lf.shape
        w = h.shape[1]; hd = w // s.h
        m = s.msg(lf)
        q = s.q(h).view(N, 1, s.h, hd)
        k = s.k(m).view(N, K, s.h, hd); v = s.v(m).view(N, K, s.h, hd)
        a = ((q * k).sum(-1) / math.sqrt(hd)).softmax(1)
        o = (a.unsqueeze(-1) * v).sum(1).reshape(N, w)
        return s.n(h + s.o(o))


class GNN2(nn.Module):
    def __init__(s, cin=10, e_dim=N_LABF, width=64, heads=4, n_local=2, n_coarse=4, **_):
        super().__init__()
        w = width
        s.enc = nn.Sequential(nn.Linear(cin, w), nn.ELU(), nn.Linear(w, w))
        s.lab1 = LabelAttention(w, e_dim, heads)
        s.fine1 = nn.ModuleList([Block(w, heads) for _ in range(max(1, n_local // 2))])
        s.down = nn.Linear(w, w)
        s.coarse = nn.ModuleList([Block(w, heads) for _ in range(n_coarse)])
        s.up = nn.Linear(w, w)
        s.lab2 = LabelAttention(w, e_dim, heads)
        s.fine2 = nn.ModuleList([Block(w, heads) for _ in range(max(1, n_local - n_local // 2))])
        s.head = nn.Linear(w, 1)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)

    def _run(s, blk, h, ei, ea):
        if s.training and torch.is_grad_enabled():
            return _ckpt(blk, h, ei, ea, use_reentrant=False)
        return blk(h, ei, ea)

    def forward(s, P):
        h = s.enc(P["x"])
        h = s.lab1(h, P["labf"])
        for b in s.fine1:
            h = s._run(b, h, P["ei"], P["ea"])
        c = P["node2c"]
        hc = torch.zeros(P["n_c"], h.shape[1], device=h.device).index_add_(0, c, s.down(h))
        cnt = torch.zeros(P["n_c"], device=h.device).index_add_(0, c, torch.ones_like(c, dtype=torch.float32))
        hc = hc / cnt.clamp_min(1.0)[:, None]
        for b in s.coarse:
            hc = b(hc, P["ei_c"], P["ea_c"])
        h = h + s.up(hc)[c]
        h = s.lab2(h, P["labf"])
        for b in s.fine2:
            h = s._run(b, h, P["ei"], P["ea"])
        return s.head(h).squeeze(-1)


def build_model(arm, hp):
    if arm in REFINERS:
        m = R.CompactUNet(11, base=int(hp["base"]), depth=int(hp["depth"]))
        nn.init.zeros_(m.out.weight); nn.init.zeros_(m.out.bias)
        return m
    return GNN2(**hp)


def refine_input(P, items, dev):
    """cnn_refine input (B,11,H,W): bld, sparse, mask, 6 features, base (cnn_idw), pre (cnn_feat raw)."""
    B, H, W = P["B"], P["H"], P["W"]
    x = torch.zeros(B, 11, H, W, device=dev)
    x[:, 0] = torch.from_numpy(np.stack([it["bld"] for it in items]).astype(np.float32)).to(dev)
    x[:, 1] = torch.from_numpy(np.stack([it["sparse"] for it in items])).to(dev)
    x[:, 2] = torch.from_numpy(np.stack([it["mask"] for it in items])).to(dev)
    x[:, 3:9] = torch.from_numpy(np.stack([it["F"] for it in items]).astype(np.float32)).to(dev)
    x[:, 9] = node_maps(P, P["base"]); x[:, 10] = node_maps(P, P["pre"])
    return x


def forward_nodes(arm, model, P, items, dev):
    """Prediction (residual / sc) at every node = base + learned correction."""
    if arm == "cnn_idw":
        return P["base"]
    if arm in REFINERS:
        o = model(refine_input(P, items, dev))[:, 0]
        return P["base"] + o.reshape(P["B"], -1)[P["b_of"], P["pix"]]
    return P["base"] + model(P)


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# =====================================================================================
# Prediction, training
# =====================================================================================
def predict(arm, model, hp, cfg, ctx, lab, cnn=None):
    """Full-map prediction in dB (trend + residual), like R.predict_learned."""
    dev = R._STATE["device"]
    if model is not None:
        model.eval()
    it = make_item(arm, cfg, ctx, lab, with_target=False)
    with torch.no_grad():
        P = prepare(arm, [it], hp, cfg, dev, cnn, want_graph=arm in ("rgnn_full", "rgnn_cnn"))
        v = forward_nodes(arm, model, P, [it], dev)
    res = np.zeros(ctx.H * ctx.W, np.float32)
    res[P["pix"].cpu().numpy()] = (v * cfg["res_scale"]).cpu().numpy()
    yhat = np.zeros(ctx.H * ctx.W, np.float32)
    o = ctx.out.ravel()
    yhat[o] = R.trend_map(ctx, lab).ravel()[o] + res[o]
    return yhat


def ckpt_score(arm, model, hp, cfg, ctxs, cnn=None):
    v = []
    for ctx in ctxs:
        for ai, a in enumerate(cfg["alphas"]):
            lab = R.make_lab(ctx, a, R.label_draw_rng(cfg, ctx.m, ctx.t, ai, 0, "ckpt"), "random", min_labels=cfg["min_labels"])
            v.append(R.compute_metrics(ctx, lab, predict(arm, model, hp, cfg, ctx, lab, cnn))["rmse"])
    return float(np.mean(v))


def train(arm, hp, cfg, pool, ckpt_ctxs, steps, seed=0, cnn=None, ckpt_every=500, n_threads=2, log_every=100,
          max_minutes=None):
    """Across-map training, like R.train_model (AdamW, 5% warm-up + cosine, clip 1.0, loss on outdoor non-label pixels,
       best checkpoint on ckpt_ctxs). Returns (model, info)."""
    dev = R._STATE["device"]
    torch.manual_seed(seed); np.random.seed(seed % (2**31))
    model = build_model(arm, hp).to(dev)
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
            its.append(make_item(arm, cfg, ctx, lab))
        return its

    pf = R.Prefetch(make, n_threads, seed)
    best, best_state, hist, t0 = np.inf, None, [], time.time()
    v0 = ckpt_score(arm, model, hp, cfg, ckpt_ctxs, cnn)            # = the base (zero-initialised head)
    hist.append((0, float("nan"), v0)); R.log(f"  {arm} step 0 (base only) val_rmse {v0:.3f} dB")
    best, best_state = v0, {k: x.detach().clone() for k, x in model.state_dict().items()}
    step = 0
    try:
        for step in range(1, steps + 1):
            model.train()
            items = pf.get()
            P = prepare(arm, items, hp, cfg, dev, cnn, want_graph=arm not in REFINERS)
            out = forward_nodes(arm, model, P, items, dev)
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
    return model, dict(arm=arm, seed=seed, hp=hp, steps_done=step, steps=steps, params=n_params(model),
                       train_sec=time.time() - t0, best_ckpt_val_rmse=float(best), base_ckpt_val_rmse=v0, hist=hist)


def save(path, model, hp, info):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), hp=hp, info=R.jsonable(info)), path)


def load(path, arm):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(arm, ck["hp"]); m.load_state_dict(ck["state"])
    return m.to(R._STATE["device"]).eval(), ck["hp"], ck["info"]


# =====================================================================================
# Parallel geometry cache (R.precompute_geometry is serial). One task = one map, so no two
# processes write the same per-map file.
# =====================================================================================
def _geo_task(arg):
    m, txs = arg
    for t in txs:
        R.get_ctx(m, t, with_y=False)
    R._STATE["lru"].clear()
    return len(txs)


def precompute_parallel(cfg, maps, txs_fn, n_jobs):
    tasks = [(m, list(txs_fn(m))) for m in maps]
    t0, n = time.time(), 0
    if n_jobs <= 1:
        for a in tasks:
            n += _geo_task(a)
        return n
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context("spawn"), initializer=R._init_worker, initargs=(cfg,)) as ex:
        for i, k in enumerate(ex.map(_geo_task, tasks, chunksize=4)):
            n += k
            if (i + 1) % 100 == 0:
                R.log(f"geometry {i + 1}/{len(tasks)} maps ({time.time() - t0:.0f}s)")
    return n


# =====================================================================================
# Evaluation set, executor, contrasts
# =====================================================================================
def eval_tx(cfg, m, sim=None):
    """One transmitter per map with role gnn2eval, different from the study's tuneval and ckpt transmitters."""
    used = set(R.pick_tx(cfg, m, 1, "tuneval") + R.pick_tx(cfg, m, 1, "ckpt"))
    for t in R.pick_tx(cfg, m, 8, "gnn2eval"):
        if t not in used and R._STATE["data"].exists(m, t, sim or cfg["sim"]):
            return t
    return None


def split_name(name):
    """'rgnn_cnn@1' -> ('rgnn_cnn', 1); 'rk_side' -> ('rk_side', -1)."""
    a, _, sd = name.partition("@")
    return a, (int(sd) if sd else -1)


def run_eval(cfg, maps, predictors, out_path, n_draws=2, role="gnn2eval", tx_fn=None):
    """predictors: {name: fn(ctx, lab) -> yhat dB}; name = arm or 'arm@seed'. tx_fn(m) -> transmitters
       (default: the dev-run eval transmitter). Resumable per (map, tx, name)."""
    tx_fn = tx_fn or (lambda m: [t for t in [eval_tx(cfg, m)] if t is not None])
    done = R.read_jsonl(out_path)
    have = set()
    if len(done):
        nm = done["name"] if "name" in done else done["arm"]
        have = set(zip(done["map"].astype(int), done["tx"].astype(int), nm))
    t0 = time.time()
    for i, m in enumerate(maps):
        for t in tx_fn(m):
            names = [n for n in predictors if (int(m), int(t), n) not in have]
            if not names:
                continue
            ctx = R.get_ctx(m, t)
            rows = []
            for ai, alpha in enumerate(cfg["alphas"]):
                for d in range(n_draws):
                    lab = R.make_lab(ctx, alpha, R.label_draw_rng(cfg, m, t, ai, d, role), "random", min_labels=cfg["min_labels"])
                    for n in names:
                        t1 = time.time()
                        yhat = predictors[n](ctx, lab)
                        a, sd = split_name(n)
                        rows.append(dict(arm=a, seed=sd, name=n, map=int(m), tx=int(t), alpha=alpha, draw=d, n_lab=lab.n,
                                         t_sec=time.time() - t1, **R.compute_metrics(ctx, lab, yhat)))
            ctx.tg_cache.clear()
            R.append_jsonl(out_path, rows)
        if (i + 1) % 10 == 0:
            R.log(f"  eval: {i + 1}/{len(maps)} maps ({time.time() - t0:.0f}s)")
    return R.read_jsonl(out_path)


def contrasts(df, alphas, st=STAT2):
    return R.run_families(df, alphas, "rmse", QUESTIONS, st, "rel", "exploratory")


def decide(C, st=STAT2):
    """Apply the decision rules of PLAN_gnn2_DEV.md section 4."""
    a_ = st["alpha"]
    win = lambda r: (r.p_holm < a_) & (r.gain_pct >= 2.0) & (r.ci_lo > 0)
    worse = lambda r: (r.p_holm < a_) & (r.ci_hi < 0)
    sel = lambda A, B: C[(C.A == A) & (C.B == B)]
    out = {}
    r = sel("rgnn_full", "rgnn_xmap")
    out["Q1_fix"] = dict(pass_=bool(((r.p_holm < a_) & (r.gain_pct >= 5.0) & (r.ci_lo > 0)).sum() >= 2), n_dens=len(r))
    r = sel("rgnn_full", "cnn_feat")
    out["Q2_vs_cnn"] = dict(noninferior=bool((r.ci_lo > -5.0).sum() >= 2), beats=bool(win(r).sum() >= 2 and worse(r).sum() == 0),
                            n_dens=len(r))
    per = {}
    for B in ("cnn_feat", "cnn_idw", "cnn_refine"):
        r = sel("rgnn_cnn", B)
        per[B] = dict(n_win=int(win(r).sum()), n_worse=int(worse(r).sum()), n_dens=len(r))
    out["Q3_refine"] = dict(pass_=bool(all(v["n_win"] >= 2 and v["n_worse"] == 0 for v in per.values())), per=per)
    return out


# =====================================================================================
# Confirmatory run (PLAN_gnn2_CONFIRM.md): test transmitters, checks, families, decision
# =====================================================================================
CONFIRM_FAMILIES = {
    "primary": dict(pairs=[("rgnn_cnn", "cnn_feat"), ("rgnn_cnn", "cnn_idw"), ("rgnn_cnn", "cnn_refine"), ("rgnn_cnn", "cnn_refine_l")]),
    "secondary_full": dict(pairs=[("rgnn_full", "cnn_feat"), ("rgnn_full", "rgnn_xmap")], ni_margin=5.0),
    "context": dict(pairs=[("cnn_idw", "cnn_feat"), ("cnn_refine", "cnn_feat"), ("cnn_refine_l", "cnn_feat"), ("cnn_feat", "rk_side"),
                           ("rgnn_cnn", "rk_side")]),
}


def test_txs(cfg, m, n=2, sim=None):
    """n transmitters per test map with role gnn2test, none of which the study scored on that map (its 4 'test' transmitters)."""
    used = set(R.pick_tx(cfg, m, cfg["n_tx_test"], "test"))
    out = []
    for t in R.pick_tx(cfg, m, n + len(used) + 4, "gnn2test"):
        if t not in used and (R._STATE["data"] is None or R._STATE["data"].exists(m, t, sim or cfg["sim"])):
            out.append(t)
        if len(out) == n:
            break
    return out


def hidden_pixel_check(arm, model, hp, cfg, ctxs, cnn=None, shift=50.0, atol=1e-4):
    """Prediction must not change when the target values of unlabelled pixels change (they are never inputs)."""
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


def shuffled_label_check(arm, model, hp, cfg, ctxs, cnn=None):
    """Mean RMSE with the label values permuted across label positions vs with the true labels (must be worse)."""
    real, shuf = [], []
    for ctx in ctxs:
        for ai, a in enumerate(cfg["alphas"]):
            rng = R.label_draw_rng(cfg, ctx.m, ctx.t, ai, 0, "shuffle_check")
            lab = R.make_lab(ctx, a, rng, "random", min_labels=cfg["min_labels"])
            real.append(R.compute_metrics(ctx, lab, predict(arm, model, hp, cfg, ctx, lab, cnn))["rmse"])
            labs = R.make_lab(ctx, a, R.label_draw_rng(cfg, ctx.m, ctx.t, ai, 0, "shuffle_check"), "random",
                              label_mode="shuffle", min_labels=cfg["min_labels"])
            shuf.append(R.compute_metrics(ctx, labs, predict(arm, model, hp, cfg, ctx, labs, cnn))["rmse"])
    return dict(arm=arm, rmse_real=float(np.mean(real)), rmse_shuffled=float(np.mean(shuf)),
                passed=bool(np.mean(shuf) > np.mean(real)))


def confirm_contrasts(df, alphas, families=None, st=None):
    fam = families or CONFIRM_FAMILIES
    have = set(df["arm"])
    fam = {k: dict(v, pairs=[p for p in v["pairs"] if p[0] in have and p[1] in have]) for k, v in fam.items()}
    fam = {k: v for k, v in fam.items() if v["pairs"]}
    return R.run_families(df, alphas, "rmse", fam, st or R.STAT, "rel", "confirmatory")


def decide_confirm(C, st=None):
    """PLAN_gnn2_CONFIRM.md section 4."""
    a_ = (st or R.STAT)["alpha"]
    win = lambda r: (r.p_holm < a_) & (r.gain_pct >= 2.0) & (r.ci_lo > 0)
    worse = lambda r: (r.p_holm < a_) & (r.ci_hi < 0)
    out = {}
    P = C[C.family == "primary"]
    if len(P):
        per = {}
        for B in ("cnn_feat", "cnn_idw", "cnn_refine", "cnn_refine_l"):
            r = P[P.B == B]
            per[B] = dict(n_win=int(win(r).sum()), n_worse=int(worse(r).sum()), n_dens=len(r))
        out["primary"] = dict(POSITIVE=bool(len(per) == 4 and all(v["n_dens"] == 3 and v["n_win"] >= 2 and v["n_worse"] == 0
                                                                    for v in per.values())), per=per)
    S = C[(C.family == "secondary_full") & (C.B == "cnn_feat")]
    if len(S):
        out["secondary_full"] = dict(noninferior=bool((S.ci_lo > -5.0).sum() >= 2),
                                     beats=bool(win(S).sum() >= 2 and worse(S).sum() == 0), n_dens=len(S))
    return out

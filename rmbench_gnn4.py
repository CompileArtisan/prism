"""rmbench_gnn4.py -- GNN v4 on RadioMapSeer: label layouts and a compute-matched CNN control (plan: PLAN_gnn4_DEV.md).

Imports rmbench_rms, rmbench_gnn2 and rmbench_gnn3 unchanged (the last two are frozen by their confirmatory records).

Question 1 (layouts). Every model so far was trained and scored with labels scattered uniformly at random. Real measurements are
clustered: a few sites, or drive-test routes along streets, with large unmeasured gaps. The graph head of `rgnn_unet` attends to
the nearest labels at any distance with line-of-sight edge features; a U-Net sees a bounded neighbourhood. Does `rgnn_unet`'s lead
over the CNN refiners grow when labels are clustered? All models keep the weights trained on random labels (no retraining); only
the label layout at scoring time changes. Layouts (same number of labels as `random` at each density):
  random  : uniform over outdoor pixels (as before).
  cluster : labels uniform inside `n_clusters` disks around random outdoor centres; the disks grow until they hold
            `cover` x n outdoor pixels (so labels cover about 1/cover of the outdoor pixels near them, none elsewhere).
  route   : drive test: `n_routes` random walks with momentum along outdoor pixels (straight runs, turn at buildings);
            every visited pixel is a label (`route_cover` = 1).
  hole    : random labels outside one `hole` x `hole` px square; scored only inside the square (extrapolation into a gap).
Scored pixels: all outdoor non-label pixels (random, cluster, route); outdoor pixels in the square (hole).

Question 2 (compute). `rgnn_unet` trains about 3.3x longer than `cnn_refine_xl`. `cnn_refine_xl_long` is `cnn_refine_xl` trained
for 26 400 steps (3.3 x 8 000), the same recipe otherwise (warm-up + cosine over the longer run).
"""
import numpy as np
import rmbench_rms as R
import rmbench_gnn2 as G
import rmbench_gnn3 as G3

LAYOUTS = ("random", "cluster", "route", "hole")
LAYOUT_HP = dict(n_clusters=4, cover=4, n_routes=3, route_cover=1, hole=96, min_hole_test=400, max_tries=50)
LONG_STEPS = 26400
HP4 = {"cnn_refine_xl_long": dict(G3.HP3["cnn_refine_xl"])}
ARM_SRC = {"cnn_refine_l": "G", "cnn_refine_xl": "G3", "cnn_refine_xl_long": "G3x", "rgnn_unet": "G3", "unet_attn": "G3"}


# =====================================================================================
# Label layouts
# =====================================================================================
def _finish(ctx, idx, test_pool, label_mode="normal", rng=None):
    """The tail of R.make_lab for a given label set (same trend fit, residuals, test set, threshold)."""
    lab = R.Lab()
    idx = np.sort(np.asarray(idx, np.int64))
    n = len(idx)
    ylab = ctx.y.ravel()[idx].astype(np.float64)
    if label_mode == "shuffle" and n:
        ylab = ylab[rng.permutation(n)]
    lab.idx, lab.ylab, lab.n = idx, ylab, n
    lab.logd = ctx.logd.ravel()[idx].astype(np.float64)
    lab.coef = R.fit_trend(lab.logd, ylab, None)
    lab.rlab = ylab - (lab.coef[0] + lab.coef[1] * lab.logd)
    lab.test_idx = np.setdiff1d(test_pool, idx, assume_unique=False)
    lab.thr = float(np.percentile(ylab, 25))
    lab.rc = None
    return lab


def _n_labels(ctx, alpha, min_labels):
    n_out = int(ctx.out.sum())
    return int(min(n_out, max(min_labels, round(alpha * n_out))))


def cluster_pixels(out, n, rng, n_clusters, cover):
    """Outdoor pixels inside n_clusters disks (random outdoor centres) whose common radius grows until >= cover*n pixels."""
    H, W = out.shape
    cand = np.flatnonzero(out.ravel())
    cen = cand[rng.choice(len(cand), size=min(n_clusters, len(cand)), replace=False)]
    cy, cx = cen // W, cen % W
    yy, xx = np.mgrid[0:H, 0:W]
    d2 = np.min([(yy - a) ** 2 + (xx - b) ** 2 for a, b in zip(cy, cx)], axis=0)
    d2o = np.where(out, d2, np.iinfo(np.int64).max).ravel()
    k = min(len(cand), max(n, cover * n))
    r2 = np.partition(d2o, k - 1)[k - 1]                     # smallest radius that holds k outdoor pixels
    return np.flatnonzero((d2o <= r2) & out.ravel())


def route_pixels(out, n, rng, n_routes, route_cover, max_steps_per_px=40):
    """Random walks with momentum on outdoor pixels: move 1 px along the heading; at a building or the border pick a new
       heading (axis-aligned steps); new random heading with probability 0.02 per step. Stops when the routes visit route_cover*n distinct pixels."""
    H, W = out.shape
    cand = np.flatnonzero(out.ravel())
    target = min(len(cand), max(n, route_cover * n))
    per = int(np.ceil(target / n_routes))
    seen = np.zeros(H * W, bool)
    dirs = np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])        # axis-aligned, like streets
    total = 0
    for r in range(n_routes):
        p = cand[int(rng.integers(len(cand)))]
        y, x = int(p // W), int(p % W)
        h = int(rng.integers(4))
        got, steps, limit = 0, 0, max_steps_per_px * per
        goal = per if r < n_routes - 1 else target - total
        while got < goal and steps < limit:
            steps += 1
            if not seen[y * W + x]:
                seen[y * W + x] = True; got += 1
            if rng.random() < 0.02:
                h = int(rng.integers(4))
            ny, nx = y + dirs[h, 0], x + dirs[h, 1]
            if not (0 <= ny < H and 0 <= nx < W and out[ny, nx]):
                ok = [j for j in rng.permutation(4) if 0 <= y + dirs[j, 0] < H and 0 <= x + dirs[j, 1] < W and out[y + dirs[j, 0], x + dirs[j, 1]]]
                if not ok:
                    break
                h = int(ok[0]); ny, nx = y + dirs[h, 0], x + dirs[h, 1]
            y, x = ny, nx
        total += got
    idx = np.flatnonzero(seen)
    if len(idx) < n:                                         # walks stuck in a small pocket: top up with random outdoor pixels
        rest = np.setdiff1d(cand, idx)
        idx = np.concatenate([idx, rest[rng.choice(len(rest), size=n - len(idx), replace=False)]])
    return idx


def make_lab_layout(ctx, alpha, rng, layout, min_labels=8, label_mode="normal", hp=None):
    hp = dict(LAYOUT_HP, **(hp or {}))
    if layout == "random":
        return R.make_lab(ctx, alpha, rng, "random", min_labels=min_labels, label_mode=label_mode)
    out = ctx.out
    n = _n_labels(ctx, alpha, min_labels)
    allp = np.flatnonzero(out.ravel())
    if layout == "hole":
        H, W = ctx.H, ctx.W
        b = min(hp["hole"], H // 2, W // 2)                     # 96 px on the 256 px RadioMapSeer maps
        for _ in range(hp["max_tries"]):
            y0 = int(rng.integers(0, H - b + 1)); x0 = int(rng.integers(0, W - b + 1))
            reg = np.zeros((H, W), bool); reg[y0:y0 + b, x0:x0 + b] = True
            test_pool = np.flatnonzero((out & reg).ravel())
            if len(test_pool) >= min(hp["min_hole_test"], b * b // 4):
                break
        cand = np.flatnonzero((out & ~reg).ravel())
        idx = cand[rng.choice(len(cand), size=min(n, len(cand)), replace=False)]
        return _finish(ctx, idx, test_pool, label_mode, rng)
    if layout == "cluster":
        pool = cluster_pixels(out, n, rng, hp["n_clusters"], hp["cover"])
    elif layout == "route":
        pool = route_pixels(out, n, rng, hp["n_routes"], hp["route_cover"])
    else:
        raise ValueError(layout)
    idx = pool[rng.choice(len(pool), size=n, replace=False)]
    return _finish(ctx, idx, allp, label_mode, rng)


def layout_rng(cfg, m, t, layout, ai, draw, role):
    return np.random.default_rng(R.stable_seed("labels4", cfg["salt"], role, layout, m, t, ai, draw))


# =====================================================================================
# Predictors and evaluation over layouts
# =====================================================================================
def predict(arm, model, hp, cfg, ctx, lab, cnn):
    if ARM_SRC[arm] == "G":
        return G.predict(arm, model, hp, cfg, ctx, lab, cnn)
    if arm == "cnn_refine_xl_long":
        return G3.predict("cnn_refine_xl", model, hp, cfg, ctx, lab, cnn)
    return G3.predict(arm, model, hp, cfg, ctx, lab, cnn)


def load(path, arm):
    if ARM_SRC[arm] == "G":
        return G.load(path, arm)
    return G3.load(path, "cnn_refine_xl" if arm == "cnn_refine_xl_long" else arm)


def run_eval4(cfg, maps, predictors, out_path, layouts, n_draws, role, tx_fn):
    """Like G.run_eval, with a `layout` column. predictors: {'arm' or 'arm@seed': fn(ctx, lab)}. Resumable per (map, tx, name)."""
    import time
    done = R.read_jsonl(out_path)
    have = set(zip(done["map"].astype(int), done["tx"].astype(int), done["name"])) if len(done) else set()
    t0 = time.time()
    for i, m in enumerate(maps):
        for t in tx_fn(m):
            names = [n for n in predictors if (int(m), int(t), n) not in have]
            if not names:
                continue
            ctx = R.get_ctx(m, t)
            rows = []
            for lay in layouts:
                for ai, alpha in enumerate(cfg["alphas"]):
                    for d in range(n_draws):
                        lab = make_lab_layout(ctx, alpha, layout_rng(cfg, m, t, lay, ai, d, role), lay, cfg["min_labels"])
                        for n in names:
                            t1 = time.time()
                            yhat = predictors[n](ctx, lab)
                            a, sd = G.split_name(n)
                            rows.append(dict(arm=a, seed=sd, name=n, layout=lay, map=int(m), tx=int(t), alpha=alpha, draw=d, n_lab=lab.n,
                                             t_sec=time.time() - t1, **R.compute_metrics(ctx, lab, yhat)))
            ctx.tg_cache.clear()
            R.append_jsonl(out_path, rows)
        if (i + 1) % 10 == 0:
            R.log(f"  eval4: {i + 1}/{len(maps)} maps ({time.time() - t0:.0f}s)")
    return R.read_jsonl(out_path)


def run_families4(df, alphas, families, st, label):
    """R.run_families separately per layout (Holm within each family x layout); adds a `layout` column."""
    import pandas as pd
    out = []
    for lay in sorted(df.layout.unique(), key=lambda s: LAYOUTS.index(s)):
        C = R.run_families(df[df.layout == lay].drop(columns="layout"), alphas, "rmse", families, st, "rel", label)
        if len(C):
            C.insert(0, "layout", lay); out.append(C)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# =====================================================================================
# Dev round (PLAN_gnn4_DEV.md section 4)
# =====================================================================================
COMPARATORS = ("cnn_refine_l", "cnn_refine_xl", "cnn_refine_xl_long")
DEV4_FAMILIES = {
    "primary": dict(pairs=[("rgnn_unet", B) for B in COMPARATORS]),
    "context": dict(pairs=[("rgnn_unet", "unet_attn"), ("cnn_refine_xl_long", "cnn_refine_xl"), ("rgnn_unet", "cnn_feat"),
                           ("cnn_refine_xl", "cnn_feat")]),
}


def win_worse(st):
    a_ = st["alpha"]
    return (lambda r: (r.p_holm < a_) & (r.gain_pct >= 2.0) & (r.ci_lo > 0)), (lambda r: (r.p_holm < a_) & (r.ci_hi < 0))


def decide_layouts(C, st, comparators=COMPARATORS):
    """Per layout: rgnn_unet passes iff, against every comparator, it wins at >= 2 of 3 densities and is never significantly worse."""
    win, worse = win_worse(st)
    out = {}
    for lay, Cl in C[C.family == "primary"].groupby("layout"):
        per = {}
        for B in comparators:
            r = Cl[(Cl.A == "rgnn_unet") & (Cl.B == B)]
            per[B] = dict(n_win=int(win(r).sum()), n_worse=int(worse(r).sum()), n_dens=len(r),
                          gains=[round(float(g), 2) for g in r.sort_values("alpha").gain_pct])
        out[lay] = dict(pass_=bool(all(v["n_dens"] == 3 and v["n_win"] >= 2 and v["n_worse"] == 0 for v in per.values())), per=per)
    return out


def gap_growth(df, A="rgnn_unet", B="cnn_refine_xl", base="random"):
    """Descriptive: per layout and density, mean over maps of the relative gain of A over B, minus the same under `base`."""
    import pandas as pd
    U = df[df.arm.isin([A, B])].groupby(["layout", "alpha", "map", "arm"]).rmse.mean().unstack("arm")
    g = (100 * (1 - U[A] / U[B])).groupby(["layout", "alpha"]).mean().unstack("alpha")
    return g, g.sub(g.loc[base], axis=1)


def hidden_pixel_check4(arm, model, hp, cfg, ctxs, cnn, layouts=LAYOUTS, shift=50.0, atol=1e-4):
    """Under every layout: raising the target of every non-label pixel by `shift` dB must change no prediction by > atol."""
    worst = 0.0
    for ctx in ctxs:
        for lay in layouts:
            for ai, a in enumerate(cfg["alphas"]):
                lab = make_lab_layout(ctx, a, layout_rng(cfg, ctx.m, ctx.t, lay, ai, 0, "hidden_check4"), lay, cfg["min_labels"])
                y0 = predict(arm, model, hp, cfg, ctx, lab, cnn)
                keep = ctx.y
                yy = ctx.y.copy().ravel(); msk = np.ones(yy.size, bool); msk[lab.idx] = False; yy[msk] += shift
                ctx.y = yy.reshape(keep.shape)
                try:
                    y1 = predict(arm, model, hp, cfg, ctx, lab, cnn)
                finally:
                    ctx.y = keep
                worst = max(worst, float(np.abs(y1 - y0).max()))
    return dict(arm=arm, layouts=list(layouts), max_abs_change_db=worst, passed=bool(worst <= atol))

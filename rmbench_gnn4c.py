"""rmbench_gnn4c.py -- GNN v4 confirmatory round (plan: PLAN_gnn4c_CONFIRM.md): rgnn_unet_long vs cnn_refine_xl_long under clustered
label layouts, on the RadioMapSeer test maps, 3 seeds, equal training steps (26 400).

Imports rmbench_rms, rmbench_gnn2, rmbench_gnn3, rmbench_gnn4 and rmbench_gnn4b unchanged.
"""
import numpy as np
import rmbench_rms as R
import rmbench_gnn2 as G
import rmbench_gnn3 as G3
import rmbench_gnn4 as G4
import rmbench_gnn4b as G4B

ARMS = ("rgnn_unet_long", "cnn_refine_xl_long")
PRIMARY_LAYOUTS = ("cluster", "route")
SECONDARY_LAYOUTS = ("random", "hole")
SEP = ":"


def test_txs4(cfg, m, n=2):
    """n transmitters per test map (role gnn4test) never scored on that map: not the study's 4, GNN v2's 2 or GNN v3's 2."""
    used = set(R.pick_tx(cfg, m, cfg["n_tx_test"], "test")) | set(G.test_txs(cfg, m, 2)) | set(G3.test_txs3(cfg, m, 2))
    out = []
    for t in R.pick_tx(cfg, m, n + len(used) + 4, "gnn4test"):
        if t not in used and (R._STATE["data"] is None or R._STATE["data"].exists(m, t, cfg["sim"])):
            out.append(t)
        if len(out) == n:
            break
    return out


def layout_arms(df):
    """Rename arm -> 'arm:layout' (and name 'arm@s' -> 'arm:layout@s') so that one family can hold contrasts from several layouts
    and Holm runs over all of them together."""
    d = df.copy()
    d["arm"] = d.arm + SEP + d.layout
    d["name"] = [f"{a}@{s}" if s >= 0 else a for a, s in zip(d.arm, d.seed)]
    return d.drop(columns="layout")


def families(layouts):
    return {"primary": dict(pairs=[(f"rgnn_unet_long{SEP}{L}", f"cnn_refine_xl_long{SEP}{L}") for L in layouts])}


def run_confirm_families(df, alphas, st, label="confirmatory"):
    """Primary: cluster + route in one family (Holm over 2 layouts x 3 densities). Secondary: random + hole in one family."""
    import pandas as pd
    D = layout_arms(df)
    out = []
    for fam, lays in (("primary", PRIMARY_LAYOUTS), ("secondary", SECONDARY_LAYOUTS)):
        lays = [L for L in lays if L in set(df.layout)]
        if not lays:
            continue
        C = R.run_families(D, alphas, "rmse", {fam: families(lays)["primary"]}, st, "rel", label)
        C.insert(0, "layout", [a.split(SEP)[1] for a in C.A])
        C["A"] = [a.split(SEP)[0] for a in C.A]; C["B"] = [b.split(SEP)[0] for b in C.B]
        out.append(C)
    return pd.concat(out, ignore_index=True)


def decide(C, st):
    """POSITIVE iff under BOTH cluster and route, rgnn_unet_long wins against cnn_refine_xl_long (gain >= 2%, ci_lo > 0,
    p_holm < alpha) at >= 2 of 3 densities and is never significantly worse. Per-layout verdicts are reported as well."""
    win, worse = G4.win_worse(st)
    per = {}
    for L, r in C.groupby("layout"):
        r = r.sort_values("alpha")
        per[L] = dict(family=r.family.iloc[0], n_win=int(win(r).sum()), n_worse=int(worse(r).sum()), n_dens=len(r),
                      gains=[round(float(g), 2) for g in r.gain_pct],
                      pass_=bool(len(r) == 3 and int(win(r).sum()) >= 2 and int(worse(r).sum()) == 0))
    pos = all(L in per and per[L]["pass_"] for L in PRIMARY_LAYOUTS)
    return dict(POSITIVE=bool(pos), per_layout=per)


def leak_gate(arm, model, hp, cfg, ctxs, cnn, layouts=G4.LAYOUTS):
    """Hidden-pixel gate fixed after GNN v4b (PLAN_gnn4b_DEV.md sections 5-6): shifts 0, 50 and 500 dB under every layout.
    Fails iff the 500 dB change exceeds 1e-3 dB or 4x the 50 dB change (a leak scales with the shift; GPU float noise does not)."""
    base = G4B.BASE[arm]
    c = {sh: G4.hidden_pixel_check4(base, model, hp, cfg, ctxs, cnn, layouts=layouts, shift=sh)["max_abs_change_db"]
         for sh in (0.0, 50.0, 500.0)}
    return dict(arm=arm, c0=c[0.0], c50=c[50.0], c500=c[500.0], passed=bool(not (c[500.0] > 1e-3 or c[500.0] > 4 * c[50.0])))


def shuffled_gate(arm, model, hp, cfg, ctxs, cnn):
    r = G3.shuffled_label_check3(G4B.BASE[arm], model, hp, cfg, ctxs, cnn)
    r["arm"] = arm
    return r

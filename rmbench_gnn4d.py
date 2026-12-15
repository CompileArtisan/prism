"""rmbench_gnn4d.py -- GNN v4d dev round (plan: PLAN_gnn4d_DEV.md): rgnn_unet_long vs a CNN refiner trained for the same TIME.

Imports rmbench_rms, rmbench_gnn3, rmbench_gnn4 and rmbench_gnn4b unchanged.

GNN v4c (confirmatory, POSITIVE) found that under clustered labels `rgnn_unet_long` beats `cnn_refine_xl_long` when both are trained
for 26 400 steps. That is equal steps, not equal compute: `rgnn_unet_long` takes about 3.2x the training time. This round trains
`cnn_refine_xl` for XLONG_STEPS = 85 800 steps (`cnn_refine_xl_xlong`, about the training time of `rgnn_unet_long` on a T4), with the
same recipe (AdamW lr 5e-4, batch 2, 5% warm-up + cosine over the run, best checkpoint on the 12 checkpoint maps).
"""
import rmbench_rms as R
import rmbench_gnn3 as G3
import rmbench_gnn4 as G4
import rmbench_gnn4b as G4B

XLONG_STEPS = 85800                 # 3.25 x 26 400; rgnn_unet_long 17 328 s mean over 3 seeds, cnn_refine_xl_long 5 340 s -> 3.24x
TIME_LIMIT_MIN = 420
HP4D = {"cnn_refine_xl_xlong": dict(G3.HP3["cnn_refine_xl"])}
BASE = dict(G4B.BASE, cnn_refine_xl_xlong="cnn_refine_xl")
LAYOUTS_PRIMARY = ("cluster", "route")


def predict(arm, model, hp, cfg, ctx, lab, cnn):
    if arm == "cnn_refine_xl_xlong":
        return G3.predict("cnn_refine_xl", model, hp, cfg, ctx, lab, cnn)
    return G4B.predict(arm, model, hp, cfg, ctx, lab, cnn)


def load(path, arm):
    if arm == "cnn_refine_xl_xlong":
        return G3.load(path, "cnn_refine_xl")
    return G4B.load(path, arm)


DEV4D_FAMILIES = {
    "primary": dict(pairs=[("rgnn_unet_long", "cnn_refine_xl_xlong")]),
    "context": dict(pairs=[("cnn_refine_xl_xlong", "cnn_refine_xl_long"), ("rgnn_unet_long", "cnn_refine_xl_long")]),
}


def leak_gate(arm, model, hp, cfg, ctxs, cnn):
    """The GNN v4c gate (PLAN_gnn4c_CONFIRM.md section 6): shifts 0, 50, 500 dB under all 4 layouts; fails iff the 500 dB change
    exceeds 1e-3 dB or 4x the 50 dB change."""
    c = {sh: G4.hidden_pixel_check4(BASE[arm], model, hp, cfg, ctxs, cnn, shift=sh)["max_abs_change_db"] for sh in (0.0, 50.0, 500.0)}
    return dict(arm=arm, c0=c[0.0], c50=c[50.0], c500=c[500.0], passed=bool(not (c[500.0] > 1e-3 or c[500.0] > 4 * c[50.0])))


def decide(C, st):
    """Per layout, primary pair rgnn_unet_long vs cnn_refine_xl_xlong:
      GRAPH_WINS   iff the graph model wins (gain >= 2%, ci_lo > 0, p_holm < alpha) at >= 2 of 3 densities and is never sig. worse;
      CNN_WINS     iff the graph model is significantly worse (p_holm < alpha, ci_hi < 0) at >= 2 of 3 densities and never wins;
      NEITHER      otherwise.
    Overall (cluster and route): EQUAL_COMPUTE_LEAD iff both GRAPH_WINS; EQUAL_STEPS_ONLY otherwise."""
    win, worse = G4.win_worse(st)
    per = {}
    for lay, Cl in C[C.family == "primary"].groupby("layout"):
        r = Cl.sort_values("alpha")
        nw, nl = int(win(r).sum()), int(worse(r).sum())
        v = "GRAPH_WINS" if (len(r) == 3 and nw >= 2 and nl == 0) else "CNN_WINS" if (len(r) == 3 and nl >= 2 and nw == 0) else "NEITHER"
        per[lay] = dict(verdict=v, n_win=nw, n_worse=nl, gains=[round(float(g), 2) for g in r.gain_pct])
    lead = all(per.get(L, {}).get("verdict") == "GRAPH_WINS" for L in LAYOUTS_PRIMARY)
    return dict(overall="EQUAL_COMPUTE_LEAD" if lead else "EQUAL_STEPS_ONLY", per_layout=per)

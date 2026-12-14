"""rmbench_gnn4b.py -- GNN v4b on RadioMapSeer: rgnn_unet and the CNN refiner at equal training steps (plan: PLAN_gnn4b_DEV.md).

Imports rmbench_rms, rmbench_gnn2, rmbench_gnn3 and rmbench_gnn4 unchanged.

GNN v4 (PLAN_gnn4_DEV.md section 7) found that `cnn_refine_xl` trained for 26 400 steps (`cnn_refine_xl_long`, same training time as
`rgnn_unet`) beats `rgnn_unet` (8 000 steps) by 16-23%. Open question: does `rgnn_unet` trained for the same 26 400 steps
(`rgnn_unet_long`, about 3.3x the training time of `cnn_refine_xl_long`) beat `cnn_refine_xl_long`? Same recipe otherwise
(HP3["rgnn_unet"], warm-up + cosine over the longer run, best checkpoint on the 12 checkpoint maps).
"""
import rmbench_rms as R
import rmbench_gnn3 as G3
import rmbench_gnn4 as G4

LONG_STEPS = G4.LONG_STEPS            # 26 400
HP4B = {"rgnn_unet_long": dict(G3.HP3["rgnn_unet"]), "cnn_refine_xl_long": dict(G4.HP4["cnn_refine_xl_long"])}
BASE = {"rgnn_unet_long": "rgnn_unet", "cnn_refine_xl_long": "cnn_refine_xl", "rgnn_unet": "rgnn_unet",
        "cnn_refine_xl": "cnn_refine_xl", "cnn_refine_l": "cnn_refine_l", "unet_attn": "unet_attn"}


def predict(arm, model, hp, cfg, ctx, lab, cnn):
    if arm == "rgnn_unet_long":
        return G3.predict("rgnn_unet", model, hp, cfg, ctx, lab, cnn)
    return G4.predict(arm, model, hp, cfg, ctx, lab, cnn)


def load(path, arm):
    if arm == "rgnn_unet_long":
        return G3.load(path, "rgnn_unet")
    return G4.load(path, arm)


DEV4B_FAMILIES = {
    "primary": dict(pairs=[("rgnn_unet_long", "cnn_refine_xl_long")]),
    "context": dict(pairs=[("rgnn_unet_long", "rgnn_unet"), ("cnn_refine_xl_long", "cnn_refine_xl"), ("rgnn_unet", "cnn_refine_xl"),
                           ("rgnn_unet_long", "cnn_refine_xl")]),
}


def decide(C, st):
    """Per layout: rgnn_unet_long passes iff vs cnn_refine_xl_long it wins (gain >= 2%, ci_lo > 0, p_holm < alpha) at >= 2 of 3
    densities and is never significantly worse. The pre-declared question is the `random` layout; the others are secondary."""
    win, worse = G4.win_worse(st)
    out = {}
    for lay, Cl in C[C.family == "primary"].groupby("layout"):
        r = Cl.sort_values("alpha")
        out[lay] = dict(pass_=bool(len(r) == 3 and int(win(r).sum()) >= 2 and int(worse(r).sum()) == 0),
                        n_win=int(win(r).sum()), n_worse=int(worse(r).sum()), gains=[round(float(g), 2) for g in r.gain_pct])
    return out

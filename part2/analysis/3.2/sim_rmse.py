"""Simulate the post-challenge RMSE track on public data.
Each held-out training study plays LJI: model trained on the other studies (subject-purged),
then 300 random 40-person 'challenge cohorts' are drawn from it and scored exactly like the
challenge: RMSE = sqrt(mean((log2 y - log2 yhat)^2)). Studies with 20-39 people are used whole."""
import os, runpy, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.join(HERE, "..", "..", "release_best_2026-11-20")
sys.argv = ["run.py", "--out", "/tmp/_x.csv"]
ns = runpy.run_path(os.path.join(REL, "run.py"))
ridge, rk = ns["ridge"], ns["rankdata"]
rng = np.random.default_rng(0)

def draws(n):
    if n < 40: return [np.arange(n)]
    return [rng.choice(n, 40, replace=False) for _ in range(300)]

def simulate(Z, y, st, sj, strategies, min_n=20):
    rows = []
    for s in pd.unique(st):
        te = st == s
        if te.sum() < min_n: continue
        tr = (~te) & ~np.isin(sj, sj[te])
        preds = {k: f(tr, te) for k, f in strategies.items()}
        yt = y[te]
        for d in draws(te.sum()):
            yy = yt[d]; py = 100 * (rk(yy) - 0.5) / len(d)
            for k, p in preds.items():
                pp = 100 * (rk(p[d]) - 0.5) / len(d)
                rows.append({"study": s, "strategy": k,
                             "rmse_log2": np.sqrt(np.mean((p[d] - yy) ** 2)),
                             "nrmse_pct": 100 * np.sqrt(np.mean((p[d] - yy) ** 2)) / np.mean(yy),
                             "rmse_percentile": np.sqrt(np.mean((pp - py) ** 2))})
    R = pd.DataFrame(rows)
    per_study = R.groupby(["strategy", "study"]).mean()            # each study counts once
    return per_study

def summary(P, name):
    print(f"\n{name}"); print(P.groupby("strategy").agg(["mean", "median"]).round(2).to_string()); return
def _old(P, name):
    print(f"\n{name}  ({len(P)} held-out studies, 40-person draws)")
    print(f"  {'strategy':42s} {'mean':>6s} {'median':>7s} {'p10':>6s} {'p90':>6s}")
    for c in P.columns:
        v = P[c]; print(f"  {c:42s} {v.mean():6.3f} {v.median():7.3f} {v.quantile(.1):6.3f} {v.quantile(.9):6.3f}")

# ------------------------------------------------------------------ Task 3.1
Z, y, st, sj, XH, ids = ns["ZH"], ns["yH"], ns["stH"], ns["sjH"], ns["XH"], ns["idsH"]
hist = XH.loc[ids, "b_gm_nonvax"].values
def H(tr, te):
    w, ym = ridge(Z[tr], y[tr], 10.0); return Z[te] @ w + ym
def W42onH(tr, te):
    h = H(tr, te); hh = hist[te]; hh = np.where(np.isfinite(hh), hh, np.nanmedian(hh))
    return np.sort(h)[(rk(0.4 * rk(h) - 0.6 * rk(hh)) - 1).round().astype(int)]
def const(tr, te): return np.full(te.sum(), y[tr].mean()) + rng.normal(0, 1e-9, te.sum())
def rand(tr, te): return np.sort(H(tr, te))[rng.permutation(te.sum())]
P31 = simulate(Z, y, st, sj, {"constant (training mean)": const, "H, model output": H,
                              "W42 order, values = H's titers": W42onH, "random order, H's values": rand})
summary(P31, "Task 3.1  (target: D28 GMT over own-season vaccine strains)")

# ------------------------------------------------------------------ Task 3.2
Z2, y2, st2, sj2, fixed, B0 = ns["Z32"], ns["y32"], ns["st32"], ns["sj32"], ns["fixed"], ns["B0"]
def R32(tr, te):
    w, ym = ridge(Z2[tr], y2[tr], 10.0); return Z2[te] @ w + ym
def L101(tr, te): return B0 + fixed[te]
def const2(tr, te): return np.full(te.sum(), y2[tr].mean())
P32 = simulate(Z2, y2, st2, sj2, {"constant (training mean)": const2, "ridge, same 11 features (CV-chosen)": R32,
                                  "L101 formula (as submitted)*": L101})
summary(P32, "Task 3.2  (target: D28 GMT over the 12 challenge strains)")
print("  * L101 coefficients were not refitted per fold, so this row is slightly optimistic.")
pd.concat({"3.1": P31, "3.2": P32}).to_csv(os.path.join(HERE, "sim_rmse_by_study.csv"))
pick = {"submitted now (W42 order + L101)": ("W42 order, values = H's titers", "L101 formula (as submitted)*"),
        "CV-chosen (H + ridge)": ("H, model output", "ridge, same 11 features (CV-chosen)"),
        "constant": ("constant (training mean)", "constant (training mean)")}
print("\nCOMBINED  (3.1 + 3.2)/2, mean over held-out studies")
for nm, (a31, a32) in pick.items():
    m = (P31.loc[a31].mean() + P32.loc[a32].mean()) / 2
    print(f"  {nm:36s} " + "  ".join(f"{k} {v:6.2f}" for k, v in m.items()))

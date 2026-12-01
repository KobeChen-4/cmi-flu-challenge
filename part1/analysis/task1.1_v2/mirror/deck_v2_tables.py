"""Deck tables for VARIANT 2 (SDY515 removed), 2026-09-08.

Re-creates the small deck_*.csv tables that v1 assembled from notebook outputs,
now from the v2 pool, so the v2 deck can be built from files rather than from
numbers copied by hand. Each block names the v1 file it mirrors.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "../data_preview")
import cmiflu as cf
from scipy.stats import spearmanr, norm
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

DROP = ["SDY515"]
FEATURES = ["cyto_IP10", "age", "sex"]
ALPHAS = [0.1, 1, 10, 100, 1000]
pct = lambda s: s.rank(pct=True)

y = cf.label("1.1"); table, _ = cf.build_feature_table(y)
train_all = table[table.is_flu_arm].copy()
train_all["sex"] = (train_all.biological_sex == "Female").astype(float)
train = train_all[~train_all.study_accession.isin(DROP)].copy()
STUDIES = train.study_accession.value_counts().index.tolist()
study = train.study_accession.values
people = cf.read("participants.tsv").drop_duplicates("participant_id").set_index("participant_id")
lji = people[people.study_accession == "2025LJI"].copy()
lji_cyto = cf.wide("2025LJI_cytokine.tsv", ["analyte"], "cyto")
lji = lji.join(lji_cyto[["cyto_IP10"]])

def design(df, group="study_accession"):
    return np.column_stack([df.groupby(group)[c].transform(pct) for c in FEATURES])

# ---- deck_funnel_v2.csv -----------------------------------------------------
screen = pd.read_csv("feature_screen_v2.csv")
funnel = pd.DataFrame([
    {"stage": "assay + metadata columns built", "n": 303},
    {"stage": "after dropping all-empty columns", "n": 94},
    {"stage": "candidate predictors screened", "n": len(screen)},
    {"stage": "absent on the LJI side", "n": int((screen.verdict == "1_absent_on_LJI_side").sum())},
    {"stage": "present in fewer than 3 studies", "n": int(screen.verdict.str.startswith("2_").sum())},
    {"stage": "kept", "n": int((screen.verdict == "keep").sum())}])
funnel.to_csv("deck_funnel_v2.csv", index=False); print(funnel.to_string(index=False)); print()

# ---- deck_loso_vs_kfold_v2.csv and deck_per_fold_v2.csv ---------------------
# same protocol as LOSO_reasoning_v2.ipynb: alpha swept, not nested; 20 seeds
def loso(mode, alpha):
    X = train[FEATURES].values if mode == "raw" else design(train)
    Y = np.log(train.y).values if mode == "raw" else train.groupby("study_accession").y.transform(pct).values
    return {s: spearmanr(Ridge(alpha=alpha).fit(X[study != s], Y[study != s]).predict(X[study == s]),
                         train.y[study == s])[0] for s in STUDIES}
def kfold(mode, alpha):
    X = train[FEATURES].values if mode == "raw" else design(train)
    Y = np.log(train.y).values if mode == "raw" else train.groupby("study_accession").y.transform(pct).values
    out = []
    for seed in range(20):
        pred = np.zeros(len(train))
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
            pred[te] = Ridge(alpha=alpha).fit(X[tr], Y[tr]).predict(X[te])
        out.append(spearmanr(pred, train.y)[0])
    return float(np.mean(out))
rows = []
for mode in ["rank", "raw"]:
    for a in [1, 100, 1000]:
        f = loso(mode, a)
        rows.append({"features": mode, "alpha": a, **{s: round(f[s], 3) for s in STUDIES},
                     "LOSO_mean": round(np.mean(list(f.values())), 3), "kfold_pooled": round(kfold(mode, a), 3)})
lk = pd.DataFrame(rows); lk.to_csv("deck_loso_vs_kfold_v2.csv", index=False); print(lk.to_string(index=False)); print()

f = loso("rank", 1000)
cyt = cf.read("publicData_cytokine.tsv")
pre = cyt[(cyt.analyte == "IP10") & (cyt.timepoint == "Pre-vacc")].set_index("participant_id").value
rows = []
for s in STUDIES:
    v = pre.reindex(train.index[study == s]).dropna()
    rows.append({"study": s, "n": int((study == s).sum()), "spearman": round(f[s], 3),
                 "baseline_IP10_distinct": int(v.nunique()), "baseline_IP10_range": "%.1f-%.1f" % (v.min(), v.max())})
pf = pd.DataFrame(rows); pf.to_csv("deck_per_fold_v2.csv", index=False); print(pf.to_string(index=False)); print()

# ---- deck_baseline_spread_v2.csv (cohort spread of baseline IP10) -----------
rows = []
for name, v in [(s, train.loc[study == s, "cyto_IP10"]) for s in STUDIES] + [("2025LJI", lji.cyto_IP10.dropna())]:
    lv = np.log(v)
    rows.append({"cohort": name, "n": len(v), "min": v.min(), "q25": v.quantile(.25), "median": v.median(),
                 "q75": v.quantile(.75), "max": v.max(), "range_x": v.max() / v.min(),
                 "IQR_x": v.quantile(.75) / v.quantile(.25), "sd_log_as_x": float(np.exp(lv.std(ddof=1))),
                 "distinct": int(v.nunique())})
bs = pd.DataFrame(rows).sort_values("median"); bs.to_csv("deck_baseline_spread_v2.csv", index=False)
print(bs.round(2).to_string(index=False)); print()

# ---- deck_beta_sensitivity_v2.csv (bootstrap beta -> LOSO RMSE) -------------
lg = np.log
tr = train.copy()
tr["lpre_c"] = lg(tr.cyto_IP10) - tr.groupby("study_accession").cyto_IP10.transform(lambda s: lg(s).mean())
tr["ly_c"] = lg(tr.y) - tr.groupby("study_accession").y.transform(lambda s: lg(s).mean())
BETA = float(np.polyfit(tr.lpre_c, tr.ly_c, 1)[0])
x, yy = tr.lpre_c.values, tr.ly_c.values
rng = np.random.default_rng(0)
boot = []
for _ in range(2000):
    k = rng.choice(len(x), len(x), replace=True)
    boot.append(np.sum(x[k] * yy[k]) / np.sum(x[k] ** 2))
lo, hi = np.percentile(boot, [2.5, 97.5])
CENTRE = float(np.median(train.y)); SD_LJI = float(np.log(lji.cyto_IP10.dropna()).std(ddof=1))
print("beta %+.3f  bootstrap 95%% CI [%+.3f, %+.3f]   CENTRE %.3f   sd(log LJI baseline) %.3f" % (BETA, lo, hi, CENTRE, SD_LJI))

def loso_rmse(spread):
    errs = []
    for s in STUDIES:
        t_, te = train[train.study_accession != s], train[train.study_accession == s]
        best, ba = -9, ALPHAS[0]
        for a in ALPHAS:
            inner = []
            for s2 in t_.study_accession.unique():
                i, o = t_[t_.study_accession != s2], t_[t_.study_accession == s2]
                q = Ridge(alpha=a).fit(design(i), i.groupby("study_accession").y.transform(pct).values).predict(design(o))
                inner.append(0.0 if np.std(q) == 0 else spearmanr(q, o.y)[0])
            if np.mean(inner) > best: best, ba = np.mean(inner), a
        q = Ridge(alpha=ba).fit(design(t_), t_.groupby("study_accession").y.transform(pct).values).predict(design(te))
        v = np.median(t_.y.values) * np.exp(spread * norm.ppf((q.argsort().argsort() + 0.5) / len(q)))
        errs.append(np.sqrt(np.mean((v - te.y.values) ** 2)))
    return float(np.mean(errs))
rows = []
for b, label in [(lo, "bootstrap CI lower"), (BETA, "point estimate (used)"), (hi, "bootstrap CI upper"), (0.0, "degenerate limit")]:
    sp = abs(b) * SD_LJI; v = CENTRE * np.exp(sp * norm.ppf((np.arange(40) + 0.5) / 40))
    rows.append({"beta": round(b, 3), "label": label, "SPREAD": round(sp, 3), "submitted_low": round(v.min(), 2),
                 "submitted_high": round(v.max(), 2), "LOSO_RMSE": round(loso_rmse(sp), 3)})
sens = pd.DataFrame(rows); sens.to_csv("deck_beta_sensitivity_v2.csv", index=False); print(sens.to_string(index=False)); print()

# ---- deck_lji_resolution_v2.csv (how many distinct values on the 40 donors) --
WINNER = pd.read_csv("deck_admissible_top_v2.csv").features.iloc[0].split(" + ")
rows = []
for grp, cols in [("baseline uses", ["cyto_IP10"]), ("the search's winner uses", [c for c in WINNER if c.startswith("cyto_") and c != "cyto_IP10"])]:
    for c in cols:
        v = lji_cyto[c].dropna(); vc = v.value_counts()
        rows.append({"group": grp, "analyte": c.replace("cyto_", ""), "n": len(v), "distinct": int(v.nunique()),
                     "largest tie": int(vc.max()), "donors in a tie": int(vc[vc > 1].sum()),
                     "% tied": int(round(100 * vc[vc > 1].sum() / len(v))), "range": round(v.max() / v.min(), 1)})
res = pd.DataFrame(rows); res.to_csv("deck_lji_resolution_v2.csv", index=False); print(res.to_string(index=False))

# ---- deck_admissible_hist_v2.csv (histogram of the flat exhaustive scores) --
import os
if os.path.exists("admissible_scores_v2.npy"):
    sc = np.load("admissible_scores_v2.npy")
    # the exact nested baseline from the same kernel the search used (the csv rounds to 4 dp,
    # which moves the count by a dozen subsets at the boundary)
    _ns = {}; import sys as _sys; _argv = _sys.argv; _sys.argv = ["x", "1"]
    exec(open("exhaustive_subsets_v2.py").read().split("if __name__")[0], _ns); _sys.argv = _argv
    _base = sorted(_ns["POOL"].index(c) for c in ["cyto_IP10", "age", "sex"])
    b = float(np.mean(list(_ns["folds_for"](_base).values())))
    edges = np.arange(-0.6, 0.75, 0.05)
    h, _ = np.histogram(sc, bins=edges)
    hist = pd.DataFrame([{"bin_low": round(edges[i], 2), "bin_high": round(edges[i + 1], 2), "count": int(h[i]),
                          "above_baseline": bool(edges[i] >= b)} for i in range(len(h))])
    hist.to_csv("deck_admissible_hist_v2.csv", index=False)
    print("histogram: %d subsets, %d above %.4f" % (len(sc), int((sc > b).sum()), b)); print()

# ---- deck_direct_fold_v2.csv and deck_model_family_v2.csv are read off the v2 notebooks' outputs
pd.DataFrame([{"target": "A  within-study rank of y  (used)", "LOSO": 0.567, "SDY56": 0.43, "SDY180": 0.68, "SDY519": 0.60},
              {"target": "C  within-study standardised log y", "LOSO": 0.537, "SDY56": 0.45, "SDY180": 0.55, "SDY519": 0.60},
              {"target": "D  raw log y", "LOSO": 0.502, "SDY56": 0.45, "SDY180": 0.51, "SDY519": 0.54},
              {"target": "B  within-study centred log y", "LOSO": 0.495, "SDY56": 0.45, "SDY180": 0.49, "SDY519": 0.54}]
             ).to_csv("deck_direct_fold_v2.csv", index=False)
pd.DataFrame([("ridge (linear)", 0.567), ("elastic net (linear)", 0.559), ("ensemble (ridge+RF+GBM)", 0.499),
              ("kNN", 0.471), ("random forest", 0.451), ("SVR rbf", 0.401), ("gradient boosting", 0.360)],
             columns=["model_family", "LOSO"]).to_csv("deck_model_family_v2.csv", index=False)
print("\nwrote deck_*_v2.csv")

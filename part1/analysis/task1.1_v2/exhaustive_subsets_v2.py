"""Exhaustive predictor-subset search under the same nested LOSO used elsewhere.
VARIANT 2 (2026-09-08): SDY515 removed from the pool; reads feature_screen_v2.csv.
Same kernel as exhaustive_subsets.py. With three studies the row-sets are 3 outer
+ 6 inner = 9, and each fold has two inner studies for alpha selection.

Why this file exists: "nothing beats IP10 + age + sex" was previously supported
by nine hand-chosen configurations and three heuristic searches. This makes the
claim checkable by enumerating every subset up to a stated size.

Two questions, deliberately kept apart:

  FLAT    score every subset on all three folds and see whether any beats the
          baseline. Answers "does a better subset exist in this space?" -- but
          the winner's score is an extreme order statistic and does NOT
          generalise, so it is reported as a count, never as a score to quote.

  NESTED  redo the whole exhaustive search INSIDE each fold's two training
          studies, then apply that fold's winner to the held-out study.
          Answers the question that actually matters: "is searching worth it?"

Speed comes from precomputing one Gram matrix per row-set. The 9 row-sets
(3 outer training sets, 6 inner training sets) are fixed across subsets, so a
subset costs only a k-by-k solve.

usage:  python3 exhaustive_subsets_v2.py KMAX [START END]
"""
import sys, time, itertools, numpy as np, pandas as pd
sys.path.insert(0, "../data_preview")
import cmiflu as cf

ALPHAS = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
DROP_STUDY = ["SDY515"]                   # <- the one switch

screen = pd.read_csv("feature_screen_v2.csv")
KEEP = screen.loc[screen.verdict == "keep", "feature"].tolist()
y = cf.label("1.1"); table, _ = cf.build_feature_table(y)
train = table[table.is_flu_arm].copy()
train = train[~train.study_accession.isin(DROP_STUDY)].copy()
train["sex"] = (train.biological_sex == "Female").astype(float)
STUDIES = train.study_accession.value_counts().index.tolist()
study = train.study_accession.values
pct = lambda s: s.rank(pct=True)

POOL = [c for c in KEEP if c.startswith(("cyto_", "flow_", "sero_"))] + ["age", "sex"]
P = len(POOL)
M0 = np.column_stack([train.groupby("study_accession")[c].transform(pct) for c in POOL])   # NaN where missing

# How holes are filled. FILL=median (default): every hole is 0.5, the inert
# midpoint -- the control. FILL=mice: MICE refitted on each fold's TRAINING rows
# only (9 row-sets in total: 3 outer, 6 inner), so a held-out study never informs
# a fill; the per-column decision (12 columns MICE, 4 columns 0.5) comes from
# imputation_v2.ipynb via imputation_method_v2.csv. Added 2026-09-09.
import os
FILL = os.environ.get("FILL", "median")
ASSAY_IDX = [i for i, c in enumerate(POOL) if c.startswith("cyto_")]
if FILL == "mice":
    from sklearn.experimental import enable_iterative_imputer   # noqa: F401
    from sklearn.impute import IterativeImputer
    method = pd.read_csv("imputation_method_v2.csv", index_col=0).method
    HALF_IDX = [POOL.index(c) for c in method.index[method == "0.5"] if c in POOL]

def filled(train_mask):
    """The matrix a fold is allowed to see: holes filled using train_mask rows only."""
    if FILL != "mice":
        return np.nan_to_num(M0, nan=0.5)
    M = M0.copy()
    imp = IterativeImputer(max_iter=10, random_state=0).fit(M0[train_mask][:, ASSAY_IDX])
    M[:, ASSAY_IDX] = np.clip(imp.transform(M0[:, ASSAY_IDX]), 0, 1)
    for j in HALF_IDX:                                  # columns MICE cannot recover
        M[np.isnan(M0[:, j]), j] = 0.5
    return np.nan_to_num(M, nan=0.5)                    # age/sex have no holes; belt and braces
Y = train.groupby("study_accession").y.transform(pct).values
YT = train.y.values
TE = {s: (study == s) for s in STUDIES}

def rank1(v):
    o = v.argsort(); r = np.empty(len(v)); r[o] = np.arange(len(v)); return r

# Spearman against a fixed truth vector reduces to a dot product once the truth
# side is centred and normalised, so precompute that half per study.
RY = {}
for s in STUDIES:
    r = rank1(YT[TE[s]]); r -= r.mean(); RY[s] = r / np.linalg.norm(r)

def prep(mask):
    """Gram matrix and cross-product for one training row-set, centred, plus the
    filled matrix that row-set is allowed to see (used again to score its held-out rows)."""
    M = filled(mask)
    Xc = M[mask] - M[mask].mean(0)
    yc = Y[mask] - Y[mask].mean()
    return M[mask].mean(0), Xc.T @ Xc, Xc.T @ yc, M

OUT, INN = {}, {}
for s in STUDIES:
    OUT[s] = prep(~TE[s])
    for i in STUDIES:
        if i != s: INN[(s, i)] = prep(~TE[s] & ~TE[i])

EYE = np.eye(P)
def score(mu, G, b, cols, ev, s, M):
    w = np.linalg.solve(G + ALPHA_ * EYE[np.ix_(cols, cols)], b)
    p = (M[ev][:, cols] - mu[cols]) @ w
    r = rank1(p); r -= r.mean(); n = np.linalg.norm(r)
    return 0.0 if n == 0 else float(r @ RY[s]) / n

def folds_for(cols, restrict=None):
    """Nested LOSO. restrict=None -> all three folds."""
    global ALPHA_
    res = {}
    for s in (restrict or STUDIES):
        mu, G, b, Ms = OUT[s]
        Gs, bs = G[np.ix_(cols, cols)], b[cols]
        best, ba = -9.0, ALPHAS[0]
        for a in ALPHAS:
            tot = 0.0
            for i in STUDIES:
                if i == s: continue
                mu2, G2, b2, M2 = INN[(s, i)]
                ALPHA_ = a
                tot += score(mu2, G2[np.ix_(cols, cols)], b2[cols], cols, TE[i], i, M2)
            if tot > best: best, ba = tot, a
        ALPHA_ = ba
        res[s] = score(mu, Gs, bs, cols, TE[s], s, Ms)
    return res

if __name__ == "__main__":
    KMAX = int(sys.argv[1])
    subs = [list(c) for r in range(1, KMAX + 1) for c in itertools.combinations(range(P), r)]
    if len(sys.argv) > 3:
        subs = subs[int(sys.argv[2]):int(sys.argv[3])]
    print("pool %d columns, %d subsets up to size %d" % (P, len(subs), KMAX), flush=True)
    t0 = time.time()
    rows = []
    for n, cols in enumerate(subs):
        f = folds_for(cols)
        v = list(f.values())
        rows.append((" + ".join(POOL[c] for c in cols), len(cols),
                     round(float(np.mean(v)), 4), round(min(v), 4)))
        if n and n % 20000 == 0:
            print("  %d/%d  %.0fs  (%.0f/s)" % (n, len(subs), time.time() - t0,
                                                n / (time.time() - t0)), flush=True)
    el = time.time() - t0
    df = pd.DataFrame(rows, columns=["features", "p", "LOSO_3", "worst_fold"])
    df.sort_values("LOSO_3", ascending=False).to_csv("exhaustive_subsets_v2.csv", index=False)
    print("done: %d subsets in %.0fs  (%.0f/s)" % (len(df), el, len(df) / el))

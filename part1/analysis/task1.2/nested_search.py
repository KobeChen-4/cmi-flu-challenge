"""Flat versus nested subset search for task 1.2, the same question task 1.1 asks.

FLAT   every one of the 1,023 subsets is scored on both folds and the scores are
       ranked. It answers: does anything LOOK better than the baseline? The catch is
       that the two studies which chose the winner are the two that scored it.

NESTED for each fold the whole search is re-run on the TRAINING study alone, scored
       by a 5-fold split inside that study; the winner is then scored on the held-out
       study, which took no part in choosing it. It answers the question the
       competition actually asks: if we searched and shipped the winner, what would a
       new study see?

Writes deck_nested_search.csv. Run: python3 nested_search.py
"""
import sys
sys.path.insert(0, "../data_preview")
import itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

SEED, INNER_SPLITS = 0, 5
ALPHAS = [0.1, 1, 10, 100, 1000]
MONO = "flow_Classical_monocytes"
SUBMITTED = (MONO, "age", "sex")

train = pd.read_csv("task1.2_integrated.csv")
train = train[train.include_in_training].copy().reset_index(drop=True)
train["sex"] = (train.biological_sex == "Female").astype(float)
STUDIES = sorted(train.study_accession.unique())
STUDY, Y_RAW = train.study_accession.values, train.y.values
FEATURES = [MONO, "flow_CD4_T_cells", "flow_CD8_T_cells", "flow_Conventional_DCs",
            "flow_T_cells", "flow_Tfh__CXCR5plus_CD4_T_cells",
            "flow_Th1_CXCR3plus_CD4_T_cells", "sero_hai_H1N1_A_California_7_2009",
            "age", "sex"]
COL = {f: i for i, f in enumerate(FEATURES)}
pct = lambda v: pd.Series(v).rank(pct=True).values
block = lambda rows: np.column_stack([pct(train.loc[rows, f].values) for f in FEATURES])

by = train.groupby("study_accession")
RANKS = np.column_stack([by[f].transform(lambda s: s.rank(pct=True)).values for f in FEATURES])
YRANK = by.y.transform(lambda s: s.rank(pct=True)).values

# Inner folds live entirely inside the training study, and each one re-ranks its own
# rows: ranking the whole study once would let the fitted rows see the validation rows.
INNER = {}
for held in STUDIES:
    pool = np.where(STUDY != held)[0]
    for k, (fi, vi) in enumerate(KFold(INNER_SPLITS, shuffle=True, random_state=SEED).split(pool)):
        fr, vr = pool[fi], pool[vi]
        INNER[(held, k)] = (block(fr), pct(Y_RAW[fr]), block(vr), Y_RAW[vr])

score = lambda p, t: np.nan if np.ptp(p) == 0 else spearmanr(p, t)[0]
SUBSETS = [c for r in range(1, len(FEATURES) + 1)
           for c in itertools.combinations(range(len(FEATURES)), r)]
print("features %d   subsets %d   held-out studies %s" % (len(FEATURES), len(SUBSETS), STUDIES))

B0 = float(np.mean([spearmanr(train[STUDY == s][MONO], train[STUDY == s].y)[0] for s in STUDIES]))
print("B0, the donor's own baseline ordering: %+.4f" % B0)

rows, best_inner = [], {}
for held in STUDIES:
    inner = [INNER[(held, k)] for k in range(INNER_SPLITS)]
    tr, te = STUDY != held, STUDY == held
    best = (-np.inf, None, None)
    for cols in SUBSETS:
        cols = list(cols)
        ba, bs = ALPHAS[0], -np.inf
        for a in ALPHAS:
            s = [np.nan_to_num(score(Ridge(alpha=a).fit(Xf[:, cols], yf).predict(Xv[:, cols]), yv))
                 for Xf, yf, Xv, yv in inner]
            if np.mean(s) > bs:
                bs, ba = np.mean(s), a
        if bs > best[0]:
            best = (bs, cols, ba)
    inner_score, cols, alpha = best
    p = Ridge(alpha=alpha).fit(RANKS[tr][:, cols], YRANK[tr]).predict(RANKS[te][:, cols])
    held_out = score(p, Y_RAW[te])
    best_inner[held] = dict(held_out_study=held, winner=" + ".join(FEATURES[c] for c in cols),
                            n_features=len(cols), alpha=alpha,
                            inner_score=round(float(inner_score), 4),
                            score_on_held_out=round(float(held_out), 4))
    print("\nheld out %s: the search on the other study alone picks" % held)
    print("   %s   (alpha %g, inner score %+.4f)"
          % (" + ".join(FEATURES[c] for c in cols), alpha, inner_score))
    print("   scored on %s, which took no part in choosing it: %+.4f" % (held, held_out))

nested_mean = float(np.mean([v["score_on_held_out"] for v in best_inner.values()]))
print("\nNESTED mean over the two folds: %+.4f" % nested_mean)

sweep = pd.read_csv("task1.2_subset_sweep.csv")
flat_best = sweep.loc[sweep["mean"].idxmax()]
sub = sweep[sweep.features == " + ".join(f.replace("flow_", "").replace("sero_hai_", "")
                                         for f in SUBMITTED)]
if not len(sub):
    sub = sweep[sweep.features.str.contains("Classical_monocytes") &
                sweep.features.str.contains("age") & sweep.features.str.contains("sex") &
                (sweep.n_features == 3)]
submitted_flat = float(sub["mean"].iloc[0])
above_b0 = int((sweep["mean"] > B0).sum())
above_sub = int((sweep["mean"] > submitted_flat).sum())
print("\nFLAT, from task1.2_subset_sweep.csv (%d subsets)" % len(sweep))
print("   beat B0 (%+.4f):                  %d of %d  (%.1f%%)"
      % (B0, above_b0, len(sweep), 100 * above_b0 / len(sweep)))
print("   beat the submitted subset (%+.4f): %d of %d  (%.1f%%)"
      % (submitted_flat, above_sub, len(sweep), 100 * above_sub / len(sweep)))
print("   flat winner: %s  %+.4f" % (flat_best.features, flat_best["mean"]))

out = pd.DataFrame([
    dict(quantity="B0, donor's own baseline", value=round(B0, 4), note="nothing fitted"),
    dict(quantity="submitted subset, FLAT", value=round(submitted_flat, 4),
         note="monocyte + age + sex, scored on both folds"),
    dict(quantity="flat winner", value=round(float(flat_best["mean"]), 4),
         note=str(flat_best.features)),
    dict(quantity="subsets beating B0, FLAT", value=above_b0, note="of %d" % len(sweep)),
    dict(quantity="subsets beating the submitted subset, FLAT", value=above_sub,
         note="of %d" % len(sweep)),
    dict(quantity="NESTED mean", value=round(nested_mean, 4),
         note="winner chosen without the scoring study"),
] + list(best_inner.values()))
out.to_csv("deck_nested_search.csv", index=False)
print("\nwrote deck_nested_search.csv")

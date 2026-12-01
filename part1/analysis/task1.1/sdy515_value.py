"""Does keeping SDY515 in the TRAINING pool help or hurt the other folds?

The procedural reasons for keeping it (no clean threshold, circularity, sample
size) are weak. This is the substantive test: hold out each of the other three
studies in turn and fit twice -- once with SDY515 among the training studies,
once without it. If SDY515 carries usable signal, the with-version wins.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "../data_preview")
import cmiflu as cf
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

ALPHAS = [0.1, 1, 10, 100, 1000]
F = ["cyto_IP10", "age", "sex"]
y = cf.label("1.1"); t, _ = cf.build_feature_table(y)
tr = t[t.is_flu_arm].copy(); tr["sex"] = (tr.biological_sex == "Female").astype(float)
pct = lambda s: s.rank(pct=True)
X = np.column_stack([tr.groupby("study_accession")[c].transform(pct) for c in F])
Y = tr.groupby("study_accession").y.transform(pct).values
st = tr.study_accession.values
YT = tr.y.values

def fit_score(train_mask, test_mask, inner_pool):
    best, ba = -9, ALPHAS[0]
    for a in ALPHAS:
        sc = []
        for i in inner_pool:
            im = st == i; itr = train_mask & ~im
            if im.sum() < 8 or itr.sum() < 20: continue
            m = Ridge(alpha=a).fit(X[itr], Y[itr])
            sc.append(spearmanr(m.predict(X[im]), YT[im])[0])
        if sc and np.mean(sc) > best: best, ba = np.mean(sc), a
    m = Ridge(alpha=ba).fit(X[train_mask], Y[train_mask])
    return spearmanr(m.predict(X[test_mask]), YT[test_mask])[0], ba

rows = []
for held in ["SDY56", "SDY180", "SDY519"]:
    te = st == held
    others = [s for s in ["SDY56","SDY180","SDY519"] if s != held]
    with_515    = ~te
    without_515 = ~te & (st != "SDY515")
    a, aa = fit_score(with_515, te, others + ["SDY515"])
    b, bb = fit_score(without_515, te, others)
    rows.append({"held out": held, "n": int(te.sum()),
                 "train WITH SDY515": round(a, 3), "train WITHOUT": round(b, 3),
                 "difference": round(a - b, 3)})
d = pd.DataFrame(rows)
print(d.to_string(index=False))
print("\nmean over the three folds:  with %+.3f   without %+.3f   difference %+.3f"
      % (d["train WITH SDY515"].mean(), d["train WITHOUT"].mean(), d["difference"].mean()))
d.to_csv("deck_sdy515_value.csv", index=False)

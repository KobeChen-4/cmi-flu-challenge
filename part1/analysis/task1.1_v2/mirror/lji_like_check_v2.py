"""How much of the baseline survives inside a cohort that looks like LJI? --
VARIANT 2 (2026-09-08), SDY515 removed.

2025LJI spans 24-59 with sd 8.8, while the training pool spans a much wider
range and two of the three remaining studies are elderly cohorts. If age's predictive power comes mainly from
contrasting young against old, it will not transport.

Restrict the training subjects to LJI's own age window and re-run the same LOSO.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "../data_preview")
import cmiflu as cf
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

ALPHAS = [0.1, 1, 10, 100, 1000]
DROP = ["SDY515"]                        # <- the one switch
y = cf.label("1.1"); table, _ = cf.build_feature_table(y)
tr = table[table.is_flu_arm].copy(); tr = tr[~tr.study_accession.isin(DROP)].copy(); tr["sex"] = (tr.biological_sex == "Female").astype(float)
people = cf.read("participants.tsv").drop_duplicates("participant_id").set_index("participant_id")
lji = people[people.study_accession == "2025LJI"]
LO, HI = lji.age.min(), lji.age.max()

def loso(df, feats):
    st = df.study_accession.values
    S = [s for s in df.study_accession.value_counts().index if (st == s).sum() >= 8]
    X = np.column_stack([df.groupby("study_accession")[c].transform(lambda v: v.rank(pct=True))
                         for c in feats])
    Y = df.groupby("study_accession").y.transform(lambda v: v.rank(pct=True)).values
    out = {}
    for s in S:
        te = st == s
        best, ba = -9, ALPHAS[0]
        for a in ALPHAS:
            inner = [spearmanr(Ridge(alpha=a).fit(X[~te & (st != i)], Y[~te & (st != i)])
                               .predict(X[st == i]), df.y[st == i])[0] for i in S if i != s]
            if np.mean(inner) > best: best, ba = np.mean(inner), a
        out[s] = spearmanr(Ridge(alpha=ba).fit(X[~te], Y[~te]).predict(X[te]), df.y[te])[0]
    return out

F = ["cyto_IP10", "age", "sex"]
print("LJI age window: %.0f - %.0f\n" % (LO, HI))
for name, df in [("all %d subjects" % len(tr), tr),
                 ("only subjects inside LJI's age window", tr[(tr.age >= LO) & (tr.age <= HI)])]:
    n_by = df.study_accession.value_counts()
    r = loso(df, F)
    print("%-38s n=%-4d %s" % (name, len(df), dict(n_by)))
    print("   per fold: " + "  ".join("%s %+.3f" % (k, v) for k, v in r.items()))
    print("   LOSO mean %+.4f\n" % np.mean(list(r.values())))

# how much does age alone carry, inside vs outside the window?
sub = tr[(tr.age >= LO) & (tr.age <= HI)]
for nm, df in [("all %d" % len(tr), tr), ("LJI-like window", sub)]:
    a = loso(df, ["age"]); i = loso(df, ["cyto_IP10"])
    print("%-18s age alone %+.4f   IP10 alone %+.4f"
          % (nm, np.mean(list(a.values())), np.mean(list(i.values()))))

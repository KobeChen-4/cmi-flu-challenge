"""Worked example for the deck: what the model outputs, and how it becomes a fold change.
VARIANT 2 (2026-09-08): SDY515 removed; alpha 1000 is what submission_v2.ipynb chose."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "../data_preview")
import cmiflu as cf
from scipy.stats import norm, pearsonr
from sklearn.linear_model import Ridge

DROP = ["SDY515"]                        # <- the one switch
FEATURES = ["cyto_IP10", "age", "sex"]
y = cf.label("1.1"); table, _ = cf.build_feature_table(y)
train = table[table.is_flu_arm].copy(); train = train[~train.study_accession.isin(DROP)].copy(); train["sex"] = (train.biological_sex == "Female").astype(float)
people = cf.read("participants.tsv").drop_duplicates("participant_id").set_index("participant_id")
lji = people[people.study_accession == "2025LJI"].copy()
lji["sex"] = (lji.biological_sex == "Female").astype(float)
lji = lji.join(cf.wide("2025LJI_cytokine.tsv", ["analyte"], "cyto")[["cyto_IP10"]])
pct = lambda s: s.rank(pct=True)

Xtr = np.column_stack([train.groupby("study_accession")[c].transform(pct) for c in FEATURES])
Ytr = train.groupby("study_accession").y.transform(pct).values
Xlji = np.column_stack([lji[c].rank(pct=True) for c in FEATURES])
m = Ridge(alpha=1000).fit(Xtr, Ytr)
sc = m.predict(Xlji)

# --- beta, exactly as submission.ipynb does it -----------------------------
tr = train.copy()
tr["Pre-vacc"] = tr["cyto_IP10"]
lg = np.log
tr["lpre_c"] = lg(tr["Pre-vacc"]) - tr.groupby("study_accession")["Pre-vacc"].transform(lambda s: lg(s).mean())
tr["ly_c"]   = lg(tr.y)          - tr.groupby("study_accession").y.transform(lambda s: lg(s).mean())
BETA = float(np.polyfit(tr.lpre_c, tr.ly_c, 1)[0])
per = [(s, len(g), round(float(np.polyfit(g.lpre_c, g.ly_c, 1)[0]), 3)) for s, g in tr.groupby("study_accession")]
print("PER-STUDY SLOPES (diagnostic) and the pooled within-study fit")
for s, n, b in sorted(per, key=lambda r: r[2]): print("   %-8s n=%-3d b = %+.3f" % (s, n, b))
print("   %-8s n=%-3d b = %+.3f   <- ONE line through all %d centred points" % ("POOLED", len(tr), BETA, len(tr)))
print("   Pearson %+.3f" % pearsonr(tr.ly_c, tr.lpre_c)[0])

CENTRE = float(np.median(train.y.values))
lp = np.log(lji.cyto_IP10.values); SD_LJI = float((lp - lp.mean()).std(ddof=1))
SPREAD = abs(BETA) * SD_LJI
rank = sc.argsort().argsort()
z = norm.ppf((rank + 0.5) / len(sc))
submit = CENTRE * np.exp(SPREAD * z)
print("\nCENTRE %.3f | mean %.3f | sd(log LJI baseline) %.3f | SPREAD %.3f | submitted %.2f-%.2f"
      % (CENTRE, train.y.mean(), SD_LJI, SPREAD, submit.min(), submit.max()))

d = pd.DataFrame({"IP10": lji.cyto_IP10.values, "age": lji.age.values,
                  "score": np.round(sc, 4), "rank": rank + 1,
                  "percentile": np.round(100*(rank + 0.5)/len(sc), 1),
                  "z": np.round(z, 3), "submitted_fold": np.round(submit, 3)}).sort_values("rank")
print("\nWORKED EXAMPLE -- five of the 40 LJI donors")
print(d.iloc[[0, 9, 19, 29, 39]].to_string(index=False))
print("\nscore range across the 40: %.4f to %.4f  (a spread of %.4f)" % (sc.min(), sc.max(), sc.max()-sc.min()))
d.to_csv("deck_step2_worked_v2.csv", index=False)
pd.DataFrame(per + [("POOLED", len(tr), round(BETA,3))],
             columns=["study","n","beta"]).to_csv("deck_beta_per_study_v2.csv", index=False)

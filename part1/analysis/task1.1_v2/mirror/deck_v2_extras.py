"""Small measured facts quoted on the v2 slides (SDY515 removed), 2026-09-08.
v1 computed these ad hoc; they are collected here so the v2 numbers are traceable."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "../data_preview")
import cmiflu as cf

DROP = ["SDY515"]
y = cf.label("1.1"); table, _ = cf.build_feature_table(y)
train = table[table.is_flu_arm].copy()
train = train[~train.study_accession.isin(DROP)].copy()
lg = np.log

# 1. the two extreme donors and their share of the squared error of centred log y
ly_c = lg(train.y) - train.groupby("study_accession").y.transform(lambda s: lg(s).mean())
z = ly_c / ly_c.std(ddof=1)
sq = ly_c ** 2
top2 = sq.sort_values(ascending=False).index[:2]
print("extreme donors:", [(i, round(train.y[i], 3), round(z[i], 2)) for i in top2])
print("share of squared error carried by those two: %.0f%% of %d subjects" % (100 * sq[top2].sum() / sq.sum(), len(train)))

# 2. CENTRE: median vs mean, and how much the 51-fold donor inflates the mean
med, mean = float(np.median(train.y)), float(train.y.mean())
without = train.y.drop(train.y.idxmax())
print("CENTRE median %.3f  mean %.3f  mean without the largest donor %.3f (inflated %.0f%%)  median without %.3f (moves %.1f%%)"
      % (med, mean, without.mean(), 100 * (mean / without.mean() - 1), without.median(), 100 * abs(med / without.median() - 1)))

# 3. the within-study slope for every cytokine with baseline and day 1
cyt = cf.read("publicData_cytokine.tsv")
cyt = cyt[cyt.participant_id.isin(train.index)]
rows = []
for a, g in cyt.groupby("analyte"):
    w = g.pivot_table(index="participant_id", columns="timepoint", values="value")
    if "Pre-vacc" not in w or "1" not in w:        # timepoints are "0", "1", "Pre-vacc"
        continue
    w = w[["Pre-vacc", "1"]].dropna().rename(columns={"1": "D1"})
    w = w[(w > 0).all(axis=1)]
    w["study"] = train.study_accession.reindex(w.index)
    if len(w) < 10 or w.study.nunique() < 2:
        continue
    lp = lg(w["Pre-vacc"]) - w.groupby("study")["Pre-vacc"].transform(lambda s: lg(s).mean())
    lyy = lg(w["D1"] / w["Pre-vacc"]) - w.groupby("study").apply(lambda d: lg(d["D1"] / d["Pre-vacc"]).mean()).reindex(w.study).values
    rows.append({"analyte": a, "n": len(w), "beta": float(np.polyfit(lp, lyy, 1)[0])})
sl = pd.DataFrame(rows).sort_values("beta")
print("\ncytokines with a within-study slope: %d, negative for %d, median %.3f, IP10 %.3f"
      % (len(sl), (sl.beta < 0).sum(), sl.beta.median(), sl.loc[sl.analyte == "IP10", "beta"].iloc[0]))

# 4. beta by subgroup (the instability quoted on the sensitivity slide)
tr = train.copy()
tr["lpre_c"] = lg(tr.cyto_IP10) - tr.groupby("study_accession").cyto_IP10.transform(lambda s: lg(s).mean())
tr["ly_c"] = ly_c
b = lambda d: float(np.polyfit(d.lpre_c, d.ly_c, 1)[0])
tr["age_t"] = pd.qcut(tr.age, 3, labels=["young", "middle", "oldest"])
print("\nbeta overall %+.3f" % b(tr))
print("by age tertile:", {k: round(b(g), 3) for k, g in tr.groupby("age_t", observed=True)})
print("by sex:", {k: round(b(g), 3) for k, g in tr.groupby("biological_sex")})
tr["half"] = np.where(tr.lpre_c < tr.lpre_c.median(), "low", "high")
print("by baseline half:", {k: round(b(g), 3) for k, g in tr.groupby("half")})
q = np.polyfit(tr.lpre_c, tr.ly_c, 2); l1 = np.polyfit(tr.lpre_c, tr.ly_c, 1)
rss = lambda c: float(((tr.ly_c - np.polyval(c, tr.lpre_c)) ** 2).sum())
print("quadratic term %+.3f, RSS improvement %.1f%%" % (q[0], 100 * (1 - rss(q) / rss(l1))))

# 5. how much of the within-study variance of log y the baseline explains
r2 = np.corrcoef(tr.lpre_c, tr.ly_c)[0, 1] ** 2
print("\nwithin-study R^2 of log y on log baseline: %.3f  -> %.0f%% unexplained by baseline" % (r2, 100 * (1 - r2)))

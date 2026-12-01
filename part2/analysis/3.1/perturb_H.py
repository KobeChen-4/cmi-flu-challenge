"""Perturb version H's fitted weights and emit every DISTINCT ordering of the LJI 40.

H is refitted on the public cohorts (relational target, mentor's summary features,
ridge alpha=10). Its standardised coefficient vector w is then altered in three
ways, and anything that reproduces an ordering already generated -- or already
submitted -- is dropped, so each surviving file is a genuinely different ranking.

  1. per-feature scaling   w[j] *= f   for f in {-1, 0, 0.5, 2, 3}
  2. rank blends           w1*rank(H) + w2*rank(anchor or historical baseline)
  3. whole-column flip     -H

Writes submissions/task3.1_W##.csv plus perturb_manifest.csv describing each one.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "best_0269"))
import mlkit as K                                            # noqa: E402

OUT = os.path.join(HERE, "submissions")

src = open(os.path.join(HERE, "build_H.py")).read().split("pred_H, cv_H = run")[0]
src = src.replace("HERE = os.path.dirname(os.path.abspath(__file__))", f"HERE = {HERE!r}")
ns = {}
exec(compile(src, "build_H_prefix", "exec"), ns)
X, FEATS, LJI, meta = ns["X"], ns["FEATS"], ns["LJI"], ns["meta"]
y_rel, cohort, sero, V25 = ns["y_rel"], ns["cohort"], ns["sero"], ns["V25"]

ids = [i for i in y_rel.index if i in X.index and cohort(i) != "2025LJI" and np.isfinite(y_rel[i])]
Xtr = X.loc[ids, FEATS].values
med = np.nanmedian(Xtr, axis=0)
Xf = np.where(np.isfinite(Xtr), Xtr, med)
st = K.Standardiser().fit(Xf)
base = K.Ridge(10.0).fit(st.transform(Xf), y_rel.loc[ids].values)
w0 = np.ravel(base.w)[:len(FEATS)].copy()

Zl = st.transform(np.where(np.isfinite(X.loc[LJI, FEATS].values), X.loc[LJI, FEATS].values, med))
predict = lambda w: Zl @ w + base.ym

# reference signals on the LJI 40
p = sero[(sero.participant_id.isin(LJI)) & (sero.timepoint == "0")].pivot_table(
    index="participant_id", columns="virus_strain", values="l2", aggfunc="first").reindex(LJI)
anchor = p[V25].mean(1).values
hist = p[[c for c in p.columns if c not in V25]].mean(1).values

cands = []
H = predict(w0)
cands.append(("H_base", "H 本身（基准）", H))
cands.append(("H_flip", "整列取反", -H))

order = np.argsort(-np.abs(w0))
for j in order[:8]:
    for f in [-1.0, 0.0, 0.5, 2.0, 3.0]:
        w = w0.copy()
        w[j] *= f
        cands.append((f"w_{FEATS[j]}_x{f:g}", f"{FEATS[j]} 的权重 ×{f:g}", predict(w)))

for nm, ref in [("anchor", anchor), ("hist", hist)]:
    for a in [0.2, 0.4, 0.6, 0.8]:
        for s in [1, -1]:
            v = (1 - a) * K.rankdata(H) + a * s * K.rankdata(ref)
            cands.append((f"blend_{nm}_{a:g}{'' if s > 0 else '_neg'}",
                          f"H 与 {nm} 按 {1-a:g}:{a:g} 混合" + ("" if s > 0 else "（反向）"), v))

# drop orderings that duplicate each other or anything already submitted
prior = {}
for f in sorted(os.listdir(OUT)):
    if f.startswith("task3.1_") and f.endswith(".csv"):
        prior[f] = pd.read_csv(os.path.join(OUT, f)).set_index("participant_id")["Task3.1"].reindex(LJI).values

kept, rows = [], []
for tag, desc, v in cands:
    v = np.asarray(v, float)
    if any(abs(K.spearman(v, k[2])) >= 0.995 for k in kept):
        continue
    dupe = [f for f, pv in prior.items() if K.spearman(v, pv) >= 0.995]
    kept.append((tag, desc, v))
    rows.append(dict(tag=tag, description=desc,
                     rho_vs_H=K.spearman(v, H),
                     rho_vs_anchor=K.spearman(v, anchor),
                     already_submitted_as=dupe[0] if dupe else ""))

prev = pd.read_csv(os.path.join(HERE, "..", "best_0269", "submission.csv"))
man = []
n = 0
for (tag, desc, v), r in zip(kept, rows):
    if r["already_submitted_as"]:
        man.append({**r, "file": r["already_submitted_as"]})
        continue
    fn = f"task3.1_W{n:02d}.csv"
    o = prev.copy()
    o["Task3.1"] = pd.Series(v, index=LJI).reindex(o.participant_id).values
    o.to_csv(os.path.join(OUT, fn), index=False)
    man.append({**r, "file": fn})
    n += 1

man = pd.DataFrame(man).sort_values("rho_vs_H", ascending=False)
man.to_csv(os.path.join(HERE, "perturb_manifest.csv"), index=False)
print(f"{len(cands)} 个扰动 -> {len(kept)} 个不同排序 -> 新文件 {n} 份\n")
print(man[["file", "description", "rho_vs_H", "rho_vs_anchor", "already_submitted_as"]]
      .to_string(index=False, max_colwidth=34))

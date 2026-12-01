"""What is version H actually using, and why does its un-reversed direction score
differently from every earlier column?"""
import os
import sys
import runpy
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "best_0269"))
import mlkit as K                                            # noqa: E402

src = open(os.path.join(HERE, "build_H.py")).read().split("pred_H, cv_H = run")[0]
src = src.replace('HERE = os.path.dirname(os.path.abspath(__file__))', f'HERE = {HERE!r}')
ns = {}
exec(compile(src, "build_H_prefix", "exec"), ns)
X, FEATS, LJI, meta = ns["X"], ns["FEATS"], ns["LJI"], ns["meta"]
y_rel, y_fix, cohort, sero = ns["y_rel"], ns["y_fix"], ns["cohort"], ns["sero"]

ids = [i for i in y_rel.index if i in X.index and cohort(i) != "2025LJI" and np.isfinite(y_rel[i])]
print("特征覆盖率 (%)                 训练3314    LJI40")
for c in FEATS:
    print(f"  {c:18s} {100*X.loc[ids,c].notna().mean():10.1f} {100*X.loc[LJI,c].notna().mean():8.1f}")

# refit on everything, read the standardised coefficients
Xtr = X.loc[ids, FEATS].values
med = np.nanmedian(Xtr, axis=0)
Xf = np.where(np.isfinite(Xtr), Xtr, med)
st = K.Standardiser().fit(Xf)
m = K.Ridge(10.0).fit(st.transform(Xf), y_rel.loc[ids].values)
co = pd.Series(np.ravel(m.w)[:len(FEATS)], index=FEATS).sort_values(key=abs, ascending=False)
print("\nridge 标准化系数（绝对值排序）:")
print(co.round(3).to_string())

Xl = np.where(np.isfinite(X.loc[LJI, FEATS].values), X.loc[LJI, FEATS].values, med)
pred = m.predict(st.transform(Xl))

# what does H's LJI ordering actually track?
V25 = ns["V25"]
l = sero[(sero.participant_id.isin(LJI)) & (sero.timepoint == "0")]
p = l.pivot_table(index="participant_id", columns="virus_strain", values="l2", aggfunc="first").reindex(LJI)
anchor = p[V25].mean(1).values
hist = p[[c for c in p.columns if c not in V25]].mean(1).values
print("\nH 在 LJI 上的预测与各量的 spearman:")
for nm, v in [("三株 anchor D0", anchor), ("历史株 D0", hist),
              ("b_gm_all", X.loc[LJI, "b_gm_all"].values),
              ("b_gm_nonvax", X.loc[LJI, "b_gm_nonvax"].values),
              ("b_frac_prot", X.loc[LJI, "b_frac_prot"].values),
              ("b_sd", X.loc[LJI, "b_sd"].values),
              ("age", X.loc[LJI, "age"].values)]:
    ok = np.isfinite(v)
    print(f"  {nm:16s} {K.spearman(pred[ok], v[ok]):+.3f}")

"""Does the baseline anchor carry the ranking, and how much model should ride on it?

Run entirely inside the external PLOS cohort (Berber & Ross 2026, S4 Table,
2024-25 season, n=203), because it is the only data where all three 2025 vaccine
strains were measured at both D0 and D28 on the same people. That makes a clean
Control Model 2 possible: rank people by the day-0 geometric mean over the three
target strains.

  anchor   = mean log2 D0 over the three 2025 vaccine strains (Control Model 2)
  model    = ridge on the 10 day-0 strains the LJI 40 also have, + age + sex
  blend(w) = w * rank(anchor) + (1-w) * rank(model)

Scored by 5-fold CV against the TRUE three-strain day-28 geometric mean.
"""
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "best_0269"))
import mlkit as K                                            # noqa: E402

ALPHA, SEED, NFOLD, NREP = 10.0, 0, 5, 20

AUS = "Vic B/Austria/1359417/2021"
VIC = "H1N1 A/Victoria/4897/2022"
DC = "H3N2 A/District Of Columbia/27/2023_MDCK"
V25 = [VIC, DC, AUS]

# every day-0 strain that BOTH the external cohort and the LJI 40 have.
# The last two are the ones the public training set could never supply.
PANEL10 = ["H1N1 A/Brisbane/2/2018", "H1N1 A/California/7/2009",
           "H1N1 A/Victoria/2570/2019", "H3N2 A/Darwin/9/2021",
           "H3N2 A/Tasmania/503/2020", AUS, "Vic B/Colorado/6/2017",
           "Vic B/Washington/2/2019", VIC, DC]
PANEL8 = PANEL10[:8]

ext = pd.read_csv(os.path.join(HERE, "external_hai.csv"))
ext = ext[ext.season == "2024-2025"].reset_index(drop=True)

s6 = pd.read_excel(os.path.join(HERE, "external", "pone.0347314.s006.xlsx"),
                   sheet_name="UGA9_2024_2025", header=2)
s6 = s6.rename(columns={s6.columns[0]: "ID"})
norm = lambda s: re.sub(r"^([A-Za-z]+)\d+-", r"\1-", str(s).strip())
ext["male"] = ext.subject.map(norm).map(
    dict(zip(s6.ID.map(norm), s6.Gender.astype(str).str.strip()))).map({"M": 1.0, "F": 0.0})

D0 = np.log2(ext[[f"{s}__d0" for s in PANEL10]].values)
DEMO = np.column_stack([ext.age.values, ext.male.values])
y = np.nanmean(np.log2(ext[[f"{s}__d28" for s in V25]].values), axis=1)
anchor = np.nanmean(np.log2(ext[[f"{s}__d0" for s in V25]].values), axis=1)
n = len(ext)


def fit_predict(Xa, ya, Xb):
    st = K.Standardiser().fit(Xa)
    Xa, Xb = st.transform(Xa), st.transform(Xb)
    mu = np.nanmean(Xa[np.isfinite(Xa).all(1)], axis=0)
    Xa = np.where(np.isfinite(Xa), Xa, mu)
    Xb = np.where(np.isfinite(Xb), Xb, mu)
    return K.Ridge(ALPHA).fit(Xa, ya).predict(Xb)


FEATS = {
    "8 strains + age + sex   (what version C used)": np.column_stack([D0[:, :8], DEMO]),
    "10 strains + age + sex  (adds Victoria & DC D0)": np.column_stack([D0, DEMO]),
    "10 strains only": D0,
    "anchor only (Control Model 2)": anchor.reshape(-1, 1),
}
WS = np.round(np.arange(0, 1.0001, 0.1), 2)

rows = []
for name, X in FEATS.items():
    acc = {w: [] for w in WS}
    for rep in range(NREP):
        rng = np.random.default_rng(SEED + rep)
        folds = np.array_split(rng.permutation(n), NFOLD)
        pm, pa, yy = [], [], []
        for te in folds:
            trn = np.setdiff1d(np.arange(n), te)
            pm.append(K.rankdata(fit_predict(X[trn], y[trn], X[te])))
            pa.append(K.rankdata(anchor[te]))
            yy.append(y[te])
        for w in WS:
            r = [K.spearman(w * a + (1 - w) * m, t) for m, a, t in zip(pm, pa, yy)]
            acc[w].append(np.mean(r))
    for w in WS:
        rows.append(dict(features=name, w=w, rho=np.mean(acc[w]), sd=np.std(acc[w])))

res = pd.DataFrame(rows)
piv = res.pivot(index="w", columns="features", values="rho")
print("blend weight w on the anchor (rows) x feature set (columns), 5-fold x 20 repeats\n")
print(piv.round(3).to_string())
print("\nbest w per feature set:")
for c in piv.columns:
    w = piv[c].idxmax()
    print(f"  {c:48s} w={w:.1f}  rho={piv[c].max():+.3f}   (w=0 {piv[c].iloc[0]:+.3f}, w=1 {piv[c].iloc[-1]:+.3f})")

res.to_csv(os.path.join(HERE, "anchor_scan.csv"), index=False)

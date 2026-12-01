"""F and G -- external-trained, no anchor blending.

  F  11 day-0 strains + age + sex, plain ridge (the w=0 version of D)
  G  the 8 day-0 strains that are NOT target strains, + age + sex

G exists to test the pattern the leaderboard keeps showing: on the LJI 40, the
more weight a column puts on the three target strains' own day-0 titres, the
worse it scores. G is the extreme opposite of E -- the target strains are
excluded from the features entirely.

Both output log2-scale predictions (usable for the RMSE track once un-reversed).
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

DATA = os.path.join(HERE, "..", "..", "data", "cmi-flu-invited-prediction-challenge-part-2")
OUT = os.path.join(HERE, "submissions")
ALPHA, SEED, NFOLD, NREP = 10.0, 0, 5, 20

AUS = "Vic B/Austria/1359417/2021"
VIC = "H1N1 A/Victoria/4897/2022"
DC = "H3N2 A/District Of Columbia/27/2023_MDCK"
V25 = [VIC, DC, AUS]
PANEL11 = ["H1N1 A/Brisbane/2/2018", "H1N1 A/California/7/2009",
           "H1N1 A/Victoria/2570/2019", VIC, "H3N2 A/Darwin/9/2021", DC,
           "H3N2 A/Massachusetts/18/2022_MDCK", "H3N2 A/Tasmania/503/2020",
           AUS, "Vic B/Colorado/6/2017", "Vic B/Washington/2/2019"]
NONTARGET = [i for i, s in enumerate(PANEL11) if s not in V25]

ext = pd.read_csv(os.path.join(HERE, "external_hai.csv"))
ext = ext[ext.season == "2024-2025"].reset_index(drop=True)
s6 = pd.read_excel(os.path.join(HERE, "external", "pone.0347314.s006.xlsx"),
                   sheet_name="UGA9_2024_2025", header=2)
s6 = s6.rename(columns={s6.columns[0]: "ID"})
norm = lambda s: re.sub(r"^([A-Za-z]+)\d+-", r"\1-", str(s).strip())
ext["male"] = ext.subject.map(norm).map(
    dict(zip(s6.ID.map(norm), s6.Gender.astype(str).str.strip()))).map({"M": 1.0, "F": 0.0})

E0 = np.log2(ext[[f"{s}__d0" for s in PANEL11]].values)
EDEMO = np.column_stack([ext.age.values, ext.male.values])
y = np.nanmean(np.log2(ext[[f"{s}__d28" for s in V25]].values), axis=1)

rd = lambda f: pd.read_csv(os.path.join(DATA, f), sep="\t", dtype=str)
ser = rd("2025LJI_serology.tsv")
ser["v"] = pd.to_numeric(ser.value, errors="coerce")
ser = ser[(ser.assay == "hai") & (ser.timepoint == "0") & (ser.v > 0)]
meta = rd("participants.tsv").set_index("participant_id")
lji = sorted(meta.index[meta.study_accession == "2025LJI"])
L0 = np.log2(ser.pivot_table(index="participant_id", columns="virus_strain",
                             values="v", aggfunc="first").reindex(index=lji,
                                                                  columns=PANEL11).values)
LDEMO = np.column_stack([pd.to_numeric(meta.loc[lji, "age"], errors="coerce").values,
                         (meta.loc[lji, "biological_sex"] == "Male").astype(float).values])


def fit_predict(Xa, ya, Xb):
    st = K.Standardiser().fit(Xa)
    Xa, Xb = st.transform(Xa), st.transform(Xb)
    mu = np.nanmean(Xa[np.isfinite(Xa).all(1)], axis=0)
    return K.Ridge(ALPHA).fit(np.where(np.isfinite(Xa), Xa, mu), ya).predict(
        np.where(np.isfinite(Xb), Xb, mu))


def cv(X):
    out = []
    for rep in range(NREP):
        rng = np.random.default_rng(SEED + rep)
        r = []
        for te in np.array_split(rng.permutation(len(X)), NFOLD):
            trn = np.setdiff1d(np.arange(len(X)), te)
            r.append(K.spearman(fit_predict(X[trn], y[trn], X[te]), y[te]))
        out.append(np.mean(r))
    return np.mean(out), np.std(out)


SETS = {
    "F": (np.column_stack([E0, EDEMO]), np.column_stack([L0, LDEMO]),
          "11 strains + age + sex, no blend"),
    "G": (np.column_stack([E0[:, NONTARGET], EDEMO]),
          np.column_stack([L0[:, NONTARGET], LDEMO]),
          "8 NON-target strains + age + sex"),
}

prev = pd.read_csv(os.path.join(HERE, "..", "best_0269", "submission.csv"))
prev31 = prev.set_index("participant_id").loc[lji, "Task3.1"].values

for k, (Xe, Xl, desc) in SETS.items():
    m, s = cv(Xe)
    p = fit_predict(Xe, y, Xl)
    out = prev.copy()
    out["Task3.1"] = -pd.Series(p, index=lji).reindex(out.participant_id).values
    out.to_csv(os.path.join(OUT, f"task3.1_{k}.csv"), index=False)
    print(f"{k}  {desc:38s} CV rho {m:+.3f} (sd {s:.3f})   "
          f"vs 0.269 column rho {K.spearman(-p, prev31):+.3f}   "
          f"log2 range {p.min():.2f}..{p.max():.2f}")

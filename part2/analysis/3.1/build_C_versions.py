"""Version D and E -- both trained on the external PLOS cohort (n=203, 2024-25),
the only data where all three 2025 vaccine strains were measured at D0 and D28.

  D  ridge on the 11 day-0 strains the LJI 40 also have, + age + sex,
     then rank-blended with the baseline anchor at the CV-chosen weight w
  E  ridge on ONLY the three target strains' day-0 titers, + age + sex

Both predict
     y = mean of log2 D28 over (Victoria/4897, DC/27, Austria)
and both are written with the same sign convention as the 0.269 submission
(reversed), with Task3.2/3.3 reused from it.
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

# every day-0 strain present in BOTH the external cohort and the LJI 40.
# LJI's twelfth strain, Pennsylvania/525/2025, is the only one external lacks.
PANEL11 = ["H1N1 A/Brisbane/2/2018", "H1N1 A/California/7/2009",
           "H1N1 A/Victoria/2570/2019", VIC, "H3N2 A/Darwin/9/2021", DC,
           "H3N2 A/Massachusetts/18/2022_MDCK", "H3N2 A/Tasmania/503/2020",
           AUS, "Vic B/Colorado/6/2017", "Vic B/Washington/2/2019"]

# ----------------------------------------------------------- external cohort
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
anchor_e = np.nanmean(E0[:, [PANEL11.index(s) for s in V25]], axis=1)
n = len(ext)

# ------------------------------------------------------------------ LJI 40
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
anchor_l = np.nanmean(L0[:, [PANEL11.index(s) for s in V25]], axis=1)

I3 = [PANEL11.index(s) for s in V25]


def fit_predict(Xa, ya, Xb):
    st = K.Standardiser().fit(Xa)
    Xa, Xb = st.transform(Xa), st.transform(Xb)
    mu = np.nanmean(Xa[np.isfinite(Xa).all(1)], axis=0)
    return K.Ridge(ALPHA).fit(np.where(np.isfinite(Xa), Xa, mu), ya).predict(
        np.where(np.isfinite(Xb), Xb, mu))


FEATS = {
    "11 strains + age + sex": np.column_stack([E0, EDEMO]),
    "11 strains": E0,
    "3 target strains + age + sex": np.column_stack([E0[:, I3], EDEMO]),
    "3 target strains": E0[:, I3],
    "8 strains + age + sex (old version C)": np.column_stack(
        [E0[:, [PANEL11.index(s) for s in PANEL11 if s not in (VIC, DC, "H3N2 A/Massachusetts/18/2022_MDCK")]],
         EDEMO]),
    "anchor only": anchor_e.reshape(-1, 1),
}
WS = np.round(np.arange(0, 1.0001, 0.1), 2)

rows = []
for name, X in FEATS.items():
    acc = {w: [] for w in WS}
    for rep in range(NREP):
        rng = np.random.default_rng(SEED + rep)
        pm, pa, yy = [], [], []
        for te in np.array_split(rng.permutation(n), NFOLD):
            trn = np.setdiff1d(np.arange(n), te)
            pm.append(K.rankdata(fit_predict(X[trn], y[trn], X[te])))
            pa.append(K.rankdata(anchor_e[te]))
            yy.append(y[te])
        for w in WS:
            acc[w].append(np.mean([K.spearman(w * a + (1 - w) * m, t)
                                   for m, a, t in zip(pm, pa, yy)]))
    for w in WS:
        rows.append(dict(features=name, w=w, rho=np.mean(acc[w]), sd=np.std(acc[w])))

scan = pd.DataFrame(rows)
piv = scan.pivot(index="w", columns="features", values="rho")
print(piv.round(3).to_string(), "\n")
for c in piv.columns:
    print(f"  {c:40s} best w={piv[c].idxmax():.1f}  rho={piv[c].max():+.3f}"
          f"   (model alone {piv[c].iloc[0]:+.3f})")

# ------------------------------------------------------------- the two versions
XD_e, XD_l = np.column_stack([E0, EDEMO]), np.column_stack([L0, LDEMO])
XE_e, XE_l = np.column_stack([E0[:, I3], EDEMO]), np.column_stack([L0[:, I3], LDEMO])

W = float(piv["11 strains + age + sex"].idxmax())
mD = fit_predict(XD_e, y, XD_l)
pred = {
    "D": W * K.rankdata(anchor_l) + (1 - W) * K.rankdata(mD),   # rank scale
    "E": fit_predict(XE_e, y, XE_l),                            # log2 scale
}

prev = pd.read_csv(os.path.join(HERE, "..", "best_0269", "submission.csv"))
for k, p in pred.items():
    out = prev.copy()
    out["Task3.1"] = -pd.Series(p, index=lji).reindex(out.participant_id).values
    out.to_csv(os.path.join(OUT, f"task3.1_{k}.csv"), index=False)

prev31 = prev.set_index("participant_id").loc[lji, "Task3.1"].values
print(f"\nD: blend weight w = {W:.1f} on the anchor, CV rho {piv['11 strains + age + sex'].max():+.3f}")
print(f"E: 3 target strains + age + sex, CV rho {piv['3 target strains + age + sex'].iloc[0]:+.3f}")
for k, p in pred.items():
    print(f"  {k} vs the 0.269 column: rho = {K.spearman(-np.asarray(p), prev31):+.3f}")

with pd.ExcelWriter(os.path.join(HERE, "task3.1_C_versions.xlsx")) as w_:
    piv.round(4).to_excel(w_, "w_scan")
    pd.DataFrame({"participant_id": lji, "D_blend_rank": pred["D"],
                  "E_log2": pred["E"], "anchor_log2": anchor_l,
                  "D_model_log2": mD}).to_excel(w_, "lji_predictions", index=False)

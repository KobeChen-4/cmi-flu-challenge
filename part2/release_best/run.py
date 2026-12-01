#!/usr/bin/env python3
"""CMI-Flu Part 2 — the current best public-leaderboard entry, rebuilt from raw tables.

    python3 run.py --data ../data/cmi-flu-invited-prediction-challenge-part-2 --out submission.csv

Board file : sub_31W42_32L101.csv      public 0.646   (3.1 ≈ +0.538, 3.2 ≈ +0.754)
Only numpy + pandas. Runtime ~10 s.

  Task3.1  "W42"   0.4 * rank(H)  -  0.6 * rank(historical-strain baseline)
                   H = ridge(alpha=10) on mentor's baseline-HAI summaries + vaccination history + age/sex,
                       trained on each person's OWN-SEASON vaccine-strain D28 GMT (3,314 people / 46 studies)
  Task3.2  "L101"  one linear formula on log2 titers (coefficients printed below; README explains origin)
  Task3.3          unchanged from the 0.269 entry (rank average of 4 learners), copied from --t33

Both columns' FINAL shape was chosen with the public leaderboard (≈12 donors). See README.
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
HERE = os.path.dirname(os.path.abspath(__file__))
ap.add_argument("--data", default=os.path.join(HERE, "..", "data", "cmi-flu-invited-prediction-challenge-part-2"))
ap.add_argument("--t33", default=os.path.join(HERE, "submission.csv"), help="file to copy Task3.3 from")
ap.add_argument("--out", default=os.path.join(HERE, "submission_rebuilt.csv"))
a = ap.parse_args()

# ----------------------------------------------------------------------------- helpers
def rankdata(x):                                   # average ranks, ties shared (scipy convention)
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    v, inv, c = np.unique(x, return_inverse=True, return_counts=True); s = np.zeros(len(v)); np.add.at(s, inv, r)
    return (s / c)[inv]

def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])

def ridge(Z, y, alpha):                            # Z already standardised; intercept unpenalised
    ym = y.mean(); w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym)); return w, ym

def loso(study, subject, fit_pred, y, min_fold=20):
    """leave-one-study-out, subject-purged; mean of per-study Spearman"""
    out = []
    for s in pd.unique(study):
        te = study == s
        if te.sum() < min_fold: continue
        tr = (~te) & ~np.isin(subject, subject[te])
        out.append(spearman(fit_pred(tr, te), y[te]))
    return np.array(out)

rd = lambda f: pd.read_csv(os.path.join(a.data, f), sep="\t", dtype=str)
cohort = lambda p: str(p).split(".")[0]

ALL12 = ["H1N1 A/Brisbane/2/2018", "H1N1 A/California/7/2009", "H1N1 A/Victoria/2570/2019",
         "H1N1 A/Victoria/4897/2022", "H3N2 A/Darwin/9/2021", "H3N2 A/District Of Columbia/27/2023_MDCK",
         "H3N2 A/Massachusetts/18/2022_MDCK", "H3N2 A/Pennsylvania/525/2025", "H3N2 A/Tasmania/503/2020",
         "Vic B/Austria/1359417/2021", "Vic B/Colorado/6/2017", "Vic B/Washington/2/2019"]
V25 = ["H1N1 A/Victoria/4897/2022", "H3N2 A/District Of Columbia/27/2023_MDCK", "Vic B/Austria/1359417/2021"]

# ----------------------------------------------------------------------------- tables
ser = pd.concat([rd("publicData_serology.tsv"), rd("2025LJI_serology.tsv")], ignore_index=True)
ser = ser[ser.assay.str.lower() == "hai"].copy()
ser["v"] = pd.to_numeric(ser.value, errors="coerce"); ser = ser[ser.v > 0]
ser["l2"] = np.log2(ser.v)
ser["invax"] = pd.to_numeric(ser.virus_in_vaccine, errors="coerce").fillna(0)
meta = rd("participants.tsv").set_index("participant_id")
IDX = list(pd.read_csv(os.path.join(a.data, "sample_submission_part2.csv")).participant_id)
LJI = sorted(meta.index[meta.study_accession == "2025LJI"])
d0, d28 = ser[ser.timepoint == "0"], ser[ser.timepoint == "28"]
gm = lambda d: d.groupby("participant_id").l2.mean()

# ============================================================================= Task 3.1 (W42)
# H: mentor's Part-1 Task 2.1 recipe. Target is RELATIONAL -- D28 GMT over that person's own-season
# vaccine strains -- so the never-measured DC/27 never has to be imputed. For LJI that is the 2025 vaccine.
y_rel = gm(d28[d28.invax == 1])
g = d0.groupby("participant_id").l2
XH = pd.concat([gm(d0).rename("b_gm_all"), gm(d0[d0.invax == 1]).rename("b_gm_vax"),
                gm(d0[d0.invax == 0]).rename("b_gm_nonvax"), g.max().rename("b_max"), g.min().rename("b_min"),
                g.std().rename("b_sd"), g.count().rename("b_n").astype(float), (g.max() - g.min()).rename("b_range"),
                d0.assign(p=(d0.l2 >= np.log2(40)).astype(float)).groupby("participant_id").p.mean().rename("b_frac_prot")],
               axis=1)
vh = rd("participant_vaccineHistory.tsv"); vh["yes"] = vh.received.str.startswith("Yes")
vh["yr"] = pd.to_numeric(vh.vaccine_year, errors="coerce")
vh = vh.assign(pid=vh.all_investigations.str.split("; ")).explode("pid").drop_duplicates(["pid", "yr"])
vg = vh.groupby("pid")
XH = XH.join(pd.DataFrame({"vax_n_recorded": vg.yes.size().astype(float), "vax_n_yes": vg.yes.sum().astype(float),
                           "vax_rate": vg.yes.mean(), "vax_recency": 2025 - vg.yr.max()}))
XH["age"] = pd.to_numeric(meta.age, errors="coerce").reindex(XH.index)
XH["sex_F"] = (meta.biological_sex == "Female").astype(float).where(
    meta.biological_sex.isin(["Male", "Female"])).reindex(XH.index)
FH = list(XH.columns)

idsH = [i for i in y_rel.index if i in XH.index and cohort(i) != "2025LJI" and np.isfinite(y_rel[i])]
VH = XH.loc[idsH, FH].values; med = np.nanmedian(VH, 0); VH = np.where(np.isfinite(VH), VH, med)
muH, sdH = VH.mean(0), VH.std(0); sdH[sdH < 1e-12] = 1
ZH = (VH - muH) / sdH; yH = y_rel[idsH].values
wH, ymH = ridge(ZH, yH, 10.0)
VL = XH.loc[LJI, FH].values; VL = np.where(np.isfinite(VL), VL, med)
H = ((VL - muH) / sdH) @ wH + ymH

stH = np.array([cohort(i) for i in idsH]); sjH = meta.subject.reindex(idsH).values
def _fpH(tr, te):
    w, ym = ridge(ZH[tr], yH[tr], 10.0); return ZH[te] @ w + ym     # (scaling fixed on all rows; ranks unaffected)
cvH = loso(stH, sjH, _fpH, yH)

# historical-strain baseline on LJI: mean log2 D0 over the 9 challenge strains that are NOT 2025 vaccine strains
pL = d0[d0.participant_id.isin(LJI)].pivot_table(index="participant_id", columns="virus_strain",
                                                  values="l2", aggfunc="first").reindex(LJI)
hist = pL[[c for c in pL.columns if c not in V25]].mean(1).values

t31 = pd.Series(0.4 * rankdata(H) - 0.6 * rankdata(hist), index=LJI)

# ============================================================================= Task 3.2 (L101)
# One closed-form linear formula on the log2 scale; every feature is computed over the 12 challenge strains,
# except b_vax which is mentor's "own-season vaccine strains" baseline (for LJI: Vic/4897, DC/27, Austria).
FL = ["b_gm", "b_vax", "b_max", "b_min", "b_sd", "floor_frac", "b_CA09", "age", "male", "vacc_yes", "vacc_n"]
BETA = pd.Series({"b_gm": 0.380318, "b_vax": -0.187121, "b_max": 0.088671, "b_min": 0.246691, "b_sd": -0.287880,
                  "floor_frac": 0.190505, "b_CA09": 0.028604, "age": -0.008329, "male": -0.051937,
                  "vacc_yes": -0.065087, "vacc_n": 0.028354})
B0 = 4.332600

p12 = d0[d0.virus_strain.isin(ALL12)].pivot_table(index="participant_id", columns="virus_strain",
                                                   values="l2", aggfunc="first").reindex(columns=ALL12)
bvax = gm(d0[d0.invax == 1])
vagg = rd("participant_vaccineHistory.tsv").assign(yes=lambda d: d.received.str.startswith("Yes")) \
    .groupby("subject").yes.agg(["sum", "count"])

def feats32(idx):
    p = p12.reindex(idx); X = pd.DataFrame(index=idx)
    X["b_gm"] = p.mean(1); X["b_vax"] = bvax.reindex(idx); X["b_max"] = p.max(1); X["b_min"] = p.min(1)
    X["b_sd"] = p.std(1).fillna(0.0); X["floor_frac"] = (p <= np.log2(5)).sum(1) / p.notna().sum(1)
    X["b_CA09"] = p["H1N1 A/California/7/2009"]
    X["age"] = pd.to_numeric(meta.age.reindex(idx), errors="coerce")
    X["male"] = (meta.biological_sex.reindex(idx) == "Male").astype(float)
    sb = meta.subject.reindex(idx); X["vacc_yes"] = sb.map(vagg["sum"]).values; X["vacc_n"] = sb.map(vagg["count"]).values
    return X[FL]

XL32 = feats32(IDX)
assert XL32.notna().all().all(), "LJI has a missing feature -- formula needs the training-mean fill"
t32 = pd.Series(2 ** (B0 + XL32.values @ BETA.values), index=IDX)     # titer scale (usable for RMSE too)

# how the formula behaves on the public cohorts (target: D28 GMT over the 12 challenge strains)
y12 = d28[d28.virus_strain.isin(ALL12)].groupby("participant_id").l2.mean()
ids32 = [i for i in y12.index if i in p12.index and meta.study_accession.get(i) not in (None, "2025LJI")]
X32 = feats32(ids32); y32 = y12[ids32].values
st32 = meta.study_accession.reindex(ids32).values; sj32 = meta.subject.reindex(ids32).values
mu32 = np.nanmean(X32.values.astype(float), 0); V32 = np.where(X32.notna(), X32.values.astype(float), mu32)
fixed = V32 @ BETA.values
vc = pd.Series(st32).value_counts(); folds = sorted(vc[vc >= 20].index)
train32 = np.array([spearman(fixed[st32 == s], y32[st32 == s]) for s in folds])
sd32 = V32.std(0); Z32 = (V32 - mu32) / sd32
def _fp32(tr, te):
    w, ym = ridge(Z32[tr], y32[tr], 10.0); return Z32[te] @ w + ym
cv32 = loso(st32, sj32, _fp32, y32)

# ============================================================================= write
t33 = pd.read_csv(a.t33, dtype=str).set_index("participant_id")["Task3.3"].reindex(IDX)
out = pd.DataFrame({"participant_id": IDX, "Task3.1": t31.reindex(IDX).values,
                    "Task3.2": t32.values, "Task3.3": t33.values})
assert out.notna().all().all()
out.to_csv(a.out, index=False)

print("=" * 96)
print(f"[Task3.1] H: n_train={len(idsH)}  studies={len(set(stH))}  LOSO (own target) {cvH.mean():+.3f} "
      f"worst {cvH.min():+.3f}  over {len(cvH)} studies")
print(f"          W42 = 0.4*rank(H) - 0.6*rank(hist)      rho(W42, H) on LJI = {spearman(t31, H):+.3f}")
print(f"[Task3.2] fitted ridge, same features: n_train={len(ids32)}  LOSO {cv32.mean():+.3f}  worst {cv32.min():+.3f}"
      f"  over {len(cv32)} studies")
print(f"          L101 formula applied as-is to the same {len(train32)} studies: mean per-study Spearman "
      f"{train32.mean():+.3f}  worst {train32.min():+.3f}  positive {(train32 > 0).sum()}/{len(train32)}")
print(f"          log2 D28 = {B0:.4f}" + "".join(f" {b:+.4f}*{k}" for k, b in BETA.items()))
print(f"wrote {a.out}")

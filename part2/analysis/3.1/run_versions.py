"""Task 3.1 -- four versions, all ridge, all evaluated the same way.

  V0  replicate of the 0.269 column: one feature (mean log2 D0 over the 8 shared
      strains), ridge, old target
  V1  V0 + age + sex
  A   Seo (2023) approach 3: multilevel multiple imputation (study random
      intercept) for the systematically missing Victoria/4897 columns, plus
      Darwin/9/2021 as the stand-in for the never-measured DC/27; target is then
      a true three-strain geometric mean
  C   trained on the external PLOS cohort (Berber & Ross 2026, S4 Table), the
      only data where all three 2025 vaccine strains were measured at D28 on the
      same people (n=203, 2024-25 season)

Everything is on log2 titers. Submissions reuse Task3.2/3.3 from the 0.269
submission so that any leaderboard change is attributable to Task 3.1 alone, and
Task 3.1 is written with the SAME sign convention as that submission (reversed),
so the numbers are directly comparable.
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
os.makedirs(OUT, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(DATA, f), sep="\t", dtype=str)

ALPHA = 10.0
SEED = 0
M_IMP = 10                      # imputations per fold
FLOOR = np.log2(5.0)

AUS = "Vic B/Austria/1359417/2021"
VIC = "H1N1 A/Victoria/4897/2022"
DC = "H3N2 A/District Of Columbia/27/2023_MDCK"
DAR = "H3N2 A/Darwin/9/2021"                                  # stand-in for DC
V25 = [VIC, DC, AUS]

# the eight strains every public cohort AND the LJI 40 have at day 0
PANEL8 = ["H1N1 A/Brisbane/2/2018", "H1N1 A/California/7/2009",
          "H1N1 A/Victoria/2570/2019", DAR, "H3N2 A/Tasmania/503/2020",
          AUS, "Vic B/Colorado/6/2017", "Vic B/Washington/2/2019"]

# --------------------------------------------------------------- public data
ser = pd.concat([rd("publicData_serology.tsv"), rd("2025LJI_serology.tsv")], ignore_index=True)
ser["v"] = pd.to_numeric(ser.value, errors="coerce")
ser = ser[(ser.assay == "hai") & (ser.v > 0)]
meta = rd("participants.tsv").set_index("participant_id")
STUDY = meta.study_accession


def panel(tp, strains):
    d = ser[(ser.timepoint == tp) & ser.virus_strain.isin(strains)]
    return np.log2(d.pivot_table(index="participant_id", columns="virus_strain",
                                 values="v", aggfunc="first")).reindex(columns=strains)


d0 = panel("0", sorted(set(PANEL8) | set(V25)))
d28 = panel("28", sorted(set(PANEL8) | set(V25)))

lji = sorted(i for i in d0.index if STUDY.get(i) == "2025LJI")
tr = [i for i in d28.index if i in d0.index and STUDY.get(i) not in (None, "2025LJI")]
tr = [i for i in tr if np.isfinite(d28.loc[i, V25].mean(skipna=True))]
study = STUDY.loc[tr].values
subj = meta.loc[tr, "subject"].values

age = pd.to_numeric(meta.age, errors="coerce")
male = (meta.biological_sex == "Male").astype(float).where(meta.biological_sex.isin(["Male", "Female"]))


def demo(ids):
    return np.column_stack([age.reindex(ids).values, male.reindex(ids).values])


Y_OLD = d28.loc[tr, V25].mean(axis=1, skipna=True).values      # the 0.269 target
P8_tr, P8_lji = d0.loc[tr, PANEL8].values, d0.loc[lji, PANEL8].values
D_tr, D_lji = demo(tr), demo(lji)

# ------------------------------------------------------------------ helpers
def fit_predict(Xa, ya, Xb):
    """Standardise on the training fold only, then ridge."""
    st = K.Standardiser().fit(Xa)
    Xa, Xb = st.transform(Xa), st.transform(Xb)
    ok = np.isfinite(Xa).all(1)
    mu = np.nanmean(Xa[ok], axis=0)
    Xa = np.where(np.isfinite(Xa), Xa, mu)
    Xb = np.where(np.isfinite(Xb), Xb, mu)
    return K.Ridge(ALPHA).fit(Xa, ya).predict(Xb)


def loso(X, y, groups, subjects, ref=None):
    """Leave-one-study-out, purging repeat subjects across folds.

    `rho` scores the held-out fold against the version's own target; `rho_ref`
    scores the same predictions against the common yardstick (the 0.269
    target), so versions with different targets stay comparable.
    """
    out = []
    for s in sorted(set(groups)):
        held = groups == s
        keep = (~held) & (~pd.Series(subjects).isin(set(np.array(subjects)[held])).values)
        if held.sum() < 20 or keep.sum() < 50:
            continue
        p = fit_predict(X[keep], y[keep], X[held])
        r = dict(study=s, n=int(held.sum()), rho=K.spearman(p, y[held]))
        if ref is not None:
            r["rho_ref"] = K.spearman(p, ref[held])
        out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------- multilevel MI (Seo approach 3)
def ml_impute(target_col, feats, ids, donor_mask, rng):
    """One draw from a study-random-intercept imputation model.

    Fitted on the rows that HAVE the column (donor studies); for a recipient
    study nothing is known about its intercept, so it is drawn from the
    estimated between-study distribution -- which is what multilevel MI does
    for a systematically missing variable.
    """
    y = target_col.copy()
    obs = donor_mask & np.isfinite(y)
    X = np.column_stack([feats, np.ones(len(y))])
    Xo = X[obs]
    mu, sd = np.nanmean(Xo, 0), np.nanstd(Xo, 0) + 1e-9
    Z = (X - mu) / sd
    Z[:, -1] = 1.0
    Z = np.where(np.isfinite(Z), Z, 0.0)
    beta = np.linalg.solve(Z[obs].T @ Z[obs] + 1e-3 * np.eye(Z.shape[1]), Z[obs].T @ y[obs])
    res = y[obs] - Z[obs] @ beta
    sig = res.std()
    # between-study intercept spread, from the donor studies' residual means
    st_obs = np.array(study)[obs]
    means = np.array([res[st_obs == s].mean() for s in sorted(set(st_obs))])
    tau = means.std(ddof=1) if len(means) > 1 else 0.0
    yhat = Z @ beta
    out = y.copy()
    for s in sorted(set(study)):
        m = (np.array(study) == s) & ~np.isfinite(y)
        if not m.any():
            continue
        b = rng.normal(0.0, tau) if tau > 0 else 0.0
        out[m] = yhat[m] + b + rng.normal(0.0, sig, m.sum())
    return np.maximum(out, FLOOR)          # a titre cannot fall below the floor


# =============================================================== V0 and V1
res = {}
subm = {}

x0_tr = np.nanmean(P8_tr, axis=1).reshape(-1, 1)
x0_lji = np.nanmean(P8_lji, axis=1).reshape(-1, 1)

res["V0"] = loso(x0_tr, Y_OLD, study, subj, ref=Y_OLD)
subm["V0"] = fit_predict(x0_tr, Y_OLD, x0_lji)

X1_tr = np.column_stack([x0_tr, D_tr])
X1_lji = np.column_stack([x0_lji, D_lji])
res["V1"] = loso(X1_tr, Y_OLD, study, subj, ref=Y_OLD)
subm["V1"] = fit_predict(X1_tr, Y_OLD, X1_lji)

# =========================================================== Version A
# Impute Victoria (D0 and D28) with multilevel MI; use Darwin for DC.
# Target = mean of log2 over (Austria, Victoria, Darwin-as-DC) at D28.
donor = np.isfinite(d28.loc[tr, VIC].values)        # 2023/2024 cohorts
rng = np.random.default_rng(SEED)

XA_tr = np.column_stack([P8_tr, D_tr])
XA_lji = np.column_stack([P8_lji, D_lji])

folds, preds = [], []
for m in range(M_IMP):
    vic28 = ml_impute(d28.loc[tr, VIC].values.copy(), XA_tr, tr, donor, rng)
    vic0 = ml_impute(d0.loc[tr, VIC].values.copy(), XA_tr, tr, np.isfinite(d0.loc[tr, VIC].values), rng)
    yA = np.nanmean(np.column_stack([d28.loc[tr, AUS].values, vic28,
                                     d28.loc[tr, DAR].values]), axis=1)
    XA = np.column_stack([P8_tr, vic0, D_tr])
    XL = np.column_stack([P8_lji, d0.loc[lji, VIC].values, D_lji])
    folds.append(loso(XA, yA, study, subj, ref=Y_OLD).set_index("study")[["rho", "rho_ref"]])
    preds.append(fit_predict(XA, yA, XL))

fA = sum(folds) / len(folds)
res["A"] = fA.reset_index().assign(n=[int((study == s).sum()) for s in fA.index])
subm["A"] = np.mean(preds, axis=0)

# =========================================================== Version C
ext = pd.read_csv(os.path.join(HERE, "external_hai.csv"))
ext = ext[ext.season == "2024-2025"].copy()          # the only season with DC/23

s6 = pd.read_excel(os.path.join(HERE, "external", "pone.0347314.s006.xlsx"),
                   sheet_name="UGA9_2024_2025", header=2)
s6 = s6.rename(columns={s6.columns[0]: "ID"})
norm = lambda s: re.sub(r"^([A-Za-z]+)\d+-", r"\1-", str(s).strip())
sex_map = dict(zip(s6.ID.map(norm), s6.Gender.astype(str).str.strip()))
ext["male"] = ext.subject.map(norm).map(sex_map).map({"M": 1.0, "F": 0.0})

EP8 = np.log2(ext[[f"{s}__d0" for s in PANEL8]].values)
ED = np.column_stack([ext.age.values, ext.male.values])
yC = np.nanmean(np.log2(ext[[f"{s}__d28" for s in V25]].values), axis=1)   # TRUE 3-strain

XC = np.column_stack([EP8, ED])
XC_lji = np.column_stack([P8_lji, D_lji])

rngc = np.random.default_rng(SEED)
order = rngc.permutation(len(ext))
fold_id = np.array_split(order, 5)
rows = []
for i, te in enumerate(fold_id):
    trn = np.setdiff1d(order, te)
    p = fit_predict(XC[trn], yC[trn], XC[te])
    rows.append(dict(study=f"ext_fold{i + 1}", n=len(te), rho=K.spearman(p, yC[te])))
subm["C"] = fit_predict(XC, yC, XC_lji)

# cross-cohort transfer: the external-trained model has never seen the public
# cohorts, so scoring it there needs no fold splitting.
p_pub = fit_predict(XC, yC, np.column_stack([P8_tr, D_tr]))
transfer = K.spearman(p_pub, Y_OLD)
for r in rows:
    r["rho_ref"] = np.nan
for s_ in sorted(set(study)):
    m = study == s_
    rows.append(dict(study=f"public_{s_}", n=int(m.sum()), rho=np.nan,
                     rho_ref=K.spearman(p_pub[m], Y_OLD[m])))
res["C"] = pd.DataFrame(rows)

# ===================================================================== output
prev = pd.read_csv(os.path.join(HERE, "..", "best_0269", "submission.csv"))
prev_31 = prev.set_index("participant_id").loc[lji, "Task3.1"].values

summary, cols = [], {"participant_id": lji}
for k in ["V0", "V1", "A", "C"]:
    f = res[k]
    cols[k] = subm[k]
    out = prev[["participant_id", "Task3.1", "Task3.2", "Task3.3"]].copy()
    out["Task3.1"] = -pd.Series(subm[k], index=lji).reindex(out.participant_id).values
    out.to_csv(os.path.join(OUT, f"task3.1_{k}.csv"), index=False)
    summary.append(dict(version=k, folds=int(f.rho.notna().sum()),
                        own_target_mean=f.rho.mean(), own_target_worst=f.rho.min(),
                        common_yardstick_mean=f.rho_ref.mean(),
                        common_yardstick_worst=f.rho_ref.min(),
                        rho_vs_0269=K.spearman(-np.asarray(subm[k]), prev_31)))

summ = pd.DataFrame(summary)
folds_all = pd.concat([v.assign(version=k) for k, v in res.items()], ignore_index=True)
preds_df = pd.DataFrame(cols)

with pd.ExcelWriter(os.path.join(HERE, "task3.1_versions.xlsx")) as w:
    summ.to_excel(w, "summary", index=False)
    folds_all.to_excel(w, "folds", index=False)
    preds_df.to_excel(w, "lji_predictions", index=False)

print(summ.round(3).to_string(index=False))
print(f"\nexternal-trained model on the public 903 (old target): rho = {transfer:+.3f}")
print(f"\nVersion C training set: n={len(ext)}, sex known for {int(ext.male.notna().sum())}")
print(f"submissions written to {OUT}")

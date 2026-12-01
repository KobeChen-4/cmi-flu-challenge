"""Version H -- the relational target, borrowed from mentor's Part-1 Task 2.1.

The organizers' rule fixes the target to the three 2025 strains, which leaves 903
training people in 5 UGA cohorts and 665 of those labels standing on a single B
strain. mentor's Part-1 code instead defined the label relationally:

    y = geometric mean of day-28 HAI over THAT PERSON'S OWN vaccine strains
        (virus_in_vaccine == 1 for their study's season)

For the LJI 40 the two definitions coincide -- their season's vaccine IS the three
2025 strains -- so the relational label is a legitimate way to reach the same
prediction, on 3409 people across 46 studies instead of 903 across 5. The strain
that was never measured in public data (DC/27) never has to be imputed, because it
only enters for the cohort that actually measured it.

Features are mentor's per-subject baseline summaries, which are computable whatever
strain panel a study ran, plus vaccination history, age and sex.

  H   relational target  (3409 people / 46 studies)
  H2  same features, organizers' fixed 3-strain target (903 / 5) -- isolates the
      effect of the target definition alone

Predictions are written on the log2 scale and NOT reversed.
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

DATA = os.path.join(HERE, "..", "..", "data", "cmi-flu-invited-prediction-challenge-part-2")
OUT = os.path.join(HERE, "submissions")
ALPHA = 10.0
V25 = ["H1N1 A/Victoria/4897/2022", "H3N2 A/District Of Columbia/27/2023_MDCK",
       "Vic B/Austria/1359417/2021"]
PROT = np.log2(40.0)

rd = lambda f: pd.read_csv(os.path.join(DATA, f), sep="\t", dtype=str)

sero = pd.concat([rd("publicData_serology.tsv"), rd("2025LJI_serology.tsv")], ignore_index=True)
sero = sero[sero.assay.str.lower() == "hai"].copy()
sero["v"] = pd.to_numeric(sero.value, errors="coerce")
sero = sero[sero.v > 0]
sero["l2"] = np.log2(sero.v)
sero["invax"] = pd.to_numeric(sero.virus_in_vaccine, errors="coerce").fillna(0)

meta = rd("participants.tsv").set_index("participant_id")
cohort = lambda p: str(p).split(".")[0]

# ------------------------------------------------------------------ targets
gm = lambda d: d.groupby("participant_id").l2.mean()
d28 = sero[sero.timepoint == "28"]
y_rel = gm(d28[d28.invax == 1])                               # relational
y_fix = gm(d28[d28.virus_strain.isin(V25)])                   # organizers' rule

# ----------------------------------------------------------------- features
d0 = sero[sero.timepoint == "0"]
g = d0.groupby("participant_id").l2
X = pd.concat([
    gm(d0).rename("b_gm_all"),
    gm(d0[d0.invax == 1]).rename("b_gm_vax"),
    gm(d0[d0.invax == 0]).rename("b_gm_nonvax"),
    g.max().rename("b_max"), g.min().rename("b_min"), g.std().rename("b_sd"),
    g.count().rename("b_n").astype(float), (g.max() - g.min()).rename("b_range"),
    d0.assign(p=(d0.l2 >= PROT).astype(float)).groupby("participant_id").p.mean().rename("b_frac_prot"),
], axis=1)

vh = rd("participant_vaccineHistory.tsv")
vh["yes"] = vh.received.str.startswith("Yes")
vh["yr"] = pd.to_numeric(vh.vaccine_year, errors="coerce")
vh = vh.assign(pid=vh.all_investigations.str.split("; ")).explode("pid").drop_duplicates(["pid", "yr"])
vg = vh.groupby("pid")
X = X.join(pd.DataFrame({
    "vax_n_recorded": vg.yes.size().astype(float),
    "vax_n_yes": vg.yes.sum().astype(float),
    "vax_rate": vg.yes.mean(),
    "vax_recency": 2025 - vg.yr.max(),
}))
X["age"] = pd.to_numeric(meta.age, errors="coerce").reindex(X.index)
X["sex_F"] = (meta.biological_sex == "Female").astype(float).where(
    meta.biological_sex.isin(["Male", "Female"])).reindex(X.index)

LJI = sorted(meta.index[meta.study_accession == "2025LJI"])
FEATS = list(X.columns)


def fit_predict(Xa, ya, Xb):
    """median impute (+ missingness indicators), standardise, ridge -- all fitted on Xa only."""
    med = np.nanmedian(Xa, axis=0)
    ind_a, ind_b = (~np.isfinite(Xa)).astype(float), (~np.isfinite(Xb)).astype(float)
    keep = ind_a.std(axis=0) > 0
    Xa = np.column_stack([np.where(np.isfinite(Xa), Xa, med), ind_a[:, keep]])
    Xb = np.column_stack([np.where(np.isfinite(Xb), Xb, med), ind_b[:, keep]])
    st = K.Standardiser().fit(Xa)
    return K.Ridge(ALPHA).fit(st.transform(Xa), ya).predict(st.transform(Xb))


def run(tag, y, min_fold=20):
    ids = [i for i in y.index if i in X.index and cohort(i) != "2025LJI" and np.isfinite(y[i])]
    Xtr, ytr = X.loc[ids, FEATS].values, y.loc[ids].values
    study = np.array([cohort(i) for i in ids])
    subj = meta.loc[ids, "subject"].values
    rows = []
    for s in sorted(set(study)):
        held = study == s
        keep = (~held) & (~pd.Series(subj).isin(set(subj[held])).values)
        if held.sum() < min_fold or keep.sum() < 50:
            continue
        p = fit_predict(Xtr[keep], ytr[keep], Xtr[held])
        r = dict(study=s, n=int(held.sum()), rho=K.spearman(p, ytr[held]))
        # common yardstick: the organizers' fixed-3-strain target, where it exists
        ref = y_fix.reindex([i for i, h in zip(ids, held) if h]).values
        if np.isfinite(ref).sum() >= 20:
            r["rho_fixed_target"] = K.spearman(p[np.isfinite(ref)], ref[np.isfinite(ref)])
        rows.append(r)
    f = pd.DataFrame(rows)
    pred = fit_predict(Xtr, ytr, X.loc[LJI, FEATS].values)
    print(f"\n[{tag}] n_train={len(ids)}  studies={len(set(study))}  scored folds={len(f)}")
    print(f"  LOSO Spearman (own target)   mean {f.rho.mean():+.3f}  worst {f.rho.min():+.3f}")
    if "rho_fixed_target" in f:
        q = f.rho_fixed_target.dropna()
        print(f"  LOSO Spearman (fixed target) mean {q.mean():+.3f}  worst {q.min():+.3f}  ({len(q)} folds)")
    return pred, f


pred_H, cv_H = run("H  relational target", y_rel)
pred_H2, cv_H2 = run("H2 fixed 3-strain target", y_fix)

prev = pd.read_csv(os.path.join(HERE, "..", "best_0269", "submission.csv"))
prev31 = prev.set_index("participant_id").loc[LJI, "Task3.1"].values
for tag, p in [("H", pred_H), ("H2", pred_H2)]:
    out = prev.copy()
    out["Task3.1"] = pd.Series(p, index=LJI).reindex(out.participant_id).values   # NOT reversed
    out.to_csv(os.path.join(OUT, f"task3.1_{tag}.csv"), index=False)
    print(f"{tag}: log2 range {p.min():.2f}..{p.max():.2f}   "
          f"rho vs the 0.269 column (which is reversed) {K.spearman(p, prev31):+.3f}")

with pd.ExcelWriter(os.path.join(HERE, "task3.1_H.xlsx")) as w:
    cv_H.to_excel(w, "H_folds", index=False)
    cv_H2.to_excel(w, "H2_folds", index=False)
    pd.DataFrame({"participant_id": LJI, "H": pred_H, "H2": pred_H2}).to_excel(w, "lji", index=False)

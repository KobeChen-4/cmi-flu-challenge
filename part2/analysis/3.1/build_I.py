"""Version I -- mentor's summary features, the organizers' fixed 3-strain target,
trained on the public cohorts AND the external PLOS cohort, de-duplicated.

Three things this adds over everything before it:

1. ID linkage. The external subjects named `UGA7-008` are literally the public
   `2022_UGA.ID_008`; on the 96 people that map by that rule, all four shared day-0
   titres agree exactly. Titre fingerprinting over 11 strains finds more. Linked
   people are therefore ONE person, not two training rows.

2. A complete target for some public people. The external 2024-25 season carries
   DC/27 at day 28, so every linked public person from 2024_UGA gets a genuine
   three-strain geometric mean instead of a two-strain stand-in.

3. A hyper-parameter sweep scored on leave-one-cohort-out CV only. The public
   leaderboard has been shown (see the pairwise table in the Obsidian note) to put
   columns agreeing at rho 0.91 a full 0.27 apart, so it is not used for any choice
   made here.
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
rd = lambda f: pd.read_csv(os.path.join(DATA, f), sep="\t", dtype=str)

AUS = "Vic B/Austria/1359417/2021"
VIC = "H1N1 A/Victoria/4897/2022"
DC = "H3N2 A/District Of Columbia/27/2023_MDCK"
V25 = [VIC, DC, AUS]
PROT, FLOOR = np.log2(40.0), np.log2(5.0)
SEAS = {"2022-2023": "2022_UGA", "2023-2024": "2023_UGA", "2024-2025": "2024_UGA"}

# ===================================================================== public
sero = pd.concat([rd("publicData_serology.tsv"), rd("2025LJI_serology.tsv")], ignore_index=True)
sero = sero[sero.assay.str.lower() == "hai"].copy()
sero["v"] = pd.to_numeric(sero.value, errors="coerce")
sero = sero[sero.v > 0]
sero["l2"] = np.log2(sero.v)
meta = rd("participants.tsv").set_index("participant_id")
LJI = sorted(meta.index[meta.study_accession == "2025LJI"])

wide0 = sero[sero.timepoint == "0"].pivot_table(index="participant_id", columns="virus_strain",
                                                values="l2", aggfunc="first")
wide28 = sero[sero.timepoint == "28"].pivot_table(index="participant_id", columns="virus_strain",
                                                  values="l2", aggfunc="first")
for c in V25:                      # DC/27 is absent from the public panel entirely
    for W in (wide0, wide28):
        if c not in W.columns:
            W[c] = np.nan

# ===================================================================== external
ext = pd.read_csv(os.path.join(HERE, "external_hai.csv"))
ES = sorted({c[:-4] for c in ext.columns if c.endswith("__d0")})
e0 = pd.DataFrame(np.log2(ext[[f"{s}__d0" for s in ES]].values), columns=ES)
e28 = pd.DataFrame(np.log2(ext[[f"{s}__d28" for s in ES]].values), columns=ES)
e0.index = e28.index = ext.index


def to_pid(sub, season):
    m = re.fullmatch(r"UGA(\d)-(\d+)", str(sub).strip())
    return f"{SEAS.get(season)}.ID_{m.group(2)}" if m and season in SEAS else None


ext["pid"] = [to_pid(a, b) for a, b in zip(ext.subject, ext.season)]

# fingerprint linkage for the subjects whose IDs do not follow that rule
SH = [s for s in ES if s in wide0.columns]
fp = lambda df: df[SH].round(3).astype(str).agg("|".join, axis=1)
pub_ok = wide0.loc[wide0.index.str.startswith(("2022_UGA", "2023_UGA", "2024_UGA")), SH].dropna()
pub_ok = pub_ok[pub_ok.nunique(axis=1) >= 4]
pk = fp(pub_ok)
ek = fp(e0.loc[e0[SH].notna().all(1) & (e0[SH].nunique(axis=1) >= 4)])
cand = pd.Series(pk.index.values, index=pk.values)
cand = cand[~cand.index.duplicated(keep=False)]
added = 0
for i, k in ek.items():
    if pd.isna(ext.at[i, "pid"]) and k in cand.index:
        ext.at[i, "pid"] = cand[k]
        added += 1
LINK = ext.pid.notna()
print(f"  (by ID rule: {int(LINK.sum()) - added}; by titre fingerprint: {added})")
print(f"ID linkage: {int(LINK.sum())} of {len(ext)} external person-seasons map to a public row")

# ------- give linked 2024_UGA people their true DC/27 day-28 value
e2425 = ext.season == "2024-2025"
filled = 0
for i in ext.index[e2425 & LINK]:
    p = ext.at[i, "pid"]
    if p in wide28.index and not np.isfinite(wide28.at[p, DC]) and np.isfinite(e28.at[i, DC]):
        wide28.at[p, DC] = e28.at[i, DC]
        filled += 1
print(f"DC/27 day-28 recovered for {filled} public training people via the linkage")


# ===================================================================== features
def summaries(W, vax_strains, idx):
    """mentor's per-subject baseline summaries, computable on any strain panel."""
    A = W.reindex(idx)
    v = A[[c for c in vax_strains if c in A.columns]]
    nv = A[[c for c in A.columns if c not in vax_strains]]
    return pd.DataFrame({
        "b_gm_all": A.mean(1), "b_gm_target": v.mean(1), "b_gm_nonvax": nv.mean(1),
        "b_max": A.max(1), "b_min": A.min(1), "b_sd": A.std(1),
        "b_n": A.notna().sum(1).astype(float), "b_range": A.max(1) - A.min(1),
        "b_frac_prot": (A >= PROT).sum(1) / A.notna().sum(1),
        "b_frac_floor": (A <= FLOOR).sum(1) / A.notna().sum(1),
    }, index=idx)


pub_ids = [i for i in wide28.index if i in wide0.index
           and not str(i).startswith("2025LJI") and np.isfinite(wide28.loc[i, V25].mean())]
Xp = summaries(wide0, V25, pub_ids)
yp = wide28.loc[pub_ids, V25].mean(axis=1, skipna=True)
gp = pd.Series([str(i).split(".")[0] for i in pub_ids], index=pub_ids)
sp = meta.loc[pub_ids, "subject"]

keep_ext = ext.index[(ext.season == "2024-2025")]
Xe = summaries(e0, V25, keep_ext)
ye = e28.loc[keep_ext, V25].mean(axis=1)
Xl = summaries(wide0, V25, LJI)

vh = rd("participant_vaccineHistory.tsv")
vh["yes"] = vh.received.str.startswith("Yes")
vh["yr"] = pd.to_numeric(vh.vaccine_year, errors="coerce")
vh = vh.assign(pid=vh.all_investigations.str.split("; ")).explode("pid").drop_duplicates(["pid", "yr"])
vg = vh.groupby("pid")
VAXDF = pd.DataFrame({"vax_n_yes": vg.yes.sum().astype(float), "vax_rate": vg.yes.mean()})

for X, idx in [(Xp, pub_ids), (Xl, LJI)]:
    X[["vax_n_yes", "vax_rate"]] = VAXDF.reindex(idx).values
    X["age"] = pd.to_numeric(meta.age, errors="coerce").reindex(idx).values
    X["sex_F"] = (meta.biological_sex == "Female").astype(float).where(
        meta.biological_sex.isin(["Male", "Female"])).reindex(idx).values
Xe["vax_n_yes"], Xe["vax_rate"] = np.nan, np.nan
Xe["age"] = ext.loc[keep_ext, "age"].values
Xe["sex_F"] = np.nan

FEATS = list(Xp.columns)
# drop external rows that duplicate a public training row
dup = ext.loc[keep_ext, "pid"].isin(set(pub_ids)).values
Xe, ye = Xe[~dup], ye[~dup]
print(f"external rows kept after de-duplication: {len(Xe)} (dropped {int(dup.sum())} duplicates)")

X = pd.concat([Xp[FEATS], Xe[FEATS]], ignore_index=True).values
y = np.concatenate([yp.values, ye.values])
grp = np.concatenate([gp.values, np.full(len(Xe), "external")])
sub = np.concatenate([sp.values, [f"ext{i}" for i in range(len(Xe))]])


# ===================================================================== model
def fit_predict(Xa, ya, Xb, alpha):
    med = np.nanmedian(Xa, axis=0)
    ia, ib = (~np.isfinite(Xa)).astype(float), (~np.isfinite(Xb)).astype(float)
    k = ia.std(axis=0) > 0
    Xa = np.column_stack([np.where(np.isfinite(Xa), Xa, med), ia[:, k]])
    Xb = np.column_stack([np.where(np.isfinite(Xb), Xb, med), ib[:, k]])
    st = K.Standardiser().fit(Xa)
    return K.Ridge(alpha).fit(st.transform(Xa), ya).predict(st.transform(Xb))


def cv(cols, alpha):
    j = [FEATS.index(c) for c in cols]
    per = []
    for gname in sorted(set(grp)):
        held = grp == gname
        keep = (~held) & (~pd.Series(sub).isin(set(sub[held])).values)
        if held.sum() < 20 or keep.sum() < 50:
            continue
        p = fit_predict(X[np.ix_(keep, j)], y[keep], X[np.ix_(held, j)], alpha)
        per.append(K.spearman(p, y[held]))
    return float(np.mean(per)), float(np.min(per)), len(per)


SETS = {
    "all": FEATS,
    "no_demo": [c for c in FEATS if c not in ("age", "sex_F")],
    "no_vax": [c for c in FEATS if not c.startswith("vax")],
    "sero_only": [c for c in FEATS if c.startswith("b_")],
    "target+shape": ["b_gm_target", "b_gm_all", "b_sd", "b_frac_floor", "age", "sex_F"],
    "target_only": ["b_gm_target"],
}
print("\nleave-one-cohort-out sweep (mean / worst fold)")
rows = []
for name, cols in SETS.items():
    for al in [1, 3, 10, 30, 100, 300]:
        m, w, n = cv(cols, al)
        rows.append(dict(features=name, alpha=al, cv_mean=m, cv_worst=w, folds=n))
sw = pd.DataFrame(rows)
print(sw.pivot(index="alpha", columns="features", values="cv_mean").round(3).to_string())

best = sw.sort_values("cv_mean", ascending=False).iloc[0]
print(f"\nbest on CV: features={best.features}  alpha={best.alpha}  "
      f"mean {best.cv_mean:+.3f}  worst {best.cv_worst:+.3f}  over {int(best.folds)} folds")

cols = SETS[best.features]
j = [FEATS.index(c) for c in cols]
pred = fit_predict(X[:, j], y, Xl[cols].values, float(best.alpha))

prev = pd.read_csv(os.path.join(HERE, "..", "best_0269", "submission.csv"))
out = prev.copy()
out["Task3.1"] = pd.Series(pred, index=LJI).reindex(out.participant_id).values   # not reversed
out.to_csv(os.path.join(OUT, "task3.1_I.csv"), index=False)
sw.to_csv(os.path.join(HERE, "version_I_sweep.csv"), index=False)
print(f"I: log2 range {pred.min():.2f}..{pred.max():.2f}  -> submissions/task3.1_I.csv")

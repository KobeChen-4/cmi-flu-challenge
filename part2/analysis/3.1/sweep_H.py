"""Sweep the knobs of version H and find out how many genuinely DIFFERENT
orderings of the LJI 40 it can produce.

Ten submissions so far include several pairs agreeing at rho > 0.9, i.e. the same
hypothesis submitted twice. Before spending more submissions, this groups every
parameter combination by the ordering it produces, so one submission per group
covers the whole space.

Knobs: ridge alpha, feature subset, target definition (relational vs the fixed
three strains), and whether the external PLOS cohort joins the training set.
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

sero = pd.concat([rd("publicData_serology.tsv"), rd("2025LJI_serology.tsv")], ignore_index=True)
sero = sero[sero.assay.str.lower() == "hai"].copy()
sero["v"] = pd.to_numeric(sero.value, errors="coerce")
sero = sero[sero.v > 0]
sero["l2"] = np.log2(sero.v)
sero["invax"] = pd.to_numeric(sero.virus_in_vaccine, errors="coerce").fillna(0)
meta = rd("participants.tsv").set_index("participant_id")
LJI = sorted(meta.index[meta.study_accession == "2025LJI"])

W0 = sero[sero.timepoint == "0"].pivot_table(index="participant_id", columns="virus_strain",
                                             values="l2", aggfunc="first")
W28 = sero[sero.timepoint == "28"].pivot_table(index="participant_id", columns="virus_strain",
                                               values="l2", aggfunc="first")
for c in V25:
    for W in (W0, W28):
        if c not in W.columns:
            W[c] = np.nan

VAXSTR = {}                     # study -> its own season's vaccine strains
for st, g in sero[sero.invax == 1].groupby("study_accession"):
    VAXSTR[st] = sorted(set(g.virus_strain))

y_rel = sero[(sero.timepoint == "28") & (sero.invax == 1)].groupby("participant_id").l2.mean()
y_fix = W28[V25].mean(axis=1, skipna=True)

ext = pd.read_csv(os.path.join(HERE, "external_hai.csv"))
ES = sorted({c[:-4] for c in ext.columns if c.endswith("__d0")})
e0 = pd.DataFrame(np.log2(ext[[f"{s}__d0" for s in ES]].values), columns=ES)
e28 = pd.DataFrame(np.log2(ext[[f"{s}__d28" for s in ES]].values), columns=ES)
to_pid = lambda s, se: (f"{SEAS[se]}.ID_{m.group(2)}"
                        if se in SEAS and (m := re.fullmatch(r"UGA(\d)-(\d+)", str(s).strip())) else None)
ext["pid"] = [to_pid(a, b) for a, b in zip(ext.subject, ext.season)]


def summaries(W, idx, vax_of):
    A = W.reindex(idx)
    out = {}
    gv, gn = [], []
    for i in idx:
        vs = [c for c in vax_of(i) if c in A.columns]
        row = A.loc[i]
        gv.append(row[vs].mean() if vs else np.nan)
        gn.append(row[[c for c in A.columns if c not in vs]].mean())
    out["b_gm_all"] = A.mean(1)
    out["b_gm_vax"] = pd.Series(gv, index=idx)
    out["b_gm_nonvax"] = pd.Series(gn, index=idx)
    out["b_gm_target"] = A[[c for c in V25 if c in A.columns]].mean(1)
    out["b_max"], out["b_min"] = A.max(1), A.min(1)
    out["b_sd"], out["b_range"] = A.std(1), A.max(1) - A.min(1)
    out["b_n"] = A.notna().sum(1).astype(float)
    out["b_frac_prot"] = (A >= PROT).sum(1) / A.notna().sum(1)
    out["b_frac_floor"] = (A <= FLOOR).sum(1) / A.notna().sum(1)
    return pd.DataFrame(out, index=idx)


pub_ids = [i for i in W28.index if i in W0.index and not str(i).startswith("2025LJI")]
Xp = summaries(W0, pub_ids, lambda i: VAXSTR.get(str(i).split(".")[0], []))
Xl = summaries(W0, LJI, lambda i: V25)
Xe = summaries(e0, list(ext.index[ext.season == "2024-2025"]),
               lambda i: [VIC, "H3N2 A/Massachusetts/18/2022_MDCK", AUS])
ye = e28.loc[Xe.index, V25].mean(axis=1)

vh = rd("participant_vaccineHistory.tsv")
vh["yes"] = vh.received.str.startswith("Yes")
vh = vh.assign(pid=vh.all_investigations.str.split("; ")).explode("pid").drop_duplicates(["pid", "vaccine_year"])
vg = vh.groupby("pid").yes
VX = pd.DataFrame({"vax_n_yes": vg.sum().astype(float), "vax_rate": vg.mean()})
for X, idx in [(Xp, pub_ids), (Xl, LJI)]:
    X[["vax_n_yes", "vax_rate"]] = VX.reindex(idx).values
    X["age"] = pd.to_numeric(meta.age, errors="coerce").reindex(idx).values
    X["sex_F"] = (meta.biological_sex == "Female").astype(float).where(
        meta.biological_sex.isin(["Male", "Female"])).reindex(idx).values
Xe["vax_n_yes"] = Xe["vax_rate"] = Xe["sex_F"] = np.nan
Xe["age"] = ext.loc[Xe.index, "age"].values

FEATS = list(Xp.columns)
SETS = {
    "cemil9": ["b_gm_all", "b_gm_vax", "b_gm_nonvax", "b_max", "b_min", "b_sd",
               "b_n", "b_range", "b_frac_prot"],
    "cemil9+demo": ["b_gm_all", "b_gm_vax", "b_gm_nonvax", "b_max", "b_min", "b_sd",
                    "b_n", "b_range", "b_frac_prot", "vax_n_yes", "vax_rate", "age", "sex_F"],
    "+floor": ["b_gm_all", "b_gm_vax", "b_gm_nonvax", "b_sd", "b_frac_prot",
               "b_frac_floor", "age", "sex_F"],
    "target_anchor": ["b_gm_target", "b_gm_nonvax", "b_sd", "age", "sex_F"],
    "vax_only": ["b_gm_vax"],
    "target_only": ["b_gm_target"],
}


def fit_predict(Xa, ya, Xb, alpha):
    med = np.nanmedian(Xa, axis=0)
    ia, ib = (~np.isfinite(Xa)).astype(float), (~np.isfinite(Xb)).astype(float)
    k = ia.std(axis=0) > 0
    Xa = np.column_stack([np.where(np.isfinite(Xa), Xa, med), ia[:, k]])
    Xb = np.column_stack([np.where(np.isfinite(Xb), Xb, med), ib[:, k]])
    st = K.Standardiser().fit(Xa)
    return K.Ridge(alpha).fit(st.transform(Xa), ya).predict(st.transform(Xb))


rows, preds = [], {}
for tname, yt in [("relational", y_rel), ("fixed3", y_fix)]:
    ids = [i for i in pub_ids if np.isfinite(yt.get(i, np.nan))]
    for use_ext in [False, True]:
        for sname, cols in SETS.items():
            Xa = Xp.loc[ids, cols].values
            ya, grp = yt.loc[ids].values, np.array([str(i).split(".")[0] for i in ids])
            sub = meta.loc[ids, "subject"].values
            if use_ext:
                keep = ~ext.loc[Xe.index, "pid"].isin(set(ids)).values
                Xa = np.vstack([Xa, Xe.loc[Xe.index[keep], cols].values])
                ya = np.concatenate([ya, ye.values[keep]])
                grp = np.concatenate([grp, np.full(keep.sum(), "external")])
                sub = np.concatenate([sub, [f"e{i}" for i in range(keep.sum())]])
            for al in [1, 3, 10, 30, 100, 300]:
                per = []
                for gname in sorted(set(grp)):
                    h = grp == gname
                    kp = (~h) & (~pd.Series(sub).isin(set(sub[h])).values)
                    if h.sum() < 20 or kp.sum() < 50:
                        continue
                    per.append(K.spearman(fit_predict(Xa[kp], ya[kp], Xa[h], al), ya[h]))
                tag = f"{tname}|{'ext' if use_ext else 'pub'}|{sname}|a{al}"
                preds[tag] = fit_predict(Xa, ya, Xl[cols].values, al)
                rows.append(dict(tag=tag, target=tname, data="ext" if use_ext else "pub",
                                 features=sname, alpha=al, n_train=len(ya),
                                 cv_mean=np.mean(per), cv_worst=np.min(per), folds=len(per)))

sw = pd.DataFrame(rows).sort_values("cv_mean", ascending=False)
P = pd.DataFrame(preds, index=LJI)

# group the combinations by the ordering they produce
tags, groups = list(P.columns), []
assigned = {}
for t in tags:
    for gi, g in enumerate(groups):
        if K.spearman(P[t].values, P[g[0]].values) >= 0.95:
            g.append(t); assigned[t] = gi; break
    else:
        assigned[t] = len(groups); groups.append([t])
sw["ordering_group"] = sw.tag.map(assigned)

print(f"{len(tags)} 个参数组合 -> {len(groups)} 个不同的排序簇 (rho>=0.95 算同一簇)\n")
rep = sw.sort_values(["ordering_group", "cv_mean"], ascending=[True, False]).groupby("ordering_group").head(1)
print("每簇 CV 最高的代表:")
print(rep[["ordering_group", "tag", "n_train", "cv_mean", "cv_worst", "folds"]].to_string(index=False))
print(f"\n簇大小: {[len(g) for g in groups]}")

prev = pd.read_csv(os.path.join(HERE, "..", "best_0269", "submission.csv"))
for _, r in rep.iterrows():
    o = prev.copy()
    o["Task3.1"] = pd.Series(preds[r.tag], index=LJI).reindex(o.participant_id).values
    o.to_csv(os.path.join(OUT, f"task3.1_S{int(r.ordering_group)}.csv"), index=False)
sw.to_csv(os.path.join(HERE, "sweep_H_results.csv"), index=False)
P.to_csv(os.path.join(HERE, "sweep_H_predictions.csv"))
print(f"\n每簇一份提交已写出: task3.1_S0..S{len(groups)-1}.csv (log2 尺度, 未取反)")

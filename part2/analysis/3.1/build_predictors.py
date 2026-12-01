"""Task 3.1 predictor table.

Outputs (same folder):
  model_predictors.csv           one row per participant_id (= person x study); training rows + LJI 40
  model_predictors_missing.csv   every candidate predictor, its coverage, kept or dropped and why
  model_predictors_by_study.csv  non-missing counts of the kept predictors, per study

Rules (Kobe, 2026-11-03):
  * rows    : training = public participants with a D28 HAI on any of the 3 vaccine strains (n=903);
              test = 2025LJI (n=40)
  * IDs     : participant_id, subject, study_accession, arm_id, vaccine, vaccine_arm, age, sex
  * the 3 Task 3.1 vaccine strains (D0 HAI) are always kept
  * any strain that was ever a vaccine strain (virus_in_vaccine == 1) gets an HAI column,
    kept if >=100 training individuals have it (LJI need not have it)
  * every other predictor: kept only if >=100 training individuals AND LJI has it
  * timepoints D0, D1, D7, each its own column
  * values on the raw scale (HAI = reciprocal titer, cytokine pg/ml, flow percentage)
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "../../data/cmi-flu-invited-prediction-challenge-part-2")
rd = lambda f: pd.read_csv(os.path.join(DATA, f), sep="\t", dtype=str)

V25 = ["H1N1 A/Victoria/4897/2022",
       "H3N2 A/District Of Columbia/27/2023_MDCK",
       "Vic B/Austria/1359417/2021"]
TPS = ["0", "1", "7"]
MIN_N = 100

# ------------------------------------------------------------------ rows
meta = rd("participants.tsv")
inv = rd("investigations.tsv").drop_duplicates("arm_id").set_index("arm_id")
ser = pd.concat([rd("publicData_serology.tsv"), rd("2025LJI_serology.tsv")], ignore_index=True)
ser["v"] = pd.to_numeric(ser.value, errors="coerce")

lab = ser[(ser.assay == "hai") & (ser.timepoint == "28") & ser.virus_strain.isin(V25)
          & (ser.v > 0) & (ser.study_accession != "2025LJI")]
TRAIN = sorted(set(lab.participant_id) & set(meta.participant_id))
LJI = sorted(meta.loc[meta.study_accession == "2025LJI", "participant_id"])
ROWS = TRAIN + LJI
is_tr = pd.Series([True] * len(TRAIN) + [False] * len(LJI), index=ROWS)

m = meta.set_index("participant_id").loc[ROWS]
base = pd.DataFrame({
    "participant_id": ROWS,
    "subject": m.subject.values,
    "study_accession": m.study_accession.values,
    "split": np.where(is_tr.values, "train", "test_LJI"),
    "arm_id": m.arm_id.values,
    "vaccine": inv.reindex(m.arm_id).vaccine.values,
    "vaccine_arm": inv.reindex(m.arm_id).arm_name.values,
    "age": pd.to_numeric(m.age, errors="coerce").values,
    "sex": m.biological_sex.replace("Unknown", np.nan).values,
}).set_index("participant_id", drop=False)
ID_COLS = list(base.columns)

cand = {}   # column -> Series over ROWS
info = {}   # column -> dict(category, source, timepoint, rule)


def add(col, s, category, source, tp, rule):
    cand[col] = s.reindex(ROWS)
    info[col] = dict(category=category, source=source, timepoint=tp, rule=rule)


# ------------------------------------------------------------- demographics / history
for c in ["race", "geolocation"]:
    add(c, m[c].replace("Unknown", np.nan), "demographic", "participants.tsv", "", "other")

vh = rd("participant_vaccineHistory.tsv")
vh["yes"] = vh.received.str.startswith("Yes")
vh = vh.assign(pid=vh.all_investigations.str.split("; ")).explode("pid")
vh = vh.drop_duplicates(["pid", "vaccine_year"])
g = vh.groupby("pid").yes
add("vacc_hist_n_recorded", g.size(), "vaccine history", "participant_vaccineHistory.tsv", "", "other")
add("vacc_hist_n_yes", g.sum(), "vaccine history", "participant_vaccineHistory.tsv", "", "other")

# ------------------------------------------------------------- serology
vacc_strains = set(ser.loc[ser.virus_in_vaccine == "1", "virus_strain"])
s = ser[ser.timepoint.isin(TPS) & (ser.v > 0)]
for (assay, strain, tp), d in s.groupby(["assay", "virus_strain", "timepoint"]):
    if assay == "hai" and strain in V25:
        rule = "task3.1_strain"
    elif assay == "hai" and strain in vacc_strains:
        rule = "vaccine_strain"
    else:
        rule = "other"
    add(f"{assay}_d{tp}__{strain}", d.groupby("participant_id").v.first(),
        "serology", "serology.tsv", tp, rule)

# ------------------------------------------------------------- cytokine / flow / AIM
def long_assay(files, key, valcol, cat, unit=None):
    d = pd.concat([rd(f) for f in files], ignore_index=True)
    if unit is not None:
        d = d[d.unit == unit]
    d = d[d.timepoint.isin(TPS)]
    d["v"] = pd.to_numeric(d[valcol], errors="coerce")
    for (k, tp), x in d.groupby([key, "timepoint"]):
        add(f"{cat}_d{tp}__{k}", x.groupby("participant_id").v.mean(), cat, "+".join(files), tp, "other")

long_assay(["publicData_cytokine.tsv", "2025LJI_cytokine.tsv"], "analyte", "value", "cytokine")
# LJI flow is reported only as 'percentage'; other units are not the same measurement
long_assay(["publicData_ex_vivo_flow.tsv", "2025LJI_ex_vivo_flow.tsv"], "name", "value", "flow",
           unit="percentage")
aim = rd("2025LJI_aim.tsv")
aim["name"] = aim.stimulation + "|" + aim.name
d = aim[aim.timepoint.isin(TPS)].assign(v=lambda x: pd.to_numeric(x.value, errors="coerce"))
for (k, tp), x in d.groupby(["name", "timepoint"]):
    add(f"aim_d{tp}__{k}", x.groupby("participant_id").v.mean(), "aim", "2025LJI_aim.tsv", tp, "other")

# HLA: one column per locus (allele pair)
hla = rd("participant_hla.tsv")
hla = hla.assign(pid=hla.all_investigations.str.split("; ")).explode("pid")
for loc, x in hla.groupby("locus_name"):
    x = x.drop_duplicates("pid").set_index("pid")
    add(f"hla__{loc}", x.allele_1 + "/" + x.allele_2,
        "hla", "participant_hla.tsv", "", "other")

# ------------------------------------------------------------- filter
rep = []
for col, s_ in cand.items():
    n_tr = int(s_[is_tr].notna().sum())
    n_lji = int(s_[~is_tr].notna().sum())
    r = info[col]["rule"]
    if r == "task3.1_strain":
        keep, why = True, "forced (Task 3.1 vaccine strain)"
    elif r == "vaccine_strain":
        keep = n_tr >= MIN_N
        why = "vaccine strain, >=100 train" if keep else "vaccine strain, <100 train"
    else:
        if n_lji == 0:
            keep, why = False, "LJI does not have it"
        elif n_tr < MIN_N:
            keep, why = False, "<100 train"
        else:
            keep, why = True, ">=100 train and LJI has it"
    rep.append(dict(predictor=col, **info[col], n_train=n_tr, n_train_total=len(TRAIN),
                    pct_missing_train=round(100 * (1 - n_tr / len(TRAIN)), 1),
                    n_LJI=n_lji, pct_missing_LJI=round(100 * (1 - n_lji / len(LJI)), 1),
                    kept=keep, reason=why))

# high-dimensional assays: gate on participant counts (no training row reaches 100 at any timepoint)
def hd_gate(files, label):
    pts = []
    for f in files:
        x = pd.read_csv(os.path.join(DATA, f), sep="\t", usecols=["participant_id", "timepoint"],
                        dtype=str).drop_duplicates()
        pts.append(x)
    x = pd.concat(pts)
    x = x[x.timepoint.isin(TPS)]
    for tp in TPS:
        ids = set(x.loc[x.timepoint == tp, "participant_id"])
        n_tr, n_lji = len(ids & set(TRAIN)), len(ids & set(LJI))
        rep.append(dict(predictor=f"{label}_d{tp}__<all features>", category=label, source="+".join(files),
                        timepoint=tp, rule="other", n_train=n_tr, n_train_total=len(TRAIN),
                        pct_missing_train=round(100 * (1 - n_tr / len(TRAIN)), 1), n_LJI=n_lji,
                        pct_missing_LJI=round(100 * (1 - n_lji / len(LJI)), 1), kept=False,
                        reason="<100 train" if n_lji else "LJI does not have it"))

if os.environ.get("SKIP_HD") != "1":
    rn = sorted(f for f in os.listdir(DATA) if f.startswith("publicData_rnaseq_")) + ["2025LJI_rnaseq.tsv"]
    hd_gate(rn, "rnaseq")
    hd_gate(["publicData_bulkBCR.tsv", "2025LJI_bulkBCR.tsv"], "bulkBCR")

rep = pd.DataFrame(rep)
kept = rep[rep.kept].predictor.tolist()

# order: forced strains, other vaccine strains, other serology, rest
order = {"task3.1_strain": 0, "vaccine_strain": 1}
rk = rep[rep.kept].assign(o=lambda d: d.rule.map(order).fillna(2)).sort_values(["o", "category", "predictor"])
kept = rk.predictor.tolist()

out = pd.concat([base[ID_COLS].reset_index(drop=True),
                 pd.DataFrame({c: cand[c].values for c in kept})], axis=1)
out.to_csv(os.path.join(HERE, "model_predictors.csv"), index=False)

rep = rep.assign(o=lambda d: (~d.kept).astype(int) * 10 + d.rule.map(order).fillna(2))
rep.sort_values(["o", "category", "predictor"]).drop(columns="o") \
   .to_csv(os.path.join(HERE, "model_predictors_missing.csv"), index=False)

# ID columns' own missingness, appended for completeness
idm = pd.DataFrame([dict(predictor=c, n_train=int(out.loc[out.split == "train", c].notna().sum()),
                         n_LJI=int(out.loc[out.split != "train", c].notna().sum()))
                    for c in ID_COLS])

bys = out.groupby("study_accession")[ID_COLS[5:] + kept].apply(lambda d: d.notna().sum())
bys.insert(0, "n_rows", out.groupby("study_accession").size())
bys.T.to_csv(os.path.join(HERE, "model_predictors_by_study.csv"))

print(f"rows: {len(TRAIN)} train + {len(LJI)} LJI; predictors kept {len(kept)} of {len(rep)} candidates")
print(idm.to_string(index=False))
print(rep[rep.kept][["predictor", "n_train", "pct_missing_train", "n_LJI", "reason"]].to_string(index=False))
print(rep.groupby(["category", "kept"]).size())

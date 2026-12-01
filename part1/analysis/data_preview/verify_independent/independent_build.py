"""Independent rebuild of the task 1.1 / 1.2 feature tables.

Written from the official task sheet (`Prediction tasks (1).xlsx`) only.
Does NOT import cmiflu.py. Design choices that differ from cmiflu.py on purpose:

  * baseline is decided by PARSING the timepoint ("Pre-vacc" or a number <= 0),
    not by a hard-coded list -> anything unusual is reported, not dropped.
  * the Pre-vacc value is the file's own "Pre-vacc" row when it exists; otherwise
    the mean of the raw baseline draws (the sheet's footnote). Whether the file's
    Pre-vacc actually equals that mean is CHECKED and reported.
  * flow features are keyed on (name, population_definition, unit), so any place
    where one `name` hides several gates or units is reported instead of averaged.
  * labels refuse to average: a participant with >1 row for the target at the
    target timepoint is reported.
  * arms use investigations_260821.tsv (the 2026-08-21 update).
"""
import os, sys, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# Same rule as cmiflu.py: CMIFLU_DATA overrides the default in-repo location.
D = os.environ.get("CMIFLU_DATA", HERE + "/../../../data/cmi-flu-first-prediction-challenge").rstrip("/") + "/"
OUT = HERE + "/out/"   # git-ignored; the compare_*.csv files committed here were made from it
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 100)

def rd(name):
    return pd.read_csv(D + name, sep="\t", dtype={"timepoint": str}, low_memory=False)

def tp_num(s):
    """timepoint string -> float, NaN for 'Pre-vacc' or anything non-numeric."""
    return pd.to_numeric(s, errors="coerce")

def is_baseline(tp):
    n = tp_num(tp)
    return (tp == "Pre-vacc") | (n <= 0)

def report_timepoints(df, label):
    tps = df.timepoint.unique()
    odd = [t for t in tps if t != "Pre-vacc" and pd.isna(pd.to_numeric(t, errors="coerce"))]
    print(f"[{label}] timepoints: {sorted(tps, key=lambda t: (t=='Pre-vacc', tp_num(pd.Series([t]))[0] if t!='Pre-vacc' else 0))}  non-numeric-non-Prevacc: {odd}")

# ------------------------------------------------------------------ people
def people():
    p = rd("participants.tsv")
    assert not p.participant_id.duplicated().any()
    inv = rd("investigations_260821.tsv")
    assert not inv.arm_id.duplicated().any()
    out = p.set_index("participant_id")[["subject", "study_accession", "arm_id", "biological_sex", "race", "age"]]
    out = out.join(inv.set_index("arm_id")[["arm_name", "arm_description", "vaccine", "vaccine_season"]], on="arm_id")
    # Non-flu arm: name OR description says saline/placebo/pneumo*, or vaccine column is a non-flu product.
    txt = (out.arm_name.fillna("") + " | " + out.arm_description.fillna(""))
    nonflu_txt = txt.str.contains(r"saline|placebo|pneu", case=False, regex=True)
    vac = out.vaccine.fillna("")
    flu_words = r"TIV|QIV|IIV|LAIV|flu|influenza|H5N1|H7N9|pandemic|seasonal"
    nonflu_vac = (vac != "") & ~vac.str.contains(flu_words, case=False, regex=True)
    out["is_flu_arm"] = ~(nonflu_txt | nonflu_vac)
    out["nonflu_reason"] = np.where(nonflu_txt, "arm text", np.where(nonflu_vac, "vaccine column", ""))
    return out

# ------------------------------------------------------------------ baseline block
def baseline_block(df, key_cols, prefix, label):
    """One row per participant, one column per feature key, value = Pre-vacc.

    Uses the file's own 'Pre-vacc' row; if absent, mean of numeric-<=0 draws.
    Reports (a) odd timepoint labels, (b) participants where Pre-vacc != mean of
    raw draws, (c) keys with >1 row per participant/timepoint (would be averaged
    by a pivot).
    """
    report_timepoints(df, label)
    b = df[is_baseline(df.timepoint)].copy()
    b["key"] = b[key_cols].astype(str).agg(" || ".join, axis=1)
    # duplicates within (participant, timepoint, key)
    dup = b.groupby(["participant_id", "timepoint", "key"]).size()
    dup = dup[dup > 1]
    if len(dup):
        print(f"[{label}] WARNING {len(dup)} (participant,timepoint,key) groups have >1 row -> a name-keyed pivot averages them")
    b = b.groupby(["participant_id", "timepoint", "key"], as_index=False).value.mean()   # only collapses true dups
    pre = b[b.timepoint == "Pre-vacc"].pivot(index="participant_id", columns="key", values="value")
    raw = b[b.timepoint != "Pre-vacc"]
    rawmean = raw.groupby(["participant_id", "key"]).value.mean().unstack()
    rawn = raw.groupby(["participant_id", "key"]).value.size().unstack()
    # check Pre-vacc == mean(raw draws) where both exist
    both = pre.stack().to_frame("pre").join(rawmean.stack().to_frame("rawmean"), how="inner")
    rel = ((both.pre - both.rawmean).abs() / both.pre.abs().clip(lower=1e-12))
    bad = both[rel > 1e-6]
    print(f"[{label}] Pre-vacc vs mean(raw baseline draws): {len(both)} cells compared, {len(bad)} differ (>1e-6 rel)")
    if len(bad):
        bb = bad.reset_index().merge(df[["participant_id","study_accession"]].drop_duplicates(), on="participant_id")
        print(bb.groupby("study_accession").size().rename("cells_differing").to_string())
        bb.to_csv(OUT + f"prevacc_mismatch_{prefix}.csv", index=False)
    # combine: file Pre-vacc preferred, else raw mean
    feat = pre.combine_first(rawmean)
    only_raw = feat.notna() & pre.reindex_like(feat).isna()
    print(f"[{label}] cells filled from raw draws because no Pre-vacc row: {int(only_raw.values.sum())}")
    feat.columns = [prefix + "_" + c for c in feat.columns]
    return feat, rawn

def clean_col(c):
    return re.sub(r"[/ (),]+", "_", c).strip("_")

# ------------------------------------------------------------------ labels
def label_11():
    c = rd("publicData_cytokine.tsv")
    ip = c[c.analyte == "IP10"]
    assert (ip.unit == "pg/ml").all()
    dup = ip.groupby(["participant_id","timepoint"]).size()
    assert (dup == 1).all(), "IP10 has duplicate rows"
    w = ip.pivot(index="participant_id", columns="timepoint", values="value")
    # the denominator, by the footnote: Pre-vacc row if present, else mean of baseline draws
    base_cols = [t for t in w.columns if t != "Pre-vacc" and tp_num(pd.Series([t]))[0] <= 0]
    denom = w["Pre-vacc"] if "Pre-vacc" in w else pd.Series(np.nan, index=w.index)
    denom = denom.fillna(w[base_cols].mean(axis=1))
    y = (w["1"] / denom).dropna().to_frame("y")
    print(f"[1.1 label] participants with D1 and a baseline: {len(y)}  (D1 present {w['1'].notna().sum()}, Pre-vacc row present {w['Pre-vacc'].notna().sum()})")
    return y

def label_12():
    f = rd("publicData_ex_vivo_flow.tsv")
    m = f[(f.name == "Classical_monocytes") & (f.timepoint == "1")]
    dup = m.groupby("participant_id").size()
    if (dup > 1).any():
        print(f"[1.2 label] WARNING {int((dup>1).sum())} participants have >1 Classical_monocytes row at D1:")
        print(m[m.participant_id.isin(dup[dup>1].index)][["participant_id","study_accession","population_definition","unit","value"]].to_string())
    y = m.groupby("participant_id").agg(y=("value","mean"), y_unit=("unit","first"), y_definition=("population_definition","first"), y_nrows=("value","size"))
    print(f"[1.2 label] participants with Classical_monocytes at D1: {len(y)}")
    print(y.join(f[["participant_id","study_accession"]].drop_duplicates().set_index("participant_id")).groupby(["study_accession","y_unit","y_definition"]).size().to_string())
    return y

# ------------------------------------------------------------------ vaccine history
def vax(table):
    v = rd("participant_vaccineHistory.tsv")
    yes = v[v.received.str.startswith("Yes", na=False)]
    t = table[["subject", "vaccine_season"]].reset_index()
    m = t.merge(yes[["subject", "vaccine_year"]], on="subject", how="left")
    m["prior"] = m.vaccine_year < m.vaccine_season
    m["last"] = m.vaccine_year == m.vaccine_season - 1
    g = m.groupby("participant_id").agg(has_hist=("vaccine_year", lambda s: s.notna().any()),
                                        vax_n_prior=("prior", "sum"), vax_prior_season=("last", "max"))
    g.loc[~g.has_hist, ["vax_n_prior", "vax_prior_season"]] = np.nan
    g.loc[table.vaccine_season.reindex(g.index).isna(), ["vax_n_prior", "vax_prior_season"]] = np.nan
    return g[["vax_n_prior", "vax_prior_season"]].astype(float)

# ------------------------------------------------------------------ build
def build(task):
    print(f"\n#################### TASK {task}")
    y = label_11() if task == "1.1" else label_12()
    t = y.join(people())
    print("[rows] by study:", t.study_accession.value_counts().to_dict())
    print("[rows] non-flu arms:", t[~t.is_flu_arm].groupby(["study_accession","arm_name","nonflu_reason"]).size().to_dict())
    print("[rows] subjects appearing twice (two participant_ids) inside this table:", int((t.subject.value_counts() > 1).sum()))
    blocks = {}
    # cytokine, keyed by analyte
    cy, _ = baseline_block(rd("publicData_cytokine.tsv"), ["analyte"], "cyto", "public cytokine")
    # serology (2026-08-21 file), keyed by assay + strain
    se, _ = baseline_block(rd("publicData_serology_260821.tsv"), ["assay", "virus_strain"], "sero", "public serology_260821")
    # flow, keyed by the FULL identity (name, definition, unit)
    fl, _ = baseline_block(rd("publicData_ex_vivo_flow.tsv"), ["name", "population_definition", "unit"], "flowfull", "public flow")
    # and by name only, to mirror the sheet's `name=` convention (this is where averaging can happen)
    fn, _ = baseline_block(rd("publicData_ex_vivo_flow.tsv"), ["name"], "flow", "public flow (name only)")
    for b in (cy, se, fn, fl):
        t = t.join(b)
    t = t.join(vax(t))
    # drop all-empty columns, but SAY which
    empty = [c for c in t.columns if t[c].isna().all()]
    print(f"[cols] all-empty columns dropped: {len(empty)}")
    t = t.drop(columns=empty)
    # rename to cmiflu's cleaned style for the name-only / cyto / sero columns so they can be compared
    ren = {c: clean_col(c) for c in t.columns if not c.startswith("flowfull_")}
    t = t.rename(columns=ren)
    t.index.name = "participant_id"
    t.to_csv(OUT + f"indep_task{task}_features.csv")
    print(f"[done] wrote indep_task{task}_features.csv {t.shape}")
    return t

if __name__ == "__main__":
    for task in sys.argv[1:] or ["1.1", "1.2"]:
        build(task)

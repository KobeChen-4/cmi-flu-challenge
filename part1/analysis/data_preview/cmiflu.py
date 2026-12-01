"""Shared helpers for the CMI-Flu challenge. Every task notebook imports this."""

import os
from pathlib import Path
import pandas as pd
import numpy as np

# Where the Kaggle release lives. Default: <repo>/data/cmi-flu-first-prediction-challenge/.
# Set the environment variable CMIFLU_DATA to point anywhere else (a cluster scratch
# directory, an external drive) without editing this file. scripts/check_data.py
# verifies that whatever is at this path is the same release the notebooks were run on.
_DEFAULT_DATA = (Path(__file__).resolve().parent / ".." / ".."
                 / "data" / "cmi-flu-first-prediction-challenge")
DATA = Path(os.environ.get("CMIFLU_DATA", _DEFAULT_DATA)).expanduser().resolve()

# Timepoints usable as FEATURES in Part 1.
#
# The restriction is not about leakage -- it is that the 40 held-out LJI donors
# were released with baseline data only. A feature measured after vaccination is
# blank for them at prediction time, so a model trained on it cannot be applied.
# Labels, by contrast, ARE post-vaccination (D1 / D7 / D28 / D365) by definition.
#
# Part 2 (from 2026-10-20) adds Day 0/1/7 as legal features. Pass a different
# `timepoints` argument then -- nothing else needs to change.
BASELINE = ["Pre-vacc", "0", "-14", "-7", "-5", "-21"]
PART2 = BASELINE + ["1", "7"]

# The three assays that flatten into a feature table:
# (public file, LJI file, columns forming the feature name, column prefix)
ASSAYS = [
    ("publicData_cytokine.tsv",     "2025LJI_cytokine.tsv",     ["analyte"],               "cyto"),
    ("publicData_serology.tsv",     "2025LJI_serology.tsv",     ["assay", "virus_strain"], "sero"),
    ("publicData_ex_vivo_flow.tsv", "2025LJI_ex_vivo_flow.tsv", ["name"],                  "flow"),
]

# The 12 challenge strains used by tasks 2.2 and 2.3.
# TODO verify against all_challenge_virus_strains.txt on Google Drive.
CHALLENGE_STRAINS = [
    "H1N1 A/Brisbane/2/2018", "H1N1 A/California/7/2009",
    "H1N1 A/Victoria/2570/2019", "H1N1 A/Victoria/4897/2022",
    "H3N2 A/Darwin/9/2021", "H3N2 A/District Of Columbia/27/2023_MDCK",
    "H3N2 A/Massachusetts/18/2022_MDCK", "H3N2 A/Pennsylvania/525/2025",
    "H3N2 A/Tasmania/503/2020", "Vic B/Austria/1359417/2021",
    "Vic B/Colorado/6/2017", "Vic B/Washington/2/2019",
]

# The 3 strains in the 2025-26 vaccine, used by task 2.1. Subset of the 12 above.
VACCINE_STRAINS = [
    "H1N1 A/Victoria/4897/2022",
    "H3N2 A/District Of Columbia/27/2023_MDCK",
    "Vic B/Austria/1359417/2021",
]

# Kaggle reissued two files on 2026-08-21 and left the original names in place.
# The reissues are the ones the feature tables on disk were built from, so read()
# redirects the old names here rather than every call site remembering to.
# The only real change is `virus_in_vaccine`: 49,450 rows corrected, and a third
# level "unknown" (43,284 rows) that the July file coded as "0" -- the column is a
# STRING in the reissue, so `== 1` silently matches nothing. `investigations` also
# gains vaccine_season / vaccine for several arms (e.g. SDY56 NA -> 2010).
REISSUED = {
    "investigations.tsv":      "investigations_260821.tsv",
    "publicData_serology.tsv": "publicData_serology_260821.tsv",
}


def read(name):
    """Read one data file. Force timepoint to string so '0' and 0 don't mix.

    virus_in_vaccine (serology only) is read as a string too: the reissue codes it
    "0" / "1" / "unknown", and left to pandas the column comes back as a chunk-wise
    mix of int and str with a DtypeWarning, so `== "1"` would miss some rows.
    """
    return pd.read_csv(DATA / REISSUED.get(name, name), sep="\t",
                       dtype={"timepoint": str, "virus_in_vaccine": str})


def people():
    """One row per participant_id: subject, study, arm, demographics, is_flu_arm."""
    p = read("participants.tsv").drop_duplicates("participant_id").set_index("participant_id")
    arms = read("investigations.tsv").drop_duplicates("arm_id").set_index("arm_id")
    out = p[["subject", "study_accession", "arm_id", "biological_sex", "race", "age"]]
    out = out.join(arms[["arm_name", "vaccine", "vaccine_season"]], on="arm_id")
    # People who did NOT get a flu vaccine (placebo or a different vaccine).
    # All 40 held-out LJI donors received TIV, so these are not comparable.
    out["is_flu_arm"] = ~out.arm_name.str.contains("Saline|Pneunomax|Placebo",
                                                   case=False, na=False)
    return out


def wide(name, feature_cols, prefix, timepoints=None):
    """Flatten the baseline rows of a long table: one row per person, one column per feature."""
    df = read(name)
    df = df[df.timepoint.isin(timepoints or BASELINE)]
    col = df[feature_cols].astype(str).agg("_".join, axis=1)
    col = col.str.replace(r"[/ (),]+", "_", regex=True).str.strip("_")
    df = df.assign(col=prefix + "_" + col)
    # A person may have several baseline draws (-21, -7, 0 ...). Taking the mean
    # matches the official definition: Pre-vacc = mean of all baseline measurements.
    return df.pivot_table(index="participant_id", columns="col", values="value", aggfunc="mean")


def add_all_assays(table, timepoints=None):
    """Left-join every assay's baseline block. Returns (table, columns LJI also has).

    Left join, not intersection: the row count stays fixed at the labelled people
    and missing sources just leave blanks. The missing pattern is the evidence
    for whether to impute.
    """
    lji = set()
    for public_file, lji_file, cols, prefix in ASSAYS:
        table = table.join(wide(public_file, cols, prefix, timepoints))
        lji |= set(wide(lji_file, cols, prefix, timepoints).columns)
    return table, lji


def vax_features(table):
    """Prior-vaccination features: number of prior seasons, and whether last season counted.

    Caveats: keyed by subject (not participant_id), year granularity only, and it
    needs BOTH a vaccine_season anchor AND the subject to appear in
    participant_vaccineHistory.tsv.

    SDY56 returns NaN for all 70 subjects. The 2026-08-21 data update filled in
    its vaccine_season (2010), so the anchor is no longer the blocker -- none of
    its 70 subjects appear in participant_vaccineHistory.tsv at all. Verified
    2026-09-04; an earlier version of this note blamed the missing season.
    """
    v = read("participant_vaccineHistory.tsv")
    years = v[v.received.str.startswith("Yes", na=False)].groupby("subject").vaccine_year.apply(set)

    def n_prior(row):
        got = years.get(row.subject)
        if got is None or pd.isna(row.vaccine_season):
            return np.nan
        return sum(y < row.vaccine_season for y in got)

    def last_season(row):
        got = years.get(row.subject)
        if got is None or pd.isna(row.vaccine_season):
            return np.nan
        return float(row.vaccine_season - 1 in got)

    return pd.DataFrame({"vax_n_prior": table.apply(n_prior, axis=1),
                         "vax_prior_season": table.apply(last_season, axis=1)},
                        index=table.index)


def drop_empty(table):
    """Drop columns that are entirely missing."""
    empty = [c for c in table.columns if table[c].isna().all()]
    print(f"dropped {len(empty)} all-empty columns: "
          f"{table.shape[1]} -> {table.shape[1] - len(empty)}")
    return table.drop(columns=empty)


def coverage(table, prefix, lji=None):
    """Non-null count and rate per column; flag whether LJI has that column too.

    A column LJI lacks is useless at prediction time -- flag it, never silently drop it.
    """
    cols = [c for c in table.columns if c.startswith(prefix + "_")]
    r = pd.DataFrame({"n_present": table[cols].notna().sum(),
                      "pct_present": (table[cols].notna().mean() * 100).round(1)})
    if lji is not None:
        r["in_LJI"] = [c in lji for c in r.index]
    return r.sort_values("pct_present", ascending=False)


def curve(table, prefix, rows=None):
    """Add columns best-covered first; count people still complete at each step.

    Where the curve drops steepest is the impute-or-drop decision point.
    """
    d = table if rows is None else table[rows]
    cols = [c for c in table.columns if c.startswith(prefix + "_")]
    cov = d[cols].notna().mean().sort_values(ascending=False)
    return pd.DataFrame([
        {"n_cols": k + 1,
         "added": cov.index[k],
         "col_pct_present": round(cov.iloc[k] * 100, 1),
         "n_complete": int(d[list(cov.index[:k + 1])].notna().all(axis=1).sum())}
        for k in range(len(cov))
    ])


def ids_in(name):
    """participant_ids present in a large file. Streams one column, so memory is flat."""
    got = set()
    for chunk in pd.read_csv(DATA / name, sep="\t",
                             usecols=["participant_id"], chunksize=2_000_000):
        got.update(chunk.participant_id.dropna().unique())
    return got


def build_feature_table(y, timepoints=None):
    """Standard pipeline: skeleton -> all assay baselines -> vax history -> drop empties."""
    table = y.join(people())
    table, lji_cols = add_all_assays(table, timepoints)
    table = table.join(vax_features(table))
    table = drop_empty(table)
    table.index.name = "participant_id"
    return table, lji_cols


# ---------------------------------------------------------------- task labels

def label(task):
    """Build the target y for one task. Index is participant_id, column 'y'.

    Tasks 1.4 and 2.1 are deliberately absent: neither target can be built from
    public data. See task1.4.ipynb and task2.1.ipynb for the evidence.
    """
    if task == "1.1":
        # IP10 fold change. The denominator is given for the held-out donors,
        # so this is really about predicting the relative rise.
        c = read("publicData_cytokine.tsv")
        w = c[c.analyte == "IP10"].pivot_table(index="participant_id",
                                               columns="timepoint", values="value")
        y = w[["Pre-vacc", "1"]].dropna()
        y["y"] = y["1"] / y["Pre-vacc"]
        return y[["y"]]

    if task in ("1.2", "1.3"):
        population, tp = {"1.2": ("Classical_monocytes", "1"),
                          "1.3": ("Antibody-secreting_cells_(ASC)", "7")}[task]
        f = read("publicData_ex_vivo_flow.tsv")
        f = f[(f.name == population) & (f.timepoint == tp)]
        return f.groupby("participant_id")[["value"]].mean().rename(columns={"value": "y"})

    if task in ("2.2", "2.3"):
        tp = {"2.2": "28", "2.3": "365"}[task]
        s = read("publicData_serology.tsv")
        hit = s[(s.assay == "hai") & s.virus_strain.isin(CHALLENGE_STRAINS)
                & (s.timepoint == tp) & (s.value > 0)]
        # Geometric mean = mean of logs, exponentiated back.
        y = np.exp(hit.assign(lg=np.log(hit.value))
                   .groupby("participant_id").lg.mean()).to_frame("y")
        y["n_strains"] = hit.groupby("participant_id").virus_strain.nunique()
        return y

    raise ValueError(f"no public target for task {task}")


BUILDABLE_TASKS = ["1.1", "1.2", "1.3", "2.2", "2.3"]

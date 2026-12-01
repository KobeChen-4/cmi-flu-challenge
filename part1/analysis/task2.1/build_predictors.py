"""
Task 2.1 - predictor table.

Built from the raw tsv against the official task-sheet definition. Imports nothing
from cmiflu.py, so that a diff against another build is evidence rather than the
same code agreeing with itself.

TARGET (training rows only)
    y = geometric mean of D28 HAI titre over the subject's OWN vaccine strains.

    The sheet names three 2025-26 strains, but measurement (01_target_definition)
    shows H3N2 A/District Of Columbia/27/2023_MDCK has ZERO public D28 HAI rows and
    NO public subject carries all three. The literal target is unbuildable in
    training. The season-relative reading - the strains actually in the shot this
    subject received - is the only definition with training data behind it, and it
    reduces to exactly the three named strains on the 2025LJI side.

    Vaccine strains come from virus_in_vaccine == "1" in the _260821 reissue. That
    column is a STRING there and carries a third level "unknown" (43,284 rows) that
    the July file coded as "0"; `== 1` silently matches nothing. "unknown" rows are
    excluded from the vaccine-strain set but still counted in the all-strain
    baseline.

TRIVALENT ALIGNMENT
    The 2025-26 vaccine is trivalent: one H1N1, one H3N2, one B/Victoria. Older
    seasons were often quadrivalent, adding a B/Yamagata strain. At prediction time
    the 40 LJI donors have a THREE-strain baseline; a four-strain one does not exist
    for them. Training on a four-strain feature and predicting from a three-strain
    one feeds the model two different quantities, so `y` and `hai_base_vacc_*` here
    exclude the Yamagata lineage.

    Measured: with the target built the LJI way, the aligned feature scores +0.5481
    against +0.5327 for the Yamagata-inclusive one. The effect is alignment, not
    anything about Yamagata - flip the target to the Yamagata-inclusive version and
    the winner flips too (+0.5635 vs +0.5358). Per strain, the Yamagata lineage is
    not unusual at all: its four strains span rho 0.504-0.844 and the lowest of the
    14 well-supported strains is one of them.

    `y_quad` and `hai_base_vacc4_gm` keep the all-strain version for 05 to test
    against; at a single feature the target choice is provably irrelevant (ridge
    cannot reorder a one-dimensional prediction and Spearman reads only order), so
    it can only be settled with several features in play.

RAW VALUES ONLY
    By design, no normalisation and no imputation is baked in here. Both depend
    on the CV fold. Ranking within study, the constant fill for block-missing
    columns, and any imputation all happen inside the fold, in the notebooks.
"""
import os, re
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("CMIFLU_DATA", HERE.parents[1] / "data" / "cmi-flu-first-prediction-challenge"))
REF  = DATA.parent / "reference_files"
OUT  = HERE / "task2.1_predictors.csv"

BASELINE = {"Pre-vacc", "0", "-14", "-7", "-5", "-21"}
NEVER_VACCINATED = 99      # sentinel years-since for someone with no prior flu shot.
                           # Any large number works: within-study ranking only needs
                           # them at the "longest ago" end. 99 is far outside the real
                           # range (max observed gap is under 30 years).

def lineage(strain):
    """First token of the standardised name: H1N1 / H3N2 / Vic / Yam."""
    return strain.str.split().str[0]


def rd(n):
    return pd.read_csv(DATA / n, sep="\t", dtype={"timepoint": str, "virus_in_vaccine": str},
                       low_memory=False)

def gm(s):
    """Geometric mean, ignoring non-positive values."""
    s = pd.to_numeric(s, errors="coerce")
    s = s[s > 0]
    return np.exp(np.log(s).mean()) if len(s) else np.nan

def slug(x):
    return re.sub(r"[^0-9A-Za-z]+", "_", x).strip("_")

# ---------------------------------------------------------------- load
VACC3 = [l.strip() for l in open(REF / "vaccine_strains_2025.txt") if l.strip()]
CH12  = [l.strip() for l in open(REF / "all_challenge_virus_strains.txt") if l.strip()][1:]

pub = rd("publicData_serology_260821.tsv")
lji = rd("2025LJI_serology.tsv")
inv = rd("investigations_260821.tsv")
ppl = pd.read_csv(DATA / "participants.tsv", sep="\t")
vh  = pd.read_csv(DATA / "participant_vaccineHistory.tsv", sep="\t")

for d in (pub, lji):
    for c in ("virus_strain", "assay", "virus_in_vaccine", "timepoint"):
        d[c] = d[c].astype(str).str.strip()
    d["value"] = pd.to_numeric(d["value"], errors="coerce")

pub_h, lji_h = pub[pub.assay == "hai"], lji[lji.assay == "hai"]

# 2025LJI carries no trustworthy virus_in_vaccine flag; its vaccine strains are the
# three in vaccine_strains_2025.txt by definition of the challenge.
lji_h = lji_h.assign(virus_in_vaccine=np.where(lji_h.virus_strain.isin(VACC3), "1", "0"))

pub_h = pub_h.assign(lineage=lineage(pub_h.virus_strain))
lji_h = lji_h.assign(lineage=lineage(lji_h.virus_strain))

# Per-subtype vaccine-strain baselines (hai_base_H1N1_gm / _H3N2_gm / _B_gm) were built
# here and removed on 2026-09-16. On the LJI side the three are exactly the baselines
# against the three target strains and their geomean reproduces hai_base_vacc_gm to
# 1.3e-16 - but that identity holds for only 56% of training rows. The rest received a
# QUADRIVALENT vaccine carrying a second B strain from the Yamagata lineage, which lands
# in hai_base_vacc_gm but in no subtype column (no Yam column exists, the LJI panel has
# no Yamagata strain). The same three columns therefore decompose different quantities on
# the two sides. Measured cost on top of that: requiring all three non-missing drops the
# fold count from 37 to 24, for a delta of -0.0015. See 04_imputation.ipynb.

# ---------------------------------------------------------------- target
d28  = pub_h[(pub_h.timepoint == "28") & (pub_h.virus_in_vaccine == "1")]
d28_3 = d28[d28.lineage != "Yam"]
y      = d28_3.groupby("participant_id").value.apply(gm).rename("y")
ny     = d28_3.groupby("participant_id").virus_strain.nunique().rename("y_n_strains")
y_quad = d28.groupby("participant_id").value.apply(gm).rename("y_quad")

# ---------------------------------------------------------------- features
def baseline_block(h, tag):
    b = h[h.timepoint.isin(BASELINE)]
    # one value per (participant, strain): prefer the file's own Pre-vacc row,
    # else the mean of the raw draws
    pre = b[b.timepoint == "Pre-vacc"].groupby(["participant_id", "virus_strain"]).value.mean()
    oth = b[b.timepoint != "Pre-vacc"].groupby(["participant_id", "virus_strain"]).value.mean()
    val = pre.combine_first(oth).rename("value").reset_index()
    flag = (b.groupby(["participant_id", "virus_strain"]).virus_in_vaccine
             .agg(lambda x: "1" if (x == "1").any() else x.iloc[0]).rename("viv").reset_index())
    val = val.merge(flag, on=["participant_id", "virus_strain"], how="left")

    val["lineage"] = lineage(val.virus_strain)
    vac4 = val[val.viv == "1"]                       # everything that was in the shot
    vac  = vac4[vac4.lineage != "Yam"]               # the trivalent part, as LJI has it
    out = pd.DataFrame({
        "hai_base_vacc_gm":  vac.groupby("participant_id").value.apply(gm),
        "hai_base_vacc_max": vac.groupby("participant_id").value.max(),
        "hai_base_vacc_min": vac.groupby("participant_id").value.min(),
        # the all-strain panel geomean stays as measured: panels differ wildly between
        # studies (47 strains in 2016_UGA against 12 for LJI), so there is nothing to
        # align it to - within-study ranking is what makes it comparable
        "hai_base_all_gm":   val.groupby("participant_id").value.apply(gm),
        "hai_base_vacc4_gm": vac4.groupby("participant_id").value.apply(gm),
    })
    # How concentrated is this person's pre-existing antibody on THIS year's strains,
    # relative to their level against everything the study measured. The denominator
    # depends on the study's assay panel, so the ratio is comparable only within a
    # study - which is exactly the scale everything here is ranked at.
    out["hai_base_focus"] = out.hai_base_vacc_gm / out.hai_base_all_gm

    # per-strain columns, restricted to the 12 challenge strains (the LJI panel)
    wide = (val[val.virus_strain.isin(CH12)]
            .pivot_table(index="participant_id", columns="virus_strain", values="value"))
    wide.columns = ["sero_hai_" + slug(c) for c in wide.columns]
    out = out.join(wide, how="outer")
    out["side"] = tag
    return out

feat = pd.concat([baseline_block(pub_h, "train"), baseline_block(lji_h, "test")])


def igg_block(g):
    """Baseline total IgG, restricted to the subject's OWN in-shot non-Yamagata strains.

    The two sides measure IgG against different antigen sets - LJI runs exactly its three
    vaccine strains, while the public studies run up to 15 antigens of which the most common
    is a Yamagata strain the label excludes. Taking the whole panel would put a different
    quantity on each side, the same trap that retired the per-subtype HAI baselines. Taking
    only the in-shot strains makes it the same quantity as hai_base_vacc_gm, on a different
    assay. Coverage is thin and single-source: 1,165 of 3,314 training subjects, in seven
    studies, all of them UGA.
    """
    b = g[g.timepoint.isin(BASELINE)]
    if not len(b):
        return pd.DataFrame(columns=["igg_base_vacc_gm"])
    pre = b[b.timepoint == "Pre-vacc"].groupby(["participant_id", "virus_strain"]).value.mean()
    oth = b[b.timepoint != "Pre-vacc"].groupby(["participant_id", "virus_strain"]).value.mean()
    val = pre.combine_first(oth).rename("value").reset_index()
    flag = (b.groupby(["participant_id", "virus_strain"]).virus_in_vaccine
             .agg(lambda x: "1" if (x == "1").any() else x.iloc[0]).rename("viv").reset_index())
    val = val.merge(flag, on=["participant_id", "virus_strain"], how="left")
    val["lineage"] = lineage(val.virus_strain)
    vac = val[(val.viv == "1") & (val.lineage != "Yam") & (val.value > 0)]
    return pd.DataFrame({"igg_base_vacc_gm": vac.groupby("participant_id").value.apply(gm)})

pub_g, lji_g = pub[pub.assay == "elisa_IgG"], lji[lji.assay == "elisa_IgG"]
feat = feat.join(pd.concat([igg_block(pub_g), igg_block(lji_g)]), how="left")

# ---------------------------------------------------------------- metadata
arms = inv.drop_duplicates("arm_id").set_index("arm_id")
meta = ppl.set_index("participant_id")[["subject", "study_accession", "arm_id",
                                        "biological_sex", "race", "age"]]
meta["arm_name"]       = meta.arm_id.map(arms.arm_name)
meta["vaccine"]        = meta.arm_id.map(arms.vaccine)
meta["vaccine_season"] = pd.to_numeric(meta.arm_id.map(arms.vaccine_season), errors="coerce")

# Vaccination history strictly BEFORE this study's season.
#
# The distinction that matters: a subject who appears in participant_vaccineHistory
# but has no record earlier than this season did NOT have a prior flu shot on file -
# that is a zero, not a missing value. Counting with nunique() drops those rows and
# turns 1,436 known zeros into NaN, which is how this column came to look 50% missing.
# Only a subject absent from the history table altogether is genuinely unknown.
HAS_HISTORY = set(vh.subject)
vh_yes = vh[vh.received.astype(str).str.startswith("Yes")]
h = meta.reset_index()[["participant_id", "subject", "vaccine_season"]].merge(vh_yes, on="subject", how="left")
h = h[h.vaccine_year < h.vaccine_season]
meta["vax_n_prior"]   = h.groupby("participant_id").vaccine_year.nunique()
meta["_prior_season"] = h.groupby("participant_id").vaccine_year.max()
known = meta.subject.isin(HAS_HISTORY)
meta.loc[known & meta.vax_n_prior.isna(), "vax_n_prior"] = 0

# Years since the last prior shot, not the calendar year of it. The raw year is 2020-2024
# on the LJI side against 2007-2024 in training, so using it directly extrapolates; the
# gap is the same quantity on both sides. Never-vaccinated subjects get the sentinel.
meta["vax_years_since"] = meta.vaccine_season - meta._prior_season
# the literature effect of prior-season vaccination is a step, not a slope, so it gets its
# own column rather than relying on the model to find the step inside vax_years_since
meta["vax_last_season"] = (meta.vaccine_season - meta._prior_season == 1).astype(float)
# a subject with history records but no prior shot was definitely NOT vaccinated last season:
# that is a known zero, not a gap. Only subjects with no history at all are missing.
meta.loc[known & meta._prior_season.isna(), "vax_last_season"] = 0.0
meta.loc[~known, "vax_last_season"] = np.nan
meta.loc[known & meta._prior_season.isna(), "vax_years_since"] = NEVER_VACCINATED
meta = meta.drop(columns="_prior_season")

# ---------------------------------------------------------------- assemble
df = meta.join(feat, how="right").join(y).join(ny).join(y_quad)
df = df[df.side.eq("test") | df.y.notna()]                 # training rows need a label
df.index.name = "participant_id"

# Columns with no usable variation in training: a coefficient cannot be identified.
for c in [c for c in df.columns if c.startswith("sero_hai_")]:
    if df.loc[df.side == "train", c].notna().sum() == 0:
        df = df.drop(columns=c)

front = ["side", "y", "y_quad", "y_n_strains", "subject", "study_accession", "arm_id", "arm_name",
         "vaccine", "vaccine_season", "biological_sex", "race", "age",
         "vax_n_prior", "vax_years_since", "vax_last_season",
         "hai_base_vacc_gm", "hai_base_vacc_max", "hai_base_vacc_min",
         "hai_base_all_gm", "hai_base_focus", "hai_base_vacc4_gm", "igg_base_vacc_gm"]
df = df[front + [c for c in df.columns if c not in front]]
df = df.sort_values(["side", "study_accession", "subject"], ascending=[False, True, True])
df.to_csv(OUT)

tr, te = df[df.side == "train"], df[df.side == "test"]
print(f"wrote {OUT.name}")
print(f"  train {len(tr)} rows / {tr.study_accession.nunique()} studies / {tr.subject.nunique()} subjects"
      f"   test {len(te)}")
print(f"  columns {df.shape[1]}\n")
cov = pd.DataFrame({"train_%": tr.notna().mean().mul(100).round(1),
                    "test_%":  te.notna().mean().mul(100).round(1)})
print(cov.to_string())

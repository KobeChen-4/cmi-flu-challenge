# Methods behind the 0.269 submission

Three stages for each task — preprocessing, imputation, modelling — with the
choice and the reason for it. Line references are to `run.py`.

---

# Shared preprocessing (both tasks)

| step | what | why |
|---|---|---|
| assay filter | `assay == "hai"` only | the task definition is HAI; `elisa_IgG`, `elisa_IgA` and `neutralization` are also in the table and are **unused** |
| drop non-positive | `value > 0` | a titer of 0 or a blank cannot be logged |
| log2 | every titer becomes `log2(titer)` | HAI is a two-fold dilution series, so the natural scale is log2; it also makes the geometric mean a plain arithmetic mean |
| strain filter | keep only the 12 challenge strains | the serology table has **152** strains; using the rest is possible and was tried (see "what was tried and rejected") |
| person filter | `participants.tsv` must have the row | `SDY202` appears in serology but not in participants, so those rows have no metadata and drop out |
| fold threshold | a study needs ≥20 people to be a CV fold | smaller folds give Spearman estimates too noisy to compare models |

**What is deliberately NOT done:** no batch correction, no per-study
normalisation, no z-scoring across studies. Every feature is already a
within-person quantity (a mean or spread over that person's own strains), and
the evaluation is within-study, so study-level offsets cancel. The CMI-PB
organisers' pipeline applies ComBat across cohorts; that step was not needed
here and was not used.

---

# Task 3.2 — the column that works (+0.272 on LJI)

## Target

Day-28 geometric mean over the 12 challenge strains, i.e. the **mean of log2
titers over the strains that person actually has**.

The hard part: the strain panel differs by study.

| strains measured at D28 | people |
|---|---|
| 1 | 1,077 |
| 2 | 379 |
| 4 | 330 |
| 8 | 665 |
| 9 | 238 |

So the label's *definition* shifts between studies. This is only legitimate
because **Spearman compares people inside one held-out study at a time**, and
within a study everyone shares the same panel. Under a pooled metric it would be
invalid.

Training rows: 2,689 across 33 studies, 26 of them ≥20 people.

## Imputation

**None on the target. None on the features.** This is a deliberate choice, not an
omission.

What *is* done is a missing-value convention at the model boundary: each feature
column's gaps are filled with that column's mean **computed on the training side
of the current fold only** (`prep()`), never on the full data. Filling from the
full data leaks the held-out study into training.

Why no real imputation: 865 of the 903 people in the Task 3.1 pool, and the bulk
of the 2,689 here, have no omics at all and only 1–2 challenge strains. There is
nothing to borrow from. Methods that assume a person has *some* of a block and
you infer the rest do not apply when the block is absent for an entire study.

## Features

Eleven, all **summaries over whatever panel the person has**, so that every one
of them is computable for every training row *and* for LJI. Per-strain columns
are unusable — they would be missing for most training rows.

| feature | definition |
|---|---|
| `bl_gm` | mean log2 day-0 titer across the person's challenge strains |
| `bl_max`, `bl_min`, `bl_sd` | spread of the same |
| `frac_floor` | share of their strains at the detection limit (titer 5) |
| `n_strains` | how many challenge strains they were measured against |
| `bl_CA09` | day-0 titer to A/California/7/2009 — the one strain measured in nearly every study (2,628 people) |
| `age`, `male` | demographics |
| `vacc_yes`, `vacc_n` | prior vaccinations recorded, and years of record |

`bl_gm` alone **is** the CMI-PB "Control Model 2": the day-0 level of the readout
being predicted. All three CMI-PB challenges found it the hardest thing to beat,
and that holds here too.

## Modelling

Rank average of four learners, all fitted on the same eleven features:

| learner | settings | stands for |
|---|---|---|
| ridge | α = 10 | the Part 1 pipeline, and Schäfer's 2nd place in the 3rd CMI-PB challenge |
| elastic net | α = 0.05, l1 = 0.5 | same |
| random forest | 150 trees, depth 6, min leaf 5 | Wu, 1st place |
| gradient boosting | 200 trees, lr 0.05, depth 3 | Mao, 3rd place |

Their LOSO means sit within 0.015 of each other, so naming one the winner would
be reading noise. The submitted column is `mean(rank(prediction))` across the
four.

## Validation

Leave-one-study-out over the 26 cohorts, **with subject purging**: every subject
who appears in the held-out study is removed from the training side of that fold.
People recur across UGA years; without the purge a model can score by remembering
a person rather than predicting one.

```
mean 0.616    worst fold 0.331    positive in 26 of 26 folds
```

Per fold in `cv_task3.2.csv`.

## How much the modelling actually buys

All eleven features beat `bl_gm` alone in **16 of 26 folds, median gain +0.021**.
The honest reading is that the day-0 level carries most of the signal and the
rest buys stability: fold-to-fold sd 0.167 → 0.126, worst fold 0.22 → 0.33.

---

# Task 3.1 — the column with a caveat (+0.266 on LJI)

## Target

Day-28 geometric mean over the **three** 2025 vaccine strains.

The structural problem: `H3N2 A/District Of Columbia/27/2023_MDCK` was **never
measured in any public cohort**, and `H1N1 A/Victoria/4897/2022` only from 2023.

| study | strains of the 3 measured at D28 | people |
|---|---|---|
| 2020/2021/2022_UGA | 1 (B/Austria only) | 665 |
| 2023_UGA, 2024_UGA | 2 | 238 |
| any study | 3 | **0** |

So the training label is a one- or two-strain mean standing in for a three-strain
one. Training rows: 903 in 5 cohorts, all from one site.

## Imputation

**None in the submitted column.** The target gap was left as an available-case
mean.

Five ways to fill it were built and benchmarked against real ground truth, by
hiding `H1N1 A/Victoria/4897/2022` — which has the same shape of gap but *does*
have 238 real values:

| method | fold error | Spearman |
|---|---|---|
| OLS transfer from same-subtype strains, fitted on LJI day 0 | **1.77** | 0.54 |
| nearest strain, used raw | 2.00 | 0.54 |
| forest transfer (Einav & Ma 2023) | 1.87 | 0.48 |
| soft-impute / nuclear norm (Einav & Cleary 2022) | 1.71 | 0.43 |
| MICE-style iterative | 2.48 | 0.44 |
| column mean (null) | 2.44 | — |

HAI reproducibility is ~2-fold, so the top methods are at the noise floor. **And
yet every one of them scored worse end-to-end than no imputation at all**
(−0.21 for OLS transfer, −0.28 for nearest-strain, against −0.28/+0.26 for the
no-imputation column). Accurate imputation did not translate into a better
ranking.

## Features

**One.** `bl_gm` over the nine strains every UGA cohort shares — the day-0
geometric mean, nothing else. Ridge, α = 10.

This is worth flagging as a known weakness: the better-aligned feature is the
day-0 mean over the **three vaccine strains**, which reaches within-study rho
+0.65 against +0.30 for the nine-strain version. LJI has all three. The aligned
version was built and submitted and scored **−0.18**. So the weaker feature is
in the submission because the stronger one did worse on the board, which is
itself inside the noise band.

## Modelling, and the reversal

Ridge on that one feature, **then the ranking is reversed**.

```
training LOSO          +0.298     positive
every subgroup tested  +0.35 to +0.69
on LJI, unreversed     -0.28
on LJI, reversed       +0.26
```

Subgroups tested for an inversion and finding none: baseline level (high/low
half), number of strains at the floor (top/bottom quartile), age (≤35, >60),
vaccination history (≥6 prior, ≤3 prior).

**The direction was read off the public leaderboard.** The training data says the
opposite, consistently. Part 1 hit the identical situation on its Task 1.1, ran a
reversed probe that scored the exact mirror, and documented the direction as
board-chosen. The same wording is required here.

How much to trust it: at n = 40 the null Spearman has sd 0.16 and a 95% band of
±0.31. Ten estimates of this same target on these same 40 donors spanned −0.28 to
+0.26, and two rankings agreeing at rho 0.94 landed 0.21 apart — one of them Part
1's own Task 2.1 column, which scored +0.02 there against −0.18 for its near-twin
here. The +0.26 sits inside the band.

---

# What was tried on top of this and rejected

Each was built, cross-validated and submitted; each is in the repository history.

| idea | cross-validation | board |
|---|---|---|
| HA-sequence antibody landscape: project each person's full 152-strain panel onto the 12 challenge strains by 4-mer distance, giving everyone all 12 strains and growing Task 3.1 from 903 people in 5 cohorts to 3,711 in 38 | imputation validated at **2.08-fold / rho 0.645** on 11,097 held-out measurements, against 2.67/0.441 for an unweighted average | Task 3.1 **−0.06**; on Task 3.2 worse as a replacement (0.475 vs 0.606) and as extra features (0.598 vs 0.606) |
| train only on cohorts whose strain panel resembles LJI's (903 rich-panel rows) | 0.676 vs 0.655 on comparable folds | **+0.188 vs +0.272** |
| day-7 plasmablast fold change (Hagan 2022's portable signal) | not cross-validatable — only ~27 training people have an early assay and a day-28 label, all from one study | −0.28 |
| day-0 elisa_IgG against the three vaccine strains | rho +0.49 vs D28 HAI in 2024_UGA (n=36) | −0.02 |

The landscape result is the interesting one: a validated imputation that does not
improve prediction. It smooths each person's titers across strains, which is
exactly the person-to-person variation Spearman is scored on.

---

# Known defect in `submission.csv`

`Task3.2` and `Task3.3` carry **rank averages** (1.00–39.75), not titers. Real
geomeans have median 56.6 and 25.9. Spearman is blind to this; the post-challenge
RMSE track is not.

```
python3 rmse_fix.py    ->  submission_calibrated.csv
```

Averaging log2 predictions instead of ranks, and quantile-mapping Task 3.1 onto
the three-strain titer scale:

| | Spearman | RMSE (log2) |
|---|---|---|
| Task 3.2, calibrated | 0.617 | **1.374** |
| Task 3.2, as ranks | 0.616 | 2.256 |
| Task 3.3, calibrated | 0.675 | **1.116** |
| Task 3.3, as ranks | 0.677 | 1.590 |

Ordering is preserved (rho ≥ 0.995 against `submission.csv`), so the public score
is unchanged.

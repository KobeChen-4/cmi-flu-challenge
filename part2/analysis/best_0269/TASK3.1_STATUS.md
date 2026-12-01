# Task 3.1 — current state, for discussion with the mentor

Task 3.1 is Part 1's Task 2.1 with more input data available. The target is
unchanged, the 40 donors are unchanged, and **the missing strain is still
missing**. Part 1's attempt scored +0.02 on its board.

---

## 1. What the submitted column actually is

One predictor, no imputation, ridge, then reversed.

```
x      = mean over the 9 shared strains of log2(day-0 HAI titer)
z      = (x - 4.4129) / 1.0307            # standardised on the 903 training rows
yhat   = 0.6582 * z + 4.6309              # predicted log2(day-28 3-strain geomean)
submitted = -yhat                          # reversed
```

Training n = 903, one feature, ridge α = 10. That is the whole model.

**Answering directly: yes, 14 of the 15 screened predictors are unused.** Only
`hai_d0_gm_all` is in the model. The other 14 — eight individual strain titers,
`hai_d0_gm_h3n2`, age, sex, two vaccination-history columns — were screened,
kept, and then not used.

**On "all models were tried and ridge won": no.** All four learners were run on
all three feature sets (12 combinations). Ridge on one feature was **the worst of
the twelve in cross-validation**:

| feature set | best LOSO over 4 learners |
|---|---|
| panel9 + demo (all 15) | 0.582 |
| panel9 (9 strains + 2 summaries) | 0.568 |
| **baseline_only (the submitted one)** | **0.298** |

It went into the submission because its reversed version scored highest on the
public board, not because it won cross-validation.

---

## 2. Units — there is no conversion, and none is needed

Every value in the 3.1 pipeline is an HAI reciprocal dilution titer from the same
assay. 217,439 HAI rows, and the serology table **has no `unit` column** because
there is only one unit. Values are the dilution series: 5, 10, 20, 40, 80, 160,
320, 640, 1280. The single transform is `log2`.

The unit problem that exists elsewhere in this dataset — cytokines measured by
Luminex vs Legendplex, flow in `cells/ul` vs `percentage` vs
`cells/million CD3-CD14-Live cells` — never reaches Task 3.1, because those
assays were dropped at the coverage filter (0 training people have them with a
3.1 label). So no unit harmonisation was performed, and none was required.

---

## 3. Imputation — none, in the column that was submitted

**Target side.** Built as an available-case mean:

| strains of the 3 measured at day 28 | people |
|---|---|
| 1 (B/Austria only) | 665 |
| 2 | 238 |
| 3 | **0** |

`H3N2 A/District Of Columbia/27/2023_MDCK` has **0 values in the training data**.
y = mean of log2 over whichever strains that person has. Nothing was filled in.

**Feature side.** The 9-strain day-0 panel has **0 missing cells** across the 903
people, so even the fold-mean fallback never fires.

**What was built but is not in the submission.** Six imputation methods were
implemented and benchmarked, by hiding `H1N1 A/Victoria/4897/2022` — the same
shape of gap, but with 238 real values to score against:

| method | fold error | Spearman |
|---|---|---|
| OLS transfer from same-subtype strains, fitted on LJI day 0 | 1.77 | 0.54 |
| nearest strain, raw | 2.00 | 0.54 |
| random-forest transfer (Einav & Ma 2023) | 1.87 | 0.48 |
| soft-impute / nuclear norm (Einav & Cleary 2022) | 1.71 | 0.43 |
| MICE-style chained ridge | 2.48 | 0.44 |
| column mean (null) | 2.44 | — |

HAI reproducibility is ~2-fold, so the top methods are at the noise floor on the
imputation task itself. Each was then used to fill the missing strains and the
whole pipeline re-run; none produced a better submission than no imputation.

A seventh approach, the HA-sequence antibody landscape, projected every person's
full 152-strain panel onto the 12 challenge strains and gave DC/27 a per-person
estimate for the first time, growing training from 903 people in 5 cohorts to
3,711 in 38. Its imputation validated at 2.08-fold / rho 0.645 on 11,097 held-out
measurements. It did not improve the submission either.

Code: `../task3.1/04_imputation_bench.py`, `../landscape/01_landscape.py`.

---

## 4. The structural facts that have not changed since Part 1

| | Part 1 Task 2.1 | Part 2 Task 3.1 |
|---|---|---|
| target | day-28 geomean, 3 vaccine strains | identical |
| donors to predict | the same 40 | the same 40 |
| DC/27 in public data | never measured | **still never measured** |
| training people with all 3 strains | 0 | **0** |
| new in Part 2 | — | day 1 / day 7 omics for LJI |
| training people with day-1/7 omics **and** a 3.1 label | — | **~27, all from one study** |

So the extra data Part 2 provides does not touch this task: the early-response
assays exist for the 40 donors we must predict, but almost nothing on the
training side carries both an early assay and a day-28 label.

Two further structural facts:

- On LJI, the day-0 geomean over the three vaccine strains takes only **17
  distinct values across 40 donors**, with 16 at or near the detection floor
  (titer 5). Ranking by it is coarse before any modelling.
- In training, the aligned baseline (day-0 mean over the three vaccine strains)
  reaches within-study rho **+0.65**; the nine-strain version used in the
  submission reaches **+0.30**. The aligned version was built and submitted and
  did worse on the board.

---

## 5. Open questions for the mentor

1. **The missing strain.** DC/27 has zero public measurements. Is there an
   internal LJI or CMI-x dataset where it was measured alongside other H3N2
   strains? One such table would make the Einav & Ma cross-study matrix
   completion usable as intended — it is currently being run from LJI day-0 data
   only, which is the weakest possible source.
2. **Target construction.** The organisers said to build the label from the 2025
   vaccine strains rather than each study's own vaccine composition. Under that
   rule 665 of 903 training labels are a single B strain standing in for a
   three-strain geomean. Is that what they intend, and did Part 1 settle on
   something different?
3. **Direction.** Baseline → day-28 is positive in all 26 training cohorts and in
   every subgroup we split (baseline level, floor count, age, vaccination
   history), and appears inverted on LJI. Part 1 hit the same inversion on its
   Task 1.1. Does he have an explanation, or a cohort-level property we should be
   conditioning on?
4. **Part 1's Task 2.1.** What exactly did it use, and is there anything in that
   build worth carrying over that we have not reproduced?

---

## 6. Files

| file | what |
|---|---|
| `run.py` | the submitted model, Task 3.1 section at the bottom |
| `cv_task3.1.csv` | 5 folds, per-study Spearman, before the reversal |
| `../task3.1/task3.1_predictor_filter.csv` | all 182 columns, why each was kept or dropped |
| `../task3.1/task3.1_modelling_table.csv` | the 15 that survived (14 unused) |
| `../task3.1/bench_imputation.csv` | the six imputation methods against ground truth |
| `../task3.1/grid_loso.csv` | 5 target-imputations × 3 feature sets × 4 models |
| `../landscape/` | the HA-sequence landscape attempt |

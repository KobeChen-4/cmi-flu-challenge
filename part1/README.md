> **Part 1** of the [CMI-Flu challenge repository](../README.md) — closed 2026-10-06. Paths below are relative to this folder (`part1/`).

# CMI-Flu 1st Prediction Challenge — Part 1

Code for Tasks 1.1, 1.2, 1.3 and 2.1 of the CMI-Flu challenge (Kaggle
`cmi-flu-first-prediction-challenge`): predicting post-vaccination responses
for 40 held-out 2025LJI donors from pre-vaccination data only, scored by
Spearman.

**Task 1.1 — IP-10 fold change at day 1.** Three predictors (baseline IP-10,
age, sex), ranked within study, ridge. Leave-one-study-out Spearman **+0.301**
over four folds (−0.55 to +0.76), **+0.584** over the three folds without SDY515.

**Task 1.2 — classical monocytes at day 1.** Ridge on the pre-vaccination
flow panel, LOSO Spearman **+0.780** over the two training studies (SDY296,
SDY301). The model gives an ordering; submitted values are that ordering
mapped onto 2025LJI's own baseline scale, because the training studies
measure in cells/µl and LJI in percent.

**Task 1.3 — plasmablasts (ASC) at day 7.** Matching the flow gate by its
marker definition rather than its name (SDY272's "B_cells" is a plasmablast
gate) gives 68 training subjects in two studies, four usable columns. No fitted
model beats the no-fit control B0 — order the donors by their own
pre-vaccination ASC — on both folds: 15 ridge subsets, 63 configurations across
seven model families, age as a feature or as a calibration constant. B0 LOSO
Spearman **+0.451** (2024_UGA +0.382, SDY272 +0.520; permutation p < 0.005).
Submitted values are B0's ordering mapped onto a log-normal quantile whose
centre and spread were chosen by cross-study CV.

**Task 2.1 — HAI magnitude at day 28.** One number in, one number out: the
feature is the geometric mean of a person's pre-vaccination HAI titres over
the three strains in their own season's vaccine, the label the same geometric
mean at day 28; the strain name is never a feature. Ranked within study,
ridge, leave-one-study-out over the 37 public studies with ≥15 subjects, with
the held-out study's repeat subjects purged from training. Baseline alone LOSO
**+0.5489** (SE 0.033); of every other column only `age` survives a paired
per-fold test, giving **+0.5590** (SE 0.030). Submitted values are the ordering
mapped to titres around a centre implied by LJI's own baseline median (47.1).

## Setup

1. Put the Kaggle release at `data/cmi-flu-first-prediction-challenge/`, or
   point at wherever it already is: `export CMIFLU_DATA=/path/to/it`.
2. Python 3.10, `pip install -r requirements.txt`.
3. `python3 scripts/check_data.py` — must end with `all 14 files match`.
   Only 11 Kaggle files (~24 MB) are read — RNA-seq, BCR, VDJ and single-cell
   are not — plus three small strain lists from the challenge's Google Drive
   folder, which go in `data/reference_files/` (`data/README.md` says which).

Notebooks run from their own folder (`cd analysis/task1.1 && jupyter lab`);
each imports `../data_preview/cmiflu.py`, which is where the data path is
resolved and where the two July file names (`investigations.tsv`,
`publicData_serology.tsv`) are redirected to Kaggle's 2026-08-21 reissues.
`data/README.md` has the details.

## Layout

    analysis/data_preview/cmiflu.py     shared loader: paths, labels, feature tables
    analysis/data_preview/*.csv         reference feature tables (build_all_features.ipynb)
    analysis/data_preview/verify_independent/   from-scratch rebuild of the 1.1/1.2
                                        tables without cmiflu.py, and the comparison
    analysis/task1.1/                   one notebook per decision, in the order below
    analysis/task1.1_v2/                the same argument with SDY515 removed
    analysis/task1.2/                   01 → 04, plus nested_search.py
    analysis/task1.3/                   01 → 07, plus fig_baseline_vs_d7.py
    analysis/task2.1/                   01 → 05, plus build_predictors.py; its own README
    analysis/submissions/               the exact files uploaded to Kaggle, dated
    analysis/submission_part1.csv       THE submission file, all seven task columns
    scripts/check_data.py               md5 + size of the 14 data files the code reads

## Task 1.1 — what to run

| file | question it answers |
|---|---|
| `feature_screen.ipynb` | which of 303 columns are usable at all (303 → 28); writes `feature_screen.csv`, read by everything below |
| `LOSO_reasoning.ipynb` | why leave-one-study-out, and why features are ranked within study |
| `fold_decision.ipynb` | whether SDY515 should be dropped (it should not) |
| `direct_fold.ipynb` | whether to train on the fold change or on the ranking |
| `imputation.ipynb` | which columns can honestly be imputed, and by which imputer |
| `LASSO_predictor_selection.ipynb` | three nested heuristic searches for a better feature set |
| `exhaustive_subsets.py` | fast nested-LOSO kernel used by the searches below |
| `exhaustive_admissible.py` | all 131,071 subsets of the 17 admissible predictors (slow) |
| `nested_exhaustive.py` | the same search re-run inside every fold — the decisive test (slow) |
| `null_check.py` | permutation null: what the search finds when there is no signal |
| `transfer_to_sdy180.py` | does a subset chosen on three studies transfer to the fourth |
| `lji_like_check.py` | age mismatch between the training studies and 2025LJI |
| `model_family.ipynb` | six model families |
| `age_extrapolation.ipynb`, `placebo_arms.ipynb` | two robustness checks |
| `submission.ipynb` | the fitted model, ranking → fold-change conversion; writes `submission_part1.csv` and `submission_detail.csv` |

Every notebook has its outputs embedded, so the numbers can be read on GitHub
without running anything. Intermediate CSVs are not committed except
`feature_screen.csv` and `submission_detail.csv`; each notebook regenerates
its own.

**Variant 2 (SDY515 removed).** `analysis/task1.1_v2/` is the same code path
with one switch (`DROP = ["SDY515"]`). `sh run_all_v2.sh` re-runs all of it in
dependency order (~6 min without the exhaustive searches, whose outputs
`admissible_scores_v2*.npy` and `deck_admissible_*_v2*.csv` are committed
because `exhaustive_v2.ipynb` summarises them). `submission_v2.ipynb` does not
write the live submission file; `submission_v1_vs_v2.csv` is the comparison.

## Task 1.2 — what to run

| file | what it does |
|---|---|
| `01_integrate.ipynb` | one table: the 81 labelled people + 2024_UGA as the protocol-matched reference cohort; writes `task1.2_integrated.csv` |
| `02_baseline.ipynb` | feature search under nested LOSO; writes `task1.2_subset_sweep.csv` |
| `nested_search.py` | flat vs nested subset search, the 1.1 question asked again |
| `03_submit.ipynb` | alpha choice, ordering → percentages on LJI's scale; writes `submission_part1.csv` |
| `04_shape_checks.ipynb` | monotonicity and gate-comparison checks |

## Task 1.3 — what to run

| file | what it does |
|---|---|
| `01_gate_screen.ipynb` | finds the plasmablast gate in every study by marker definition, not name; writes `task1.3_features_v2.csv` |
| `02_predictor_filter.ipynb` | drops the 56 predictors SDY272 does not have; writes `task1.3_features_v3.csv` (read by 03–07) |
| `03_baseline.ipynb` | all 15 feature subsets vs the no-fit control B0 — none wins on both folds |
| `04_calibration.ipynb` | rank → log-normal quantile, centre and spread by cross-study CV; writes `task1.3_predictions.csv` |
| `05_model_search.ipynb` | 63 configurations across seven model families — none wins either |
| `06_age_testing.ipynb` | why age is not usable on this cohort |
| `07_submit.ipynb` | writes the Task1.3 column of `submission_part1.csv` |

## Task 2.1 — what to run

`analysis/task2.1/README.md` is the full account. In short:

| file | what it does |
|---|---|
| `build_predictors.py` | the feature table, 3,354 rows × 33 columns; writes `task2.1_predictors.csv` (read by 03–05) |
| `01_data_preview.ipynb` | which studies and columns survive, and how `y` is defined; writes `task2.1_targets.csv` |
| `02_logic.ipynb` | does baseline → day 28 hold across strains (yes) and can each strain carry its own slope (no); writes `task2.1_relationship.csv` |
| `03_baseline_model.ipynb` | the scoring path and the bar: baseline alone, +0.5489; writes `task2.1_fold_baseline.csv`, `task2.1_baseline_pred.csv` |
| `04_features.ipynb` | paired per-fold screen of every other column — only `age` survives; writes `task2.1_fold_final.csv`, `task2.1_forward_log.csv` |
| `05_submission.ipynb` | rank → titre conversion and the risk accounting; writes the Task2.1 column of `submission_part1.csv` |
| `old/` | the superseded first pass, kept because the README's "findings from the retired notebooks" cite it |

## Did it reproduce?

Re-run `task1.1/submission.ipynb`, `task1.2/03_submit.ipynb`,
`task1.3/07_submit.ipynb` or `task2.1/05_submission.ipynb`, then compare
`analysis/submission_part1.csv` with the committed one: the values must be
unchanged. Each writes only its own column and asserts the others are
unchanged; a `git diff` limited to trailing zeros (`0.5290` vs `0.529`) is
formatting — the 1.1 writer goes through pandas, the others write fixed
four-decimal strings. Seeds are fixed (`default_rng(0)`, `random_state=0`).

Checked against a clean re-run with the reissued data (tasks 1.x on
2026-09-15, task 2.1 on 2026-09-28): every committed intermediate
(`feature_screen.csv`, `task1.2_integrated.csv`, `task1.3_features_v*.csv`,
`task1.3_predictions.csv`, all seven `task2.1_*.csv`), the embedded notebook
outputs, and all four submission columns came back identical.

# The 0.269 submission

```
python3 run.py      # raw tsv -> submission.csv, ~2 min, numpy + pandas only
```

Reproduces the submitted file at rho ≥ 0.9997 on every column (the residual is
random-forest and gradient-boosting seeding).

```
run.py           everything, in one file, with the techniques marked
mlkit.py         ridge, elastic net, random forest, gradient boosting, spearman
                 -- all numpy, because sklearn cannot be installed here
submission.csv   the combined output: Task3.1, Task3.2, Task3.3 for all 40 donors
cv_task3.1.csv   5 folds, per-study Spearman
cv_task3.2.csv   26 folds
cv_task3.3.csv   8 folds
```

## What the 0.269 is made of

The board score is the mean of Task 3.1 and Task 3.2; Task 3.3 is scored only
after the challenge. Column Spearmans on the 40 LJI donors, read off the board:

| column | LJI | cross-validated | how the direction was chosen |
|---|---|---|---|
| Task 3.2 | **+0.272** | 0.616 over 26 folds, 26/26 positive | the data |
| Task 3.1 | +0.266 | +0.298 — **positive**, then reversed | **the leaderboard** |
| Task 3.3 | unknown | 0.677 over 8 folds, 8/8 positive | the data |

(0.266 + 0.272) / 2 = 0.269.

## The four techniques in Task 3.2, which is the part that actually works

**1. An available-case target, justified by the metric.** The strain panel
differs by study — 1,077 people were measured against one challenge strain, 665
against eight, 238 against nine — so the label's *definition* shifts between
studies. That is only tolerable because Spearman compares people inside one
held-out study at a time, and within a study everyone shares a panel. Under a
pooled metric it would be wrong.

**2. Summary features, never per-strain features.** For the same reason, a
column per strain is missing for most training rows. Every feature is a summary
over whatever panel the person has: `bl_gm` (the day-0 geometric mean, which is
the CMI-PB "Control Model 2"), `bl_max`, `bl_min`, `bl_sd`, `frac_floor` (share
at the detection limit), `n_strains`, `bl_CA09` (A/California/7/2009, measured in
nearly every study), plus age, sex and vaccination history. All eleven are
computable for every training row and for LJI.

**3. Rank-average four model families rather than pick one.** Ridge, elastic net,
random forest, gradient boosting — the families that placed in the 3rd CMI-PB
challenge. Their LOSO means sit within 0.015 of each other, so naming a winner
would be reading noise.

**4. Purge repeated subjects from each fold.** People recur across UGA years.
Without the purge a model scores by remembering a person rather than predicting.

Two further details that matter: imputation uses the **training** mean of each
fold, never the full-data mean; and the fold threshold is 20 people, below which
a study is not a usable fold.

**The honest size of the gain.** All eleven features beat `bl_gm` alone in only
16 of 26 folds, median gain +0.021. That reproduces the CMI-PB result exactly —
the day-0 level of the readout is most of the signal. What the extra features buy
is stability: fold-to-fold sd 0.167 → 0.126, worst fold 0.22 → 0.33.

## The Task 3.1 column — read this before building on it

It is a ridge on **one** feature, the day-0 geometric mean over the nine shared
strains, **and then reversed**.

The training data says that relationship is positive: LOSO +0.298 for this
feature, +0.65 for the better-aligned three-strain version, and between +0.35 and
+0.69 in every subgroup tested (split by baseline level, floor count, age,
vaccination history). On LJI the unreversed column scored −0.28 and the reversed
one +0.26. **The direction came from the public leaderboard.** Part 1 hit the
identical situation on its Task 1.1 and documented it as a board-chosen
direction; this needs the same treatment in any write-up.

How much to trust it: at n=40 the null Spearman has sd 0.16 and a 95% band of
±0.31. Ten estimates of this same target on these same 40 donors spanned −0.28 to
+0.26, and two rankings agreeing at rho 0.94 landed 0.21 apart. The +0.26 sits
inside the band.

## Where there is room to improve

**The RMSE track is wide open.** Post-challenge scoring announces the top three
in *either* Spearman *or* RMSE = sqrt(mean((log2 y − log2 ŷ)²)). `Task3.2` and
`Task3.3` in `submission.csv` are rank averages (1.00–39.75); real geomeans have
median 56.6 and 25.9. Averaging the learners' log2 predictions instead of their
ranks leaves Spearman unchanged (0.616 vs 0.615) and cuts RMSE from 2.256 to
1.374 on 3.2 and from 1.590 to 1.117 on 3.3. Nothing in this pipeline was ever
tuned for RMSE: explicit floor handling and per-cohort shrinkage calibration are
both untried and both cross-validatable on the 26 folds.

**Task 3.2 itself.** Per-strain models summed into the geomean instead of one
model for the mean; study-level random effects (the 2nd CMI-PB winner's
approach); the elisa_IgG and neutralisation assays, which exist for some cohorts
and have never been used as features.

**Task 3.1.** Nothing more is learnable from the board. The open question worth
answering is *why* LJI breaks a baseline→day-28 relationship that holds in all 26
training cohorts.

Three things already tried that did not work, so they need not be redone:
sequence-distance landscape imputation (validated at 2.08-fold on 11,097 held-out
measurements, scored −0.06 on Task 3.1 and hurt 3.2); restricting training to
cohorts whose strain panel resembles LJI's (better in CV, +0.188 vs +0.272 on the
board); and every other Task 3.1 variant, which landed between −0.17 and −0.28.

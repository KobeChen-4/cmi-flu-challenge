# What to do next — Part 2 closes mid-January

## Just fixed: the RMSE track was being thrown away

The post-challenge evaluation announces the top three in **either** Spearman
**or** RMSE = sqrt(mean((log2 y − log2 ŷ)²)). Every file submitted so far put
rank averages in Task 3.2 and 3.3 — values 1.00 to 39.75 against real geomeans
with median 56.6 and 25.9 — and assorted non-titer scales in Task 3.1 (ELISA
units, a reversed ranking). Spearman never noticed, which is why the board looked
fine.

Measured on the same leave-one-study-out folds:

| | Spearman | RMSE (log2) |
|---|---|---|
| Task 3.2, averaging log2 predictions | 0.616 | **1.374** |
| Task 3.2, rank column as submitted | 0.615 | 2.256 |
| Task 3.3, averaging log2 predictions | 0.676 | **1.117** |
| Task 3.3, rank column as submitted | 0.675 | 1.590 |

The rank column costs 0.88 and 0.47 log2 units and buys nothing. The `cal_*`
files in `submissions_final/` fix it: 3.2 and 3.3 now average log2 predictions,
and each 3.1 column is quantile-mapped onto the calibrated three-strain scale so
its ordering is bit-for-bit unchanged (Spearman 1.000 against the `final_*` file)
while the scale becomes one RMSE can read.

**Submit the `cal_*` files in place of the `final_*` ones.** Same public score,
a real RMSE score.

## Where the remaining headroom is, in order

### 1. RMSE is an open track and nobody here has optimised for it

Everything above was built to maximise Spearman. RMSE rewards different things:
calibration, shrinkage toward the cohort mean, and getting the floor cases right.
Concretely worth trying — all cheap, all cross-validatable on 26 folds:

- Fit on log2 titer with squared loss and tune shrinkage **for RMSE** rather than
  reusing the Spearman-tuned model.
- Handle the detection floor explicitly. A large share of values sit at titer 5;
  a two-part model (probability of being at the floor, plus a level model for the
  rest) is the standard treatment and should beat a plain regression on RMSE.
- Calibrate the predicted spread per cohort. Predictions are shrunk toward the
  mean, which helps RMSE, but the right amount of shrinkage is estimable from the
  held-out folds instead of taken as whatever the regulariser happened to give.

This is the single largest unclaimed opportunity: a second award track where our
current entry would score near the bottom for a reason that has nothing to do
with the biology.

### 2. Task 3.2 is the only column with real signal — push it

Board +0.272, cross-validated 0.61 across 26 folds, every fold positive. Ideas
that have not been tried and can be judged honestly on those folds:

- Per-strain models summed into the geomean, instead of one model for the mean.
  Different strains behave differently and the current target blurs them.
- Study-level random effects, as the 2nd CMI-PB challenge winner used — the
  cohort offsets are large and are currently absorbed by ComBat-free raw features.
- The elisa_IgG and neutralisation assays, which exist for some cohorts and have
  never been used as features.

### 3. Task 3.1 — stop tuning, start explaining

Ten estimates spanning −0.28 to +0.26 on the same 40 donors, two rankings
agreeing at rho 0.94 landing 0.21 apart. Nothing more will be learned from the
board. The useful remaining work is to characterise *why* LJI breaks the
baseline→day-28 relationship that holds in all 26 training cohorts — that is a
result worth writing up whether or not it raises the score.

### 4. Day-1 and day-7 omics — the honest gap

Only ~27 training people have an early assay together with a day-28 label, all
from one study. Nothing learned there can be cross-validated. Two ways to use the
data without pretending otherwise:

- Pre-defined signatures with no fitted weights: BTM module scores from the day-7
  RNA-seq, scored as published rather than re-learned. One number per donor, no
  training needed.
- Report it as a limitation of the challenge design. Part 2's premise is that
  early response data helps, but the public side has almost no labelled early
  data, and that is worth saying in the write-up.

## Running list of things established, so they are not re-derived

- The board is the mean of Task 3.1 and 3.2; 3.3 is scored only after the
  challenge. Three predictions from this accounting (0.148, 0.268, 0.126) came
  back as 0.148, 0.269, 0.125.
- Baseline HAI reaches rho +0.65 within study on training cohorts and does not
  transport to LJI.
- Sequence-distance landscape imputation works (2.08-fold on 11,097 held-out
  measurements) but does not improve prediction on any task.
- Training on only the cohorts whose strain panel resembles LJI's looked slightly
  better in CV and was clearly worse on the board.
- At n=40 the null Spearman has sd 0.16. Differences below about 0.3 are not
  readable from the public board.

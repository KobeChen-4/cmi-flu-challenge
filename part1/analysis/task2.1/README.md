# Task 2.1 — HAI magnitude at Day 28

Run in order. Each notebook answers one question and writes its outputs into itself.
`python3 run_notebook.py NAME.ipynb` executes one in place without Jupyter.

```
01_data_preview.ipynb        what we hold, and what y is set to
02_logic.ipynb               does the baseline->D28 relationship hold across strains
03_baseline_model.ipynb      the scoring pipeline, and what baseline alone is worth
04_features.ipynb            which columns add to the baseline ordering
05_submission.ipynb          ranks -> titres, and writes the Task2.1 column
build_predictors.py          the feature table - imports nothing from cmiflu.py
task2.1_targets.csv          01's output: 3,314 rows, 46 studies, 1,948 people
task2.1_relationship.csv     02's output: baseline->D28 rho and slope per strain
task2.1_baseline_pred.csv    03's output: the 40 LJI donors' predicted rank
task2.1_fold_baseline.csv    03's output: the 37 per-fold baseline scores
task2.1_fold_final.csv       04's output: the same, for the chosen feature set
task2.1_forward_log.csv      04's output: every forward-selection step, kept or not
old/                         superseded notebooks; see old/README.md
```

`01`–`05` are the current set (`01`/`02` rebuilt 2026-09-17/18, `03`–`05` on 2026-09-23/24);
`old/` holds the superseded first pass. **Numbers quoted below from `old/` notebooks are
marked as such and have not been re-derived against the current set.**

`05` writes the `Task2.1` column of `analysis/submission_part1.csv`: 40 values, none at -99,
range 17.6 to 143.2. It rewrites 40 rows and asserts that **zero fields outside that column
change**. `Task1.4`, `Task2.2` and `Task2.3` remain at -99.

## The label

**`y` is candidate A** — the geometric mean over each lineage's in-shot strain
(`virus_in_vaccine == "1"`), Yamagata excluded. **3,314 rows over 46 studies, 1,948 distinct
people.** Set in `01` on the grounds that every LJI donor's three strains are components of
their own shot, so the answer is a vaccine response, and candidate A is that same quantity for
every training subject.

The organisers' own instruction (Kaggle discussion 741246) is to build the training target
from the 2025 challenge strains, which is candidate B, not A. `01` section 4 argues the
departure. **No follow-up has been posted to the organisers.** This remains the largest
unresolved design decision in the task.

## What `02` establishes — and what it retracts

`02` asked whether the baseline-to-Day-28 relationship holds well enough to train one pooled
model with no strain feature. **Half of it worked and half did not, and the notebook says so
in its first paragraph.**

**Established.**

- 8,629 homologous tests: one person, one virus that was a component of their own shot,
  measured before and 28 days after.
- The relationship is positive essentially everywhere — **105 of 107** (study x lineage) cells.
  The two that are not are both 9 subjects wide.
- Per lineage: H1N1 **0.533**, H3N2 **0.561**, Vic **0.573** — within 0.040 of each other.
  This is what licenses pooling every row without a strain feature, and what makes
  `A/District Of Columbia/27/2023_MDCK` (zero public rows) a reasonable slot to predict.
- Every H3N2 strain's bootstrap range sits above zero; the only strain whose range reaches
  below is `H1N1 A/Solomon Islands/3/2006` (2 cells, 38 people, irrelevant to LJI).
- `A/Victoria/4897/2022` genuinely has a steeper slope (0.841) than its family (0.549), and a
  matched-strain test rules out a UGA lab artifact: on 4 strains measured by both UGA and
  non-UGA studies, UGA is higher on only 1, median gap **-0.135**.

**Retracted.** The plan to hand each LJI slot its own `beta`. Two independent measurements in
`02` section 6 kill it:

1. Hold the virus completely fixed and vary only the study: `beta` moves with median sd
   **0.225** (`B/Brisbane/60/2008` runs 0.111 to 0.919 over 19 studies). That is the same size
   as the largest strain effect found and four times the typical one. LJI is an unseen study.
2. The leaderboard is Spearman, which is invariant to monotone transforms, so a common `beta`
   cancels entirely. Only the *ratio* between slots can reorder donors, and it barely does:
   across 33 studies the Spearman between "one common beta" and "each slot its own beta"
   has median **0.9943**, minimum 0.9698.

**The numbers 0.841 / 0.649 / 0.568 are not carried forward.**

There is also no cutoff to be had on `rho`. Only 35% of the cell-to-cell spread is sampling
noise; the rest is real. Admit that and the plausible band at n=330 still runs 0.13 to 0.86,
and no cell in the dataset falls outside it. Any threshold is a choice, not a finding.

## Findings from the retired notebooks that still shape the work

*These come from `old/02`-`old/04` and from `01` section 4. They have not been re-derived.*

**The `virus_in_vaccine` flag is a lower bound, by ten studies.** It is set by exact strain
name and never misses a component it can see by name (`MEASURED_NOT_FLAGGED` is zero across
all 134 (study, season, component) cells). But 14 cells hold a component never measured under
its listed name while same-lineage strains were. Two are the same strain under a propagation
suffix; nine are antigenically equivalent substitutes; three are broad panels or a drift
strain. Applying all of them moves the row count by roughly 80 and, in the ten affected
studies, drops the within-study rank correlation between old and new `y` to 0.84-0.94.
Dropping the ten studies instead costs 3,314 -> 2,787 rows and 37 -> 28 folds, moving the
baseline from +0.5489 to +0.5367 with SE 0.0326 -> 0.0416: **precision, not accuracy.**
Nothing is applied to `task2.1_predictors.csv` yet.

**Folds are not independent unless you make them so.** 547 subjects appear in more than one
study — the UGA seasons are largely one cohort vaccinated year after year. Leave-one-study-out
alone scores the model on people it trained on. Every fold must purge the held-out study's
subjects from training. Median cost 0.7% of training rows; worst fold (`2019_UGA`) 26.8%; 17
of 37 folds untouched. `subject` being a persistent cross-study identifier is confirmed by the
organisers (discussion 740855) and by four independent checks in `old/02`.

**Trivalent alignment.** The 2025-26 vaccine is trivalent; older seasons were often
quadrivalent. At prediction time the 40 LJI donors have a three-strain baseline and a
four-strain one does not exist for them, so `y` and `hai_base_vacc_*` exclude Yamagata. The
mechanism is alignment, not Yamagata: on the LJI-shaped target the aligned feature scores
+0.5481 against +0.5327, and flipping the target flips the winner. `y_quad` and
`hai_base_vacc4_gm` are kept for a later notebook to test.

**Per-subtype baselines were built and removed.** On the LJI side their geomean reproduces
`hai_base_vacc_gm` to 1.3e-16, but the identity holds for only 56% of training rows — the rest
received a quadrivalent vaccine whose Yamagata component lands in `hai_base_vacc_gm` and in no
subtype column. The three columns decompose different quantities on the two sides.

## Rules

- Rank features and target **within study** before fitting. Per-study median D28 geomean spans
  41.4x and the below-detection floor takes seven different values across studies.
- The target stays the **absolute** D28 geomean. A fold change divides out the strongest
  feature — that is why task 1.1 tops out at +0.301.
- A study needs >= 15 subjects to be a fold; >= 5 to be imputed within.
- Gaps inside a study -> complete-case; no imputer beat it at any alpha (`old/04`).
- Gaps that are a whole study -> constant fill before ranking; report the column's effect over
  all folds *and* over the folds that can see it.
- `SDY202` (every D28 row `unknown`) and `SDY2867` (neutralization only) carry no label.
  `2024_UGA` is High Dose Fluzone, the only formulation change in the UGA series.
- `SDY3193` H3N2: 95 subjects have a Day 28 titre but no baseline against their own component.
  They keep a label in `01` and cannot enter `02` or any baseline-featured model.

## The bar

**+0.5489, SE 0.0326, 37 folds** — `hai_base_vacc_gm` alone, ranked within study, ridge,
leave-one-study-out with subject purging. Identical at alpha 1, 10 and 100. Computed in `03`.

**The SE is the operative number, not the mean.** A column that moves the mean by less than
0.0326 has not been shown to do anything and is a null result, not a small gain.

The same configuration was used in the retired `old/04_imputation` (**not** `old/03`, as an
earlier version of this file said) and agrees to four decimals — a cross-check that the pipeline
is wired as before, not the reason `03` exists.

Two properties that constrain how `04` must read:

- At one feature there is nothing to fit. Ridge on a single increasing feature is an increasing
  affine map and Spearman reads only order, so the model *is* the baseline ordering — the three
  alphas agreeing is the proof. Any gain over +0.5489 must come from a second feature.
- For the same reason **subject purging is provably free here** (difference +0.0000) even though
  20 of 37 folds lose rows, up to 26.8% in `2019_UGA`. The purge is installed but **untested** —
  nothing in `03` would catch a bug in it. `04` is the first notebook that can.
- Fold spread: min +0.054 (`SDY296`), median +0.571, max +0.974 (`SDY396`), none below zero.

## What 04 found

**Only `age` survives.** Paired per-fold median gain **+0.0213**, SE 0.0082, better on 21 of 37
folds. Final set `hai_base_vacc_gm + age`, LOSO **+0.5590** (SE 0.0303) against the baseline's
+0.5489.

**Everything else is a measured null**, including `igg_base_vacc_gm` and all nine per-strain
`sero_hai_*` columns. `sero_hai_H1N1_A_California_7_2009` is the only near miss, and it was followed up rather than
waved off: alone on the 26 folds that carry it, median **+0.0037**, SE 0.0030 (1.2x, against
age's 2.6x), better on 17 of 26, sign test p = 0.084, and not driven by one fold — dropping the
best fold leaves the median unchanged. **Added on top of `age` it collapses to +0.0006, 0.22x
its SE**, worth +0.0012 on the full 37-fold score. Much of what it was picking up is what `age`
picks up. Excluded on that measurement, not on the rule.

**Two missing-data rules, and only one of them is constant fill.** A whole study lacking a column
is filled with a constant *before* within-study ranking, which makes it one value for everyone
there and therefore inert in that fold. A person missing a column their study *does* have is
dropped instead — filling them invents a bottom rank. That affects 34 rows for
`igg_base_vacc_gm` and 131 for the three `vax_*` columns (65 of them in `2023_UGA` alone).
Applying the fill to those rows was a real bug, caught on review: `vax_n_prior` read mean
+0.0016 and better on 15 of 37 folds with the fill, and mean **-0.0016** and better on 6 of 37
without it. The fill was manufacturing the signal. Each candidate's baseline is now recomputed
on exactly the rows its own comparison uses, so the pairing holds whatever was dropped.

**And complete-case is not innocent either — the gaps are not random.** The 24 people missing
`igg_base_vacc_gm` in `2019_UGA` sit at mean y percentile **0.76** against 0.48 for their
study-mates (p < 0.001); the 26 missing `vax_n_prior` in `2022_UGA` at 0.63 against 0.49
(p = 0.020). Dropping them removes the top of those folds. All three treatments —
complete-case, constant fill, and study-median fill plus a `_was_missing` indicator — are
therefore run side by side in `04`, and **they agree: every affected column is null under all
three.** `median+flag` is the one carried forward, not because it scores better but because it
is the only one that neither drops people nor invents values for them.

Reading that table: a median of exactly +0.0000 is structural, not a verdict — most folds lack
the column entirely and contribute an exact zero. Read `better X/37` and the SE.

**Pairing is what made this readable.** The SE of the paired per-fold differences is ~0.0017
against 0.0326 for the scores themselves — a bar 19x tighter on the same data.

**Subject purging is verified and nearly worthless.** With two features it finally does
something: 15 of the 20 affected folds move, coefficients shift by up to 0.031. But the changes
run both ways — purging sometimes *raises* the held-out score — and average to **-0.00001**. The
repeat-subject overlap is not inflating anything at this feature set. Keep the purge: it is the
correct construction and costs nothing, and a feature that identifies individuals rather than
ranking them would make it bite.

## Where the submission can go wrong

`05` ends with a risk accounting rather than a list of what was left undone. Ranked by size:

**A. The ordering is the big one, and there is no knob on it.** +0.5590 is the mean over 37
folds; LJI is one study. The folds run from **0.079 to 0.943**, and a variance decomposition
says **72% of that spread is real study-to-study difficulty** (tau 0.255 in Fisher z), only 28%
sampling noise — so it is not an artifact of small folds. The predictive interval for one unseen
40-person cohort is **[0.13, 0.84]**.

Eight study-level characteristics were tested against fold difficulty — baseline spread,
distinct baseline levels, fraction at the detection floor, spread of y, fold size, age spread,
median age, UGA or not — and **none predicts it**, the strongest reaching −0.224 on 37 points.
The most plausible mechanism, that a cohort whose people all start alike leaves the baseline
nothing to order by, is not just weak but **backwards**: the twelve worst folds have *more*
baseline spread (0.954 vs 0.881) and *more* distinct levels (18.5 vs 14.5) than the twelve best.

**B. The centre is the only knob that matters, and it is worth ±42%.** RMSE at CENTRE multiplied
by 0.46 / 1.0 / 2.54 is 153.4 / 136.3 / 193.7. The curve is asymmetric — overshooting costs more
— so picking 47.1 over 63.5 is also the safer side.

**C. `k` is irrelevant.** 136.3 to 137.6 across the whole 0.35–0.55 plateau.

**D. There is no per-donor slope in the submission at all.** `value = CENTRE * exp(k * sd * z)`:
ordering from ridge coefficients on ranks, spread from `k`, level from CENTRE. The only
surviving beta is the 0.677 exponent inside CENTRE, which shifts all forty donors together and
cannot reorder them. Everything `02` estimated about per-slot betas reaches this file not at all.

## What 05 settled

**The ordering is the model's; the level is a guess with a measured error bar.** Spearman reads
only order, so the rank-to-titre conversion cannot move the leaderboard at all — it was verified
flat at **+0.5591 for every k > 0**. It matters only for the RMSE track.

The conversion is `value = CENTRE * exp(k * sd(log y) * z)`, with `z` the standardised model
score. `CENTRE = 47.1`, implied by LJI's own median baseline (14.0 against 20.0 in training)
through the pooled study-level relationship `log(median y) = 2.062 + 0.677 * log(median base)`.
The naive alternative — the training median of 63.5 — would place the donors at the level of a
cohort starting 1.4x higher.

**The level is not identifiable and the notebook says so.** After conditioning on a study's own
baseline, the leftover study-level ratio still spans **20.7x** across the 37 training studies
(5th to 95th percentile: 0.50x to 2.42x). `CENTRE` therefore carries a range of roughly
**[23.6, 113.9]**. If the RMSE track comes back poor while Spearman is fine, this is the cause,
and it is a property of the data rather than of the method.

**k = 0.50, and Task 1.1's answer does not transfer.** Swept by LOSO with each held-out study
calibrated exactly as LJI is: RMSE 147.0 at k=0, **136.3 at k=0.50**, 175.4 at k=1. Task 1.1
found its optimum at k=0 — predict one number for everyone — because its predictor is weak
(+0.301) and its target is a fold change whose ordering carries little magnitude. Neither holds
here. Note also that k=0 is **not submittable at all**: 40 identical values have no ordering and
Spearman returns `nan`. An earlier project note called k=0 "legal under Spearman too"; it is not,
and `05` demonstrates it.

**Age reaches the submission.** The baseline+age ordering correlates +0.9671 with the
baseline-only one on these 40 donors: 7 are unmoved, the largest move is 6 places, and the
direction is consistent — older down, younger up. Across these 40, `age` and baseline correlate
+0.010, so it is adding information rather than restating the baseline.

## Open

- **The organisers' target instruction.** Candidate A vs candidate B; no follow-up posted.
- **The substitution map**, and whether `build_predictors.py` carries it, at which tier.
- **`build_predictors.py` still carries duplicate `y` / `y_quad` / `y_n_strains` columns.** The
  row counts are NOT a discrepancy — `03` verifies 3,354 = 3,314 train + 40 LJI, and that
  `predictors.y` equals `targets.y_A` rowwise to 0.0.
- **RMSE calibration.** Submitted values must land on the LJI titre scale; LJI's baseline
  median is 14.0 against 23.8 in training, and within-study ranking produces no absolute
  number. Decomposing into `baseline x rise` does not fix it: the rise spans 25.3x across
  studies. `02` section 6 adds that the slope carrying that calibration is itself unstable at
  sd 0.225 between studies.
- The next data delivery will change things: `SDY3010` arm-level seasons, egg-based H3N2 rows,
  possibly an antigenic-equivalence flag.

# CMI-Flu Prediction Challenge (Part 2) — current best entry

One script that rebuilds, from the raw challenge tables, the entry submitted as
`sub_31W42_32L101.csv`: **public leaderboard 0.646**.

| column | name | what it is | public (decoded) |
|---|---|---|---|
| Task 3.1 | **W42** | ridge model "H" blended with a reversed historical-strain baseline | **+0.538** |
| Task 3.2 | **L101** | one explicit linear formula on log2 titers | **+0.754** |
| Task 3.3 | — | unchanged from the 0.269 entry (not on the public board) | — |

The public score is the mean of 3.1 and 3.2. Because 3.1 was held fixed at W42 while 3.2 was
changed, each column's public score can be read off exactly: `3.2 = 2 × board − 0.538`.

> **Read "What this number is" before quoting 0.646.** Both columns were finalised by steering on
> the public leaderboard, which is ≈ 12 donors. The training-data evidence is reported next to every
> number below so the two can be told apart.

## Files

| file | purpose |
|---|---|
| `run.py` | the whole pipeline for 3.1 and 3.2 (numpy + pandas only, ~1 s) |
| `submission.csv` | the file exactly as submitted (`sub_31W42_32L101.csv`) |
| `README.md` | this |

## Run

```bash
python3 run.py --data ../data/cmi-flu-invited-prediction-challenge-part-2 \
               --t33 submission.csv --out submission_rebuilt.csv
```

Prints the training size and cross-validation for each column, writes the submission.
Verified: rebuilt file has identical rankings to `submission.csv` on all three columns
(Task 3.2 values agree to 0.0014 titer units; the coefficients are stored to 6 decimals).

## The tasks

| task | quantity | strains |
|---|---|---|
| 3.1 | geometric mean HAI titre at day 28 | the 3 2025-26 vaccine strains (Vic/4897/2022, DC/27/2023, B/Austria/1359417/2021) |
| 3.2 | geometric mean HAI titre at day 28 | all 12 challenge strains |
| 3.3 | same at day 365 | 12 strains — scored only at the end |

Scoring: per-task Spearman over the 40 LJI donors (and, separately, an RMSE on log2 titres).

---

## Task 3.1 — W42

### Step 1: model H (mentor's Part-1 Task 2.1 recipe)

**Target — relational.** For each training person, the day-28 geometric mean over *that person's
own-season vaccine strains* (`virus_in_vaccine == 1`):

$$y_i=\frac{1}{|V_i|}\sum_{s\in V_i}\log_2 \mathrm{HAI}_{i,s,\mathrm{D28}}$$

For the LJI donors $V_i$ is exactly the 2025 vaccine, so this is the 3.1 target. It lets training
use **3,314 people across 46 studies** instead of 903 people in 5 studies, and the strain that no
public cohort ever measured (DC/27/2023) never has to be imputed.

**Features (15)** — baseline (day 0) HAI summaries over whatever strains the person was tested on,
plus history and demographics:

| block | features |
|---|---|
| baseline HAI | `b_gm_all`, `b_gm_vax` (own vaccine strains), `b_gm_nonvax`, `b_max`, `b_min`, `b_sd`, `b_n`, `b_range`, `b_frac_prot` (share ≥ 1:40) |
| vaccination history | `vax_n_recorded`, `vax_n_yes`, `vax_rate`, `vax_recency` |
| demographics | `age`, `sex_F` |

**Model** — median imputation, standardisation, ridge α = 10:

$$\hat y = \bar y + z^\top\hat\beta,\qquad \hat\beta=\arg\min\|y-Z\beta\|^2+10\|\beta\|^2$$

The three coefficients that matter (standardised): `b_gm_vax` **+0.89**, `vax_n_yes` −0.61, `b_sd` +0.33;
the other twelve are all < 0.17 in effect on LJI.

### Step 2: the blend

$$\text{W42}_i = 0.4\cdot\mathrm{rank}(H_i)\;-\;0.6\cdot\mathrm{rank}(\mathrm{hist}_i)$$

$\mathrm{hist}_i$ = mean log2 day-0 titre over the 9 challenge strains that are **not** 2025 vaccine strains.

### Evidence

| | value |
|---|---|
| H, leave-one-study-out on its own (relational) target | **+0.569**, worst +0.097, 36 studies |
| H, on the fixed 3-strain target (only 5 UGA studies have it) | +0.257 |
| W42 vs H ordering on LJI | ρ = 0.14 — the blend is dominated by the reversed `hist` term |
| historical-strain baseline in training | **positively** related to D28 (+0.30 LOSO, 9 shared strains, 0.269 entry) |
| **minus** `hist`, which W42 uses | chosen on the public board only |

So: H is a well-supported model; the step from H to W42 (−0.6 × historical baseline) is not
supported by any training cohort. Part 1 hit the identical sign flip on its Task 1.1 / 2.1.

---

## Task 3.2 — L101

### The formula

$$
\begin{aligned}
\log_2 \widehat{\mathrm{GMT}}_{\mathrm{D28}} = 4.3326\;
&+0.3803\,b_{gm}-0.1871\,b_{vax}+0.0887\,b_{max}+0.2467\,b_{min}-0.2879\,b_{sd}\\
&+0.1905\,\text{floor\_frac}+0.0286\,b_{CA09}-0.0083\,\text{age}-0.0519\,\text{male}\\
&-0.0651\,\text{vacc\_yes}+0.0284\,\text{vacc\_n}
\end{aligned}
$$

All features are baseline (day 0), log2, computed over the **12 challenge strains** so they match the
target, except $b_{vax}$, which is mentor's "own-season vaccine strains" baseline (for LJI: the three
2025 vaccine strains). `floor_frac` = share of strains at titre 5; `vacc_yes` / `vacc_n` = years
recorded as vaccinated / years on record. The output is a real titre (median ≈ 66 on LJI), so the same
column is usable for the RMSE track.

### How to read the coefficients

Per one training-SD of each feature, in log2 units of day-28 titre:

| feature | fitted on training (ridge) | **L101** |
|---|---|---|
| `b_gm` overall baseline | +1.05 | **+0.63** |
| `b_vax` vaccine-strain baseline | +0.05 | **−0.26** |
| `b_min` weakest strain | +0.11 | **+0.45** |
| `b_sd` spread across strains | +0.04 | **−0.27** |
| `b_max` strongest strain | −0.37 | +0.19 |
| `vacc_yes` | −0.67 | −0.20 |
| `vacc_n` | +0.48 | +0.10 |
| `age` | −0.20 | −0.17 |
| `floor_frac`, `b_CA09`, `male` | ≈ 0 | ≈ 0 |

Plain reading: **broad, even baseline immunity predicts a high day-28 titre** (high weakest strain,
low spread), and **people already high against this year's vaccine strains gain less** — consistent
with a ceiling / antigenic-seniority effect.

### Evidence

| | value |
|---|---|
| ridge with these 11 features, leave-one-study-out | **+0.589**, worst +0.309, 26/26 studies positive |
| **L101 formula, applied unchanged to the same 26 training studies** | **+0.583**, worst +0.258, 26/26 positive |
| previous 3.2 (4-learner ensemble, 0.269 entry) | +0.615 LOSO → +0.272 public |

The formula costs almost nothing on the training cohorts (0.583 vs 0.589) while its public score rose
from +0.27 to +0.75. That is the strongest argument that L101 is not simply an over-fit to 12 donors:
it is still a good model of every training study.

### How L101 was found

1. **B0** (0.269 entry): 11 summary features, rank-average of ridge / elastic net / RF / GBM → +0.272.
2. **mentor's Task 2.2 recipe as-is** (4 summaries over *all* tested strains, ridge α = 100) → +0.479 LOSO,
   −0.25 public. Its features average over up to 152 strains while the 3.2 target is 12, so features and
   target disagree. Fixed by computing every summary over the 12 strains.
3. **Rank climb** G131 = 0.7 · rank(B0) + 0.3 · reversed rank(`b_vax`) → +0.530 public.
4. **Back to a formula**: the coefficients whose LJI ordering best reproduces G131 (ρ = 0.96), rescaled to
   the training spread → L100, +0.718.
5. **One coefficient step**: `b_vax` −0.05 SD → **L101, +0.754**.

---

## Cross-validation used throughout

`participant_id` is `<study>.<subject>` and the same people recur across UGA seasons. Every number above is
**leave-one-study-out** (hold out a whole study, ≥ 20 people) with **subject purging** (anyone in the
held-out study is also removed from training), scored as the **mean per-study Spearman** — the metric is a
ranking within one cohort, so pooled Spearman would be the wrong statistic.

## What this number is (please read)

1. **The public split is ≈ 12 donors** (30 % of 40). A random ranking has public-Spearman sd ≈ 0.30; on the
   board, where each column is halved, ≈ 0.15. Two 3.2 columns that agree at ρ = 0.96 (G131, L100) landed
   0.19 apart.
2. **Part 1 is the precedent.** The mentor entry steered by the board rose to 0.66 public and scored 0.02
   private; the entry chosen on cross-validation scored 0.344 public, −0.004 private. Teams that submitted
   1–4 times climbed 23–48 places on the private board.
3. **What is solid:** H (3.1) and the 3.2 formula family are well supported on 26–36 training studies.
   **What is board-chosen:** the −hist term in W42, and the exact coefficient values of L101.
4. **Final selection** (Kaggle fills unselected slots by public score, which picks the most-steered files):
   choose manually, and keep at least one entry that was chosen on cross-validation only.
5. Task 3.1 in this file is a rank blend, not a titre; for the RMSE track it needs to be mapped onto a
   titre scale (see `analysis/best_0269/rmse_fix.py`). Task 3.2 is already on the titre scale.

## Where the working files are

```
analysis/3.1/build_H.py, perturb_H.py      H and the W-series (W42)
analysis/3.2/mentor_32.py                  mentor recipe vs ours, same yardstick
analysis/3.2/climb_32.py                   rank climb (G-series)
analysis/3.2/climb_lin.py                  formula climb (L-series); manifest has every formula
analysis/3.2/README.md                     decoded board scores for every 3.2 file
```

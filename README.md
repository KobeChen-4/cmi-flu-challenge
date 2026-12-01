# CMI-Flu Prediction Challenge — Ay Lab

**Can a person's immune state *before* flu vaccination predict how they respond?**
Training data: 58 public studies (≈4,800 people). Test set: 40 donors from the
La Jolla Institute's 2025–26 cohort. Scored by Spearman correlation (and, after the
challenge, RMSE).

Project page (progress, results, how to read the scores): **https://kobechen-4.github.io/cmi-flu-challenge/**

## Status

| | dates | state | in this repo |
|---|---|---|---|
| **Part 2** — 3 tasks: day-28 HAI on the 3 vaccine strains (3.1), on 12 strains (3.2), day-365 durability (3.3) | 2026-10-20 → 2027-01-19 | open; current best public leaderboard **0.646** | [`part2/`](part2/) — [`release_best/`](part2/release_best/) rebuilds the entry from the raw tables with one script |
| **Part 1** — 7 tasks: IP-10, monocytes, plasmablasts, AIM T cells, HAI titres at day 28 / 365 | closed 2026-10-06 | submitted; public leaderboard 0.341 | [`part1/`](part1/) — code for Tasks 1.1, 1.2, 1.3, 2.1 (Tasks 1.4 and 2.2 were also submitted; their code is not included yet) |

> **Read this before quoting any leaderboard number.** The public board scores about 12 of the 40
> donors. With that few people a random ranking has a Spearman standard deviation of ≈0.3, so
> differences under ~0.3 cannot be read from it. Everything below is reported with the
> leave-one-study-out cross-validation that the decisions were actually based on.

## What is here

```
part2/
  release_best/          THE current entry: run.py + README (formulas, evidence, caveats) + submission.csv
  analysis/
    SUMMARY.md           where things stand: what worked, what the board and cross-validation disagreed on
    ROADMAP.md           what to do next (RMSE track, Task 3.2 headroom, why Task 3.1 breaks on LJI)
    3.1/                 Task 3.1: model H, the W-series, external-cohort data, sweeps
    3.2/                 Task 3.2: mentor recipe vs ours on one yardstick, rank climb, linear-formula climb
    best_0269/           the earlier 0.269 entry, with its four techniques explained
  data/README.md         where to put the challenge data (not in git)
part1/
  README.md              task-by-task account of Part 1, with the order to run the notebooks
  analysis/
    data_preview/        shared loader (cmiflu.py) and the reference feature tables
    task1.1/ task1.1_v2/ IP-10 fold change      (one notebook per decision)
    task1.2/             classical monocytes
    task1.3/             plasmablasts (ASC)
    task2.1/             HAI titre at day 28     (its own README)
    submissions/         the exact files uploaded to Kaggle, dated
    submission_part1.csv the combined Part 1 file
  scripts/check_data.py  md5 + size of the 14 data files the code reads
  data/README.md         where to put the challenge data (it is not in git)
docs/                    the project page (GitHub Pages)
```

Every notebook has its outputs embedded, so the numbers can be read on GitHub without running anything.

## Run (Part 2, current best entry)

```bash
cd part2/release_best
python3 run.py --data ../data/cmi-flu-invited-prediction-challenge-part-2 \
               --t33 submission.csv --out submission_rebuilt.csv     # numpy + pandas only, ~1 s
```

Prints the training size and leave-one-study-out CV for each column; the rebuilt file has the same
rankings as `submission.csv` on all three columns.

## Run (Part 1)

```bash
cd part1
pip install -r requirements.txt            # plus numpy pandas scipy scikit-learn
export CMIFLU_DATA=/path/to/cmi-flu-first-prediction-challenge   # or put it under part1/data/
python3 scripts/check_data.py              # must end with: all 14 files match
cd analysis/task2.1 && jupyter lab         # notebooks run from their own folder
```

The challenge data is distributed under the challenge's own terms and is **not** redistributed here.
Seeds are fixed, and `part1/README.md` says which committed files a clean re-run must reproduce.

## Beyond the baseline: what else was tried

The clearest result is a negative one: the most useful predictor is the subject's own pre-vaccination
value of the same measurement. Before reaching that, each of these was tried and validated leave-one-study-out.

| Direction | What was done | What happened |
|---|---|---|
| **Outside data** | Found a published 203-person cohort (Berber & Ross 2026, *PLOS ONE*) that measured the vaccine strain missing from every public training study; linked its participant IDs to the public data (96 people, day-0 titres identical for all four strains checked). Built an antibody-landscape model from 352 HA protein sequences. | The landscape model recovers held-out titres at the ~2-fold assay noise floor (Spearman 0.645, 11,097 held-out measurements) and grew the Task 3.1 training set from 903 to 3,711 people. Neither it nor the cohort improved prediction on the test donors. |
| **Imputation** | Four families: fold-aware kNN / MICE / median-rank (Part 1); multilevel multiple imputation for systematically missing strains; six target-side imputers for the missing strain; HA-sequence-distance landscape imputation. A 14-paper review of block-wise missing data guided the choice. | Imputation quality was not the bottleneck: in Part 1 the imputer that best restored the spread (MICE) ranked people worst, and leaving the column out beat every imputer. A variable no training study ever measured cannot be recovered by any of these methods. |
| **Models** | Ridge, elastic net, random forest, gradient boosting; six model families plus an ensemble (Part 1); LASSO and nested forward selection; an exhaustive search over all 131,071 subsets of 17 predictors with a permutation null. | Ridge on a few baseline summaries won; each step toward flexibility cost score on held-out studies. |
| **Early-response data** | Checked whether day-1 / day-7 cytokines, flow cytometry and RNA-seq could be used. | For Task 3.1 the training labels and the day-1 assays share no people, and day 7 overlaps in ~27 people from one study, so nothing could be validated. |
| **Mentor's code** | Read his Part 1 pipeline; re-ran his Task 2.2 recipe on our yardstick. | Adopted his relational target (it tripled the training set). His recipe scored 0.479 against our 0.615 because its features and target covered different strain sets. His highest public scores came from hill-climbing on the public leaderboard and did not carry over to the private board; in Part 2 a similar climb was done deliberately, with cross-validation reported beside every number. |

Details and evidence: [`part2/analysis/SUMMARY.md`](part2/analysis/SUMMARY.md), [`part2/analysis/ROADMAP.md`](part2/analysis/ROADMAP.md),
[`part1/README.md`](part1/README.md).

## What we learned

1. **A model can learn the study, not the biology.** The same assay differs 40–90× between studies
   (IP-10 medians 10–401 pg/ml; flow in cells/µl vs percent). So every feature is ranked *within* its
   study, and validation holds out one whole study at a time.
2. **The same people appear in several studies.** 547 people recur across seasons; they are removed
   from every training fold whose held-out study contains them, otherwise the model scores by remembering.
3. **Where nothing transfers, use the no-fit control.** For Tasks 1.3 and 1.4 the best
   model was "order donors by their own baseline value of the same measurement"; fitted models did not
   beat it on every fold.
4. **A 12-donor leaderboard is not a validation set.** In Part 2 the displayed score is the mean of
   Tasks 3.1 and 3.2, so each column can be read off exactly — and the readings show how noisy ~12 donors are
   (two rankings agreeing at ρ = 0.96 landed 0.19 apart). `part2/analysis/SUMMARY.md` records every case where
   the board and cross-validation disagreed, and which parts of the current entry were chosen on the board.
5. **Readable beats blended.** The Task 3.2 entry is one explicit linear formula; applied unchanged to the
   26 training studies it scores 0.583 against 0.589 for the fitted ridge.

## Credits

Part 2 notes are partly in Chinese (`part2/analysis/3.2/README.md`); the main README and `SUMMARY.md` are in English.

The challenge is run by the CMI-x consortium (La Jolla Institute for Immunology) on Kaggle; data
and task definitions are theirs. This work was done in the Ay Lab with my mentor; the organisers'
benchmark and my mentor's reference code are comparisons, not part of this repository's results.

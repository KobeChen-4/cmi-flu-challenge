# CMI-Flu Prediction Challenge — Ay Lab

**Can a person's immune state *before* flu vaccination predict how they respond?**
Training data: 58 public studies (≈4,800 people). Test set: 40 donors from the
La Jolla Institute's 2025–26 cohort. Scored by Spearman correlation (and, after the
challenge, RMSE).

Project page (progress, results, how to read the scores): **https://kobechen-4.github.io/cmi-flu-challenge/**

## Status

| | dates | state | in this repo |
|---|---|---|---|
| **Part 1** — 7 tasks: IP-10, monocytes, plasmablasts, AIM T cells, HAI titres at day 28 / 365 | closed 2026-10-06 | submitted; public leaderboard 0.341 | [`part1/`](part1/) — code for Tasks 1.1, 1.2, 1.3, 2.1 |
| **Part 2** — 3 tasks: day-28 HAI on vaccine strains (3.1), on 12 strains (3.2), day-365 durability (3.3) | 2026-10-20 → 2027-01-19 | open; entries submitted | published after the challenge closes |

> **Read this before quoting any leaderboard number.** The public board scores about 12 of the 40
> donors. With that few people a random ranking has a Spearman standard deviation of ≈0.3, so
> differences under ~0.3 cannot be read from it. Everything below is reported with the
> leave-one-study-out cross-validation that the decisions were actually based on.

## What is here

```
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

## What we learned

1. **A model can learn the study, not the biology.** The same assay differs 40–90× between studies
   (IP-10 medians 10–401 pg/ml; flow in cells/µl vs percent). So every feature is ranked *within* its
   study, and validation holds out one whole study at a time.
2. **The same people appear in several studies.** 547 people recur across seasons; they are removed
   from every training fold whose held-out study contains them, otherwise the model scores by remembering.
3. **Where nothing transfers, use the no-fit control.** For Tasks 1.3 and 1.4 the best
   model was "order donors by their own baseline value of the same measurement"; fitted models did not
   beat it on every fold.
4. **A 12-donor leaderboard is not a validation set.** See the note above, and `part1/README.md`
   for the tasks where the public board and cross-validation disagreed.

## Credits

The challenge is run by the CMI-x consortium (La Jolla Institute for Immunology) on Kaggle; data
and task definitions are theirs. This work was done in the Ay Lab with my mentor; the organisers'
benchmark and my mentor's reference code are comparisons, not part of this repository's results.

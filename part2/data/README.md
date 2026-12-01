# data/ — not in git

Put the Kaggle release of the Part 2 challenge here (it is distributed under the challenge's own
terms, so each person fetches their own copy):

    part2/data/cmi-flu-invited-prediction-challenge-part-2/    participants.tsv, 2025LJI_*.tsv,
                                                               publicData_*.tsv, sample_submission_part2.csv, ...

`release_best/run.py` reads from there by default, or pass `--data /path/to/it`.

## External data (rule 6)

`analysis/3.1/external_hai.csv` is parsed from the open supplement of Berber & Ross 2026,
*PLOS ONE* (doi 10.1371/journal.pone.0347314), table S4, by `analysis/3.1/parse_external.py`.
To regenerate it, download the supplement files from the paper and put them in `analysis/3.1/external/`
(spreadsheets are git-ignored).

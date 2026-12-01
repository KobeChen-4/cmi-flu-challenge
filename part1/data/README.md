# data/ — not in git

Everything in this directory except this file is git-ignored. The challenge data
is distributed under the CMI-Flu challenge's own terms (accepted on Kaggle), so
each person fetches their own copy rather than taking one from this repository.

## Layout the code expects

    data/cmi-flu-first-prediction-challenge/   the Kaggle release (8.3 GB in full;
                                               ~24 MB is all the notebooks read --
                                               check_data.py --list names the files)
    data/reference_files/                      optional, from the Google Drive folder
                                               named in additional_links.txt
    data/single_cell_objects/                  optional, Google Drive, 39 GB; unused

To keep the data elsewhere, `export CMIFLU_DATA=/path/to/cmi-flu-first-prediction-challenge`;
`cmiflu.py`, the standalone scripts and `scripts/check_data.py` all read that variable.

## Checking it

    python3 scripts/check_data.py

compares the 14 files the code reads against the md5 and size they had when
every result in this repository was produced. A mismatch means Kaggle reissued
the data; do not assume the numbers will reproduce until the difference is understood.

## Which version of the data

Kaggle reissued part of the data on 2026-08-21, shipping the reissues alongside
the July files rather than replacing them:

| original (July) | reissue |
|---|---|
| `investigations.tsv` | `investigations_260821.tsv` |
| `publicData_serology.tsv` | `publicData_serology_260821.tsv` |
| `md5sum` | `md5sum_260825` |

**The two July files were moved out of `data/` on 2026-09-15** (to
`_to_delete/superseded-july-data-2026-09-15/`, with a MOVED.txt saying how to put
them back). `cmiflu.read()` now redirects the two old names to the reissues via a
`REISSUED` map, so existing notebooks that ask for `publicData_serology.tsv` keep
working and get the reissue. All five feature tables in `analysis/data_preview/`
were rebuilt afterwards and are **byte-identical** to the ones on disk — which
also resolves the discrepancy found on 2026-09-08, where the tables had been built
from the reissues while `cmiflu.py` still read the July files. The task-folder
tables `task1.3/task1.3_features_v2.csv` / `_v3.csv` were refreshed on
2026-09-15 for the same reason; their only change is `vaccine_season` for
SDY272 (NA -> 2011), a metadata column no model reads — predictions and all
three submission columns are unchanged.

What actually differs between the pairs. Serology: only `virus_in_vaccine` —
49,450 rows corrected, and the reissue adds a third level `"unknown"` (43,284
rows) that the July file coded as `0`. Investigations: `vaccine_season` /
`vaccine` filled in for several arms (SDY56 `ARM442`/`ARM443` NA -> 2010, EXT100
`Ellebedy_QIV` NA -> 2018/QIV).

Two traps in `publicData_serology_260821.tsv`: `virus_in_vaccine` is a **string**,
so `== 1` matches nothing (write `== "1"`), and a row can be `"unknown"` rather
than `0` — treat those as missing, not as "not in the vaccine". That column is the
sole basis for task 2.1's season-relative label. `cmiflu.read()` forces the
column to `str`; left to pandas it comes back as a chunk-wise mix of int and str
(with a DtypeWarning), and `== "1"` then misses the int chunks.

Use `md5sum_260825` as the manifest. The July `md5sum` lists a hash for
`investigations.tsv` that does not match the file as downloaded in July, and
names `sample_submission_part1.tsv`, which does not exist (the file is `.csv`).

## Reference files (Google Drive)

`data/reference_files/` holds the strain lists from the Drive folder named in
`additional_links.txt` (`vaccine_strains_2025.txt`,
`all_challenge_virus_strains.txt`, `vaccine_strains_per_season.txt`). Only
Task 2.1 reads them (`build_predictors.py`, `01_data_preview.ipynb`);
`check_data.py` requires them.

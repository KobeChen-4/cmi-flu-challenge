#!/bin/sh
# Re-run every v2 analysis from this folder, in dependency order.
# Needs ../data_preview/cmiflu.py and the data folder it points to.
# Total runtime on a 4-core laptop: about six minutes.
set -e
cd "$(dirname "$0")"
python3 run_notebook.py feature_screen_v2.ipynb            # writes feature_screen_v2.csv (everything below reads it)
python3 run_notebook.py LOSO_reasoning_v2.ipynb
python3 run_notebook.py direct_fold_v2.ipynb
python3 run_notebook.py imputation_v2.ipynb                # writes imputation_method_v2.csv (per-column: mice or 0.5)
python3 run_notebook.py submission_v2.ipynb                # reads ../task1.1/submission_detail.csv for the v1 comparison
MODE=flat   python3 exhaustive_admissible_v2.py            # deck_admissible_top_v2.csv, admissible_scores_v2.npy
MODE=nested python3 exhaustive_admissible_v2.py            # deck_admissible_nested_v2.csv
FILL=mice MODE=flat   python3 exhaustive_admissible_v2.py  # MICE refitted per fold: deck_admissible_top_v2_mice.csv
FILL=mice MODE=nested python3 exhaustive_admissible_v2.py  # deck_admissible_nested_v2_mice.csv
FILL=mice SEEDS=0,1,2,3 python3 null_check_v2.py              # deck_null_check_v2_mice.csv
SEEDS=0,1,2,3 python3 null_check_v2.py                        # deck_null_check_v2.csv (0.5 fill)
python3 run_notebook.py exhaustive_v2.ipynb                # summary of the search: flat, null, nested, both fills

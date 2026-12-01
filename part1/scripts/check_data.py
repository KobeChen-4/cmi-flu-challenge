#!/usr/bin/env python3
"""Verify that the data directory holds the exact files this repository was run on.

    python3 scripts/check_data.py            # check; exit 1 if a required file is off
    python3 scripts/check_data.py --list     # print the file names, one per line

Only the files the notebooks read are listed (about 24 MB of the 8.3 GB release,
plus three small strain lists from the Google Drive folder).
The RNA-seq, BCR, VDJ and single-cell files are not needed for anything in
analysis/ today. Hashes come from Kaggle's own `md5sum_260825` manifest, the one
shipped with the 2026-08-21/25 reissue; every file below was checked against it
on 2026-09-14. (The first `md5sum` file Kaggle shipped in July lists a hash for
investigations.tsv that does not match the July download, and names
sample_submission_part1.tsv, which does not exist -- do not use that manifest.)

The July-named investigations.tsv and publicData_serology.tsv were superseded by
the _260821 reissues and moved out of data/ on 2026-09-15; cmiflu.read() redirects
the old names. All five feature tables in analysis/data_preview/ rebuild
byte-identically from the reissues, so nothing downstream changed.

Location rule, shared with analysis/data_preview/cmiflu.py: the directory is
<repo>/data/cmi-flu-first-prediction-challenge/ unless CMIFLU_DATA is set.
"""
import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CMIFLU_DATA",
                           REPO / "data" / "cmi-flu-first-prediction-challenge")).expanduser()

# name -> (md5, size in bytes)
MANIFEST = {
    # participant / study metadata
    "participants.tsv":                ("64711bf76366c2002713d8e02733b757",    423590),
    "investigations_260821.tsv":       ("aa313264417d079cbe2382bc027c3d6a",     97242),
    "participant_vaccineHistory.tsv":  ("94106d6c25991bc82208a3806fe8fe7d",    140305),
    # assays read by cmiflu.py (public training studies + the 2025LJI held-out cohort)
    "publicData_cytokine.tsv":         ("fb4460a8e470e05378545bf218b80c2e",    751730),
    "2025LJI_cytokine.tsv":            ("dd3ab3988f3aac6516644bede7687178",    206780),
    "publicData_ex_vivo_flow.tsv":     ("275bb3734e33efcaf45be50677e35079",   2951369),
    "2025LJI_ex_vivo_flow.tsv":        ("21e0df7a283c4c3f15985b815c448617",    573395),
    "publicData_serology_260821.tsv":  ("a08201329b93f7ae59d8da0d850804d2",  18482777),
    "2025LJI_serology.tsv":            ("1d3a758faeb97b0ec16e51cd137200fc",    106258),
    # submission template and the pointer to the Google Drive extras
    "sample_submission_part1.csv":     ("c3a9d94aea873516a31caaddcf59bc93",      1831),
    "additional_links.txt":            ("33f68c4348f6e4c7e8e92ffe1e852eb2",       183),
    # strain lists from the Google Drive folder named in additional_links.txt;
    # analysis/task2.1/build_predictors.py and 01_data_preview.ipynb read them
    # (see data/README.md for where they go)

    "../reference_files/vaccine_strains_2025.txt":
                                       ("2061ee5f2035fb1e029c1b4d1a38ba7f",        94),
    "../reference_files/all_challenge_virus_strains.txt":
                                       ("6ecbc44b6fa3be198dcdc49a4554b59e",       377),
    "../reference_files/vaccine_strains_per_season.txt":
                                       ("73936f2ec584e289ff6c49e47acc2648",      2456),
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if "--list" in sys.argv:
        print("\n".join(MANIFEST))
        return 0

    print(f"data directory: {DATA}")
    if not DATA.is_dir():
        print("  MISSING. Run scripts/get_data.sh, or set CMIFLU_DATA to where the "
              "Kaggle files are.")
        return 1

    bad = 0
    for name, (want_md5, want_size) in MANIFEST.items():
        p = DATA / name
        if not p.exists():
            print(f"  MISSING   {name}")
            bad += 1
            continue
        size = p.stat().st_size
        if size != want_size:
            print(f"  SIZE      {name}: {size} bytes, expected {want_size}")
            bad += 1
            continue
        got = md5(p)
        if got != want_md5:
            print(f"  MD5       {name}: {got}, expected {want_md5}")
            bad += 1
            continue
        print(f"  ok        {name}")

    if bad:
        print(f"\n{bad} file(s) differ from the release the notebooks were run on. "
              "If Kaggle has reissued the data since, results may not reproduce "
              "exactly; compare against data/README.md before re-running anything.")
        return 1
    print(f"\nall {len(MANIFEST)} files match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Parse the PLOS ONE S4 table (Berber & Ross 2026, doi 10.1371/journal.pone.0347314)
into tidy per-person HAI titers.

S4 is the 203-person 'repeater' cohort, three seasons, D0 and D28, one sheet per
subtype. The 2024-2025 season is the only place in any dataset we have where
H3N2 A/District of Columbia/27/2023 (MDCK) was measured -- 203 people, D0 and D28,
no missing cells.

Output: external_hai.csv, one row per (person, season), columns "<strain>_d0" /
"<strain>_d28" on the raw reciprocal-titre scale.
"""
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("PLOS_S4", os.path.join(HERE, "external", "pone.0347314.s004.xlsx"))

# the paper's short codes -> the challenge's strain names (only the ones that match)
CODE2STRAIN = {
    "CA/09": "H1N1 A/California/7/2009",
    "BR/18": "H1N1 A/Brisbane/2/2018",
    "VC/19": "H1N1 A/Victoria/2570/2019",
    "VC/22": "H1N1 A/Victoria/4897/2022",
    "GD/19": "H1N1 A/Guangdong-Maonan/SWL1536/2019",
    "TS/20": "H3N2 A/Tasmania/503/2020",
    "DR/21": "H3N2 A/Darwin/9/2021",
    "DC/23": "H3N2 A/District Of Columbia/27/2023_MDCK",
    "MA/22": "H3N2 A/Massachusetts/18/2022_MDCK",
    "HK/14": "H3N2 A/Hong Kong/4801/2014",
    "SG/16": "H3N2 A/Singapore/INFIMH-160019/2016",
    "KS/17": "H3N2 A/Kansas/14/2017",
    "SA/19": "H3N2 A/South Australia/34/2019",
    "HK/19": "H3N2 A/Hong Kong/2671/2019",
    "PH/13": "Yam B/Phuket/3073/2013",
    "CO/17": "Vic B/Colorado/6/2017",
    "WA/19": "Vic B/Washington/2/2019",
    "AS/21": "Vic B/Austria/1359417/2021",
}

rows = []
for sheet in ["H1N1_HAI_DATA", "H3N2_HAI_DATA", "IBV_HAI_DATA"]:
    raw = pd.read_excel(SRC, sheet_name=sheet, header=None)
    season = raw.iloc[2].ffill()          # row 2 holds the season, merged across columns
    head = raw.iloc[4]                    # row 4 holds "D0 - XX/YY" / "D28 - XX/YY"
    body = raw.iloc[5:].reset_index(drop=True)

    ids = body[0].astype(str).str.strip()
    byear = pd.to_numeric(body[2], errors="coerce")

    for col in range(3, raw.shape[1]):
        h = str(head[col])
        if " - " not in h:
            continue
        day, code = [t.strip() for t in h.split(" - ", 1)]
        if code not in CODE2STRAIN:
            continue
        rows.append(pd.DataFrame({
            "subject": ids,
            "birth_year": byear,
            "season": str(season[col]).strip(),
            "strain": CODE2STRAIN[code],
            "day": day.lower(),                       # d0 / d28
            "value": pd.to_numeric(body[col], errors="coerce"),
        }))

long = pd.concat(rows, ignore_index=True).dropna(subset=["value"])
long = long[long.value > 0]

wide = long.pivot_table(index=["subject", "season", "birth_year"],
                        columns=["strain", "day"], values="value", aggfunc="first")
wide.columns = [f"{s}__{d}" for s, d in wide.columns]
wide = wide.reset_index()

# age at vaccination: season start year minus birth year
wide["age"] = wide.season.str.slice(0, 4).astype(int) - wide.birth_year

out = os.path.join(HERE, "external_hai.csv")
wide.to_csv(out, index=False)

print(f"{len(wide)} person-seasons, {wide.subject.nunique()} people")
print(wide.groupby("season").size().to_string())
dc = "H3N2 A/District Of Columbia/27/2023_MDCK"
for c in [f"{dc}__d0", f"{dc}__d28"]:
    print(f"{c}: n={wide[c].notna().sum()}")
print("\nnon-missing counts per column:")
print(wide.notna().sum().to_string())

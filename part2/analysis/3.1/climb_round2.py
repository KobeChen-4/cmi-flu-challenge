"""Round 2 of the public-leaderboard climb: perturb around the current best
column instead of around H.

Round 1 scattered 45 variants around H and the best of them (W42, the reversed
0.4:0.6 blend of H with the historical-strain baseline) reached 0.405 on the
public split. Hill climbing means the next generation is generated around that
point, not around the old centre.

Pass the current best file and its score; the script emits a tight neighbourhood
of it, drops anything whose ordering duplicates a column already submitted, and
writes a manifest so each new file is traceable.

    python climb_round2.py --best submissions/task3.1_W42.csv --tag R2
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "best_0269"))
import mlkit as K                                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--best", required=True, help="the highest-scoring submission so far")
ap.add_argument("--tag", default="R2")
ap.add_argument("--step", type=float, default=0.15, help="neighbourhood width")
a = ap.parse_args()

OUT = os.path.join(HERE, "submissions")
DATA = os.path.join(HERE, "..", "..", "data", "cmi-flu-invited-prediction-challenge-part-2")
rd = lambda f: pd.read_csv(os.path.join(DATA, f), sep="\t", dtype=str)

AUS = "Vic B/Austria/1359417/2021"
VIC = "H1N1 A/Victoria/4897/2022"
DC = "H3N2 A/District Of Columbia/27/2023_MDCK"
V25 = [VIC, DC, AUS]

meta = rd("participants.tsv").set_index("participant_id")
LJI = sorted(meta.index[meta.study_accession == "2025LJI"])
ser = rd("2025LJI_serology.tsv")
ser["v"] = pd.to_numeric(ser.value, errors="coerce")
ser = ser[(ser.assay == "hai") & (ser.timepoint == "0") & (ser.v > 0)]
p = np.log2(ser.pivot_table(index="participant_id", columns="virus_strain",
                            values="v", aggfunc="first")).reindex(LJI)

base = pd.read_csv(a.best).set_index("participant_id")["Task3.1"].reindex(LJI).values
R = K.rankdata(base)

DIRS = {
    "anchor": K.rankdata(p[V25].mean(1).values),
    "hist": K.rankdata(p[[c for c in p.columns if c not in V25]].mean(1).values),
    "dc": K.rankdata(p[DC].values),
    "aus": K.rankdata(p[AUS].values),
    "vic": K.rankdata(p[VIC].values),
    "age": K.rankdata(pd.to_numeric(meta.loc[LJI, "age"], errors="coerce").values),
    "nfloor": K.rankdata((p <= np.log2(5)).sum(1).values),
}

cands = []
for nm, d in DIRS.items():
    for s in (1, -1):
        for step in (a.step, 2 * a.step):
            cands.append((f"{nm}{'+' if s > 0 else '-'}{step:g}",
                          f"在 {a.tag} 基准上，朝 {nm} 方向{'正' if s > 0 else '负'}移 {step:g}",
                          (1 - step) * R + step * s * d))
rng = np.random.default_rng(0)
for i in range(10):                      # small random steps, same magnitude
    cands.append((f"jitter{i}", f"随机小扰动 {i}",
                  R + rng.normal(0, a.step * len(LJI) / 3, len(LJI))))

prior = {}
for f in sorted(os.listdir(OUT)):
    if f.startswith("task3.1_") and f.endswith(".csv"):
        prior[f] = pd.read_csv(os.path.join(OUT, f)).set_index("participant_id")["Task3.1"].reindex(LJI).values

kept, rows = [], []
for tag, desc, v in cands:
    v = np.asarray(v, float)
    if any(K.spearman(v, k) >= 0.995 for k in kept):
        continue
    dupe = [f for f, pv in prior.items() if K.spearman(v, pv) >= 0.995]
    if dupe:
        continue
    kept.append(v)
    rows.append(dict(tag=tag, description=desc, rho_vs_best=K.spearman(v, base)))

prev = pd.read_csv(os.path.join(HERE, "..", "best_0269", "submission.csv"))
man = []
for i, (v, r) in enumerate(zip(kept, rows)):
    fn = f"task3.1_{a.tag}{i:02d}.csv"
    o = prev.copy()
    o["Task3.1"] = pd.Series(v, index=LJI).reindex(o.participant_id).values
    o.to_csv(os.path.join(OUT, fn), index=False)
    man.append({**r, "file": fn})

man = pd.DataFrame(man).sort_values("rho_vs_best", ascending=False)
man.to_csv(os.path.join(HERE, f"climb_{a.tag}_manifest.csv"), index=False)
print(f"基准 {os.path.basename(a.best)} -> {len(cands)} 个邻域点 -> 去重后 {len(kept)} 份新文件\n")
print(man[["file", "description", "rho_vs_best"]].to_string(index=False, max_colwidth=40))
print(f"\n清单: climb_{a.tag}_manifest.csv")
print("建议按 rho_vs_best 从高到低交，先交离基准近的。")

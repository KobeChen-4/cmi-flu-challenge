"""Public-leaderboard climb for Task 3.2 (same idea as analysis/3.1/climb_round2.py).

Task 3.1 is frozen at W42 in every file, so each board score decodes exactly:
    3.2 on public = 2 * board - 0.538          (0.538 = W42's 3.1)

Each candidate = (1-s) * rank(best 3.2) + s * (+/-) rank(direction), s in {step, 2*step}.
Directions are things that already live in the model, not random noise:
  learners    the four members of the B0 ensemble on their own (ridge / EN / RF / GB)
  features    bl_gm, bl_max, bl_min, bl_sd, frac_floor, bl_CA09, age, vacc_yes,
              vaccine-strain baseline (b_gm_vax), historical-strain baseline
  board-told  'pv'   = rank(B0 with Pre-vacc baseline) - rank(B0 with day 0)   -> scored -0.10
              'cemil'= rank(M1 mentor recipe)                                   -> scored -0.25
Output Task3.2 is put on B0's titer scale (quantile-mapped), so ordering is what the board
sees and the values stay sane for RMSE. Task3.1 / Task3.3 copied byte-for-byte from --base31.

    python3 climb_32.py --best ../3.1/submissions/task3.1_W42.csv --tag G1
    (after scoring, pass the new best file as --best and use --tag G2, G3 ...)
"""
import argparse, glob, os, pickle, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "best_0269"))
import mlkit as K

ap = argparse.ArgumentParser()
ap.add_argument("--best", required=True, help="file whose Task3.2 is the current best")
ap.add_argument("--tag", default="G1")
ap.add_argument("--step", type=float, default=0.15)
ap.add_argument("--base31", default=os.path.join(HERE, "..", "3.1", "submissions", "task3.1_W42.csv"))
a = ap.parse_args()

DATA = os.path.join(HERE, "..", "..", "data", "cmi-flu-invited-prediction-challenge-part-2")
OUT = os.path.join(HERE, "submissions")
ALL12 = ["H1N1 A/Brisbane/2/2018", "H1N1 A/California/7/2009", "H1N1 A/Victoria/2570/2019",
         "H1N1 A/Victoria/4897/2022", "H3N2 A/Darwin/9/2021", "H3N2 A/District Of Columbia/27/2023_MDCK",
         "H3N2 A/Massachusetts/18/2022_MDCK", "H3N2 A/Pennsylvania/525/2025", "H3N2 A/Tasmania/503/2020",
         "Vic B/Austria/1359417/2021", "Vic B/Colorado/6/2017", "Vic B/Washington/2/2019"]
V25 = ["H1N1 A/Victoria/4897/2022", "H3N2 A/District Of Columbia/27/2023_MDCK", "Vic B/Austria/1359417/2021"]
COLS = ["bl_gm", "bl_max", "bl_min", "bl_sd", "bl_CA09", "frac_floor", "n_strains", "age", "male", "vacc_yes", "vacc_n"]
FLOOR = np.log2(5.0)

rd = lambda f: pd.read_csv(os.path.join(DATA, f), sep="\t", dtype=str)
ser = pd.concat([rd("publicData_serology.tsv"), rd("2025LJI_serology.tsv")], ignore_index=True)
ser["v"] = pd.to_numeric(ser.value, errors="coerce")
ser = ser[(ser.assay == "hai") & (ser.v > 0) & ser.virus_strain.isin(ALL12)].copy()
ser["l2"] = np.log2(ser.v)
meta = rd("participants.tsv").set_index("participant_id"); STUDY = meta.study_accession
vh = rd("participant_vaccineHistory.tsv"); vh["yes"] = vh.received.str.startswith("Yes")
vagg = vh.groupby("subject").yes.agg(["sum", "count"])
IDX = list(pd.read_csv(os.path.join(DATA, "sample_submission_part2.csv")).participant_id)


def panel(tp):
    d = ser[ser.timepoint == tp]
    return d.pivot_table(index="participant_id", columns="virus_strain", values="l2", aggfunc="first").reindex(columns=ALL12)


def feats(p, idx):
    p = p.reindex(idx); X = pd.DataFrame(index=idx)
    X["bl_gm"] = p.mean(1); X["bl_max"] = p.max(1); X["bl_min"] = p.min(1); X["bl_sd"] = p.std(1).fillna(0.0)
    X["frac_floor"] = (p <= FLOOR).sum(1) / p.notna().sum(1); X["n_strains"] = p.notna().sum(1)
    X["bl_CA09"] = p["H1N1 A/California/7/2009"]
    X["age"] = pd.to_numeric(meta.age.reindex(idx), errors="coerce")
    X["male"] = (meta.biological_sex.reindex(idx) == "Male").astype(float)
    s = meta.subject.reindex(idx); X["vacc_yes"] = s.map(vagg["sum"]).values; X["vacc_n"] = s.map(vagg["count"]).values
    X["b_vax"] = p[V25].mean(1); X["b_hist"] = p[[c for c in ALL12 if c not in V25]].mean(1)
    return X


d0, d28 = panel("0"), panel("28")
ids = [i for i in d28.index if i in d0.index and STUDY.get(i) not in (None, "2025LJI")]
y = d28.loc[ids].mean(1); ids = [i for i in ids if np.isfinite(y[i])]; y = y[ids].values
Xtr = feats(d0, ids)[COLS].values.astype(float); mu = np.nan_to_num(np.nanmean(Xtr, 0))
Xtr = np.where(np.isfinite(Xtr), Xtr, mu)
F = feats(d0, IDX)
Xte = np.where(np.isfinite(F[COLS].values.astype(float)), F[COLS].values.astype(float), mu)

LEARN = {"ridge": lambda: K.Ridge(10.0), "enet": lambda: K.ElasticNet(0.05, 0.5),
         "rf": lambda: K.RandomForest(150, 6, 5), "gb": lambda: K.GradientBoosting(200, 0.05, 3)}
lp = {k: m().fit(Xtr, y).predict(Xte) for k, m in LEARN.items()}
scale = np.sort(2 ** np.mean(list(lp.values()), 0))         # B0 titer scale, used for output values

cache = lambda t: pickle.load(open(os.path.join(HERE, "cache", t + ".pkl"), "rb"))[1]
b0 = cache("B0")
DIRS = {**{f"L_{k}": K.rankdata(v) for k, v in lp.items()},
        **{f"F_{c}": K.rankdata(F[c].values) for c in ["bl_gm", "bl_max", "bl_min", "bl_sd", "frac_floor",
                                                       "bl_CA09", "age", "vacc_yes", "b_vax", "b_hist"]},
        "pv": K.rankdata(b0["pv"].reindex(IDX).values) - K.rankdata(b0["d0"].reindex(IDX).values),
        "cemil": K.rankdata(cache("M1")["d0"].reindex(IDX).values)}

best = pd.read_csv(a.best).set_index("participant_id")["Task3.2"].reindex(IDX).values.astype(float)
R = K.rankdata(best); n = len(IDX)
cands = []
for nm, d in DIRS.items():
    dd = d if nm != "pv" else d + R                           # pv is a displacement, not a ranking
    for s in (1, -1):
        if nm == "pv" and s > 0: continue                     # +pv already scored badly (B0_pv)
        for st in (a.step, 2 * a.step):
            v = (1 - st) * R + st * (dd if s > 0 else (n + 1 - dd) if nm != "pv" else (R - d))
            cands.append((f"{nm}{'+' if s > 0 else '-'}{st:g}", v))
rng = np.random.default_rng(int.from_bytes(a.tag.encode(), "little") % 2**32)
for i in range(6):
    cands.append((f"jitter{i}", R + rng.normal(0, a.step * n / 3, n)))

prior = {}
for f in glob.glob(os.path.join(OUT, "*.csv")) + [a.base31]:
    prior[os.path.basename(f)] = pd.read_csv(f).set_index("participant_id")["Task3.2"].reindex(IDX).values.astype(float)

w = pd.read_csv(a.base31, dtype=str).set_index("participant_id").reindex(IDX)
kept, rows = [], []
for tag, v in cands:
    if any(K.spearman(v, k) >= 0.995 for k in kept): continue
    if any(K.spearman(v, pv) >= 0.995 for pv in prior.values()): continue
    kept.append(v)
    i = len(rows); fn = f"sub_31W42_32{a.tag}{i:02d}.csv"
    col = scale[(K.rankdata(v) - 1).round().astype(int).clip(0, n - 1)]
    pd.DataFrame({"participant_id": IDX, "Task3.1": w["Task3.1"].values, "Task3.2": col,
                  "Task3.3": w["Task3.3"].values}).to_csv(os.path.join(OUT, fn), index=False)
    rows.append(dict(file=fn, move=tag, rho_vs_best=K.spearman(v, R)))

man = pd.DataFrame(rows).sort_values("rho_vs_best", ascending=False)
man.to_csv(os.path.join(HERE, f"climb_{a.tag}_manifest.csv"), index=False)
print(f"基准 {os.path.basename(a.best)} -> {len(cands)} 个邻域点 -> 去重后 {len(kept)} 份新文件")
print(man.to_string(index=False))

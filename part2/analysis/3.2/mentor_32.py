"""Task 3.2 -- try mentor's Part-1 Task 2.2 recipe against our 0.269 column.

Task 3.1 is NOT touched: every submission written here copies Task3.1 verbatim
from analysis/3.1/submissions/task3.1_W42.csv (public best, 0.405). Task3.3 is
also copied from that file. Only Task3.2 changes.

    python3 mentor_32.py      -> cv_32_summary.csv, cv_32_perfold.csv,
                                 submissions/sub_31W42_32<tag>.csv

Evaluation is fixed so every variant is compared on the SAME yardstick:
  target   D28 mean log2 HAI over the 12 challenge strains (our 3.2 definition)
  folds    the 26 studies with >= 20 such people, subject-purged LOSO
  score    mean per-study Spearman
mentor's own target (D28 mean over ALL strains tested) is only used as a
TRAINING label in the "yall" variants; scoring is always on the 12-strain label.

Ideas taken from mentor_code/run.py:
  M1  4 baseline summaries over ALL HAI strains (b_gm_all, b_gm_vax, b_max, b_n)
      + age + sex, ridge alpha=100, median + missing-indicator imputation
  M2  the full 9-summary sero_ext block
  M3  training label = all strains tested at D28 (3864 people / 48 studies)
  M4  every baseline timepoint is day 0 and gets averaged. In public data "0"
      and "Pre-vacc" are identical copies, but in LJI they disagree on 13% of
      cells and five strains also have a day -14 draw (r=0.88 with day 0).
      Averaging them lowers measurement noise in the LJI features only, so it
      cannot be cross-validated. The organizers' sheet defines baseline as
      "Pre-vacc" = mean of all baseline draws, so that row is used -> "_pv".
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "best_0269"))
import mlkit as K

DATA = os.path.join(HERE, "..", "..", "data", "cmi-flu-invited-prediction-challenge-part-2")
W42 = os.path.join(HERE, "..", "3.1", "submissions", "task3.1_W42.csv")
OUT = os.path.join(HERE, "submissions")
ALL12 = ["H1N1 A/Brisbane/2/2018", "H1N1 A/California/7/2009", "H1N1 A/Victoria/2570/2019",
         "H1N1 A/Victoria/4897/2022", "H3N2 A/Darwin/9/2021", "H3N2 A/District Of Columbia/27/2023_MDCK",
         "H3N2 A/Massachusetts/18/2022_MDCK", "H3N2 A/Pennsylvania/525/2025", "H3N2 A/Tasmania/503/2020",
         "Vic B/Austria/1359417/2021", "Vic B/Colorado/6/2017", "Vic B/Washington/2/2019"]
FLOOR, PROT, MIN_FOLD = np.log2(5.0), np.log2(40.0), 20
BASE = {"0", "Pre-vacc", "-14", "-7", "-21", "Pre-Vacc", "pre-vacc"}

rd = lambda f: pd.read_csv(os.path.join(DATA, f), sep="\t", dtype=str)
ser = pd.concat([rd("publicData_serology.tsv"), rd("2025LJI_serology.tsv")], ignore_index=True)
ser["v"] = pd.to_numeric(ser.value, errors="coerce")
ser = ser[(ser.assay == "hai") & (ser.v > 0)].copy()
ser["l2"] = np.log2(ser.v)
ser["invax"] = pd.to_numeric(ser.virus_in_vaccine, errors="coerce").fillna(0)
meta = rd("participants.tsv").set_index("participant_id")
STUDY = meta.study_accession
vh = rd("participant_vaccineHistory.tsv"); vh["yes"] = vh.received.str.startswith("Yes")
vagg = vh.groupby("subject").yes.agg(["sum", "count"])
sample = pd.read_csv(os.path.join(DATA, "sample_submission_part2.csv")); IDX = list(sample.participant_id)
cohort = lambda p: str(p).split(".")[0]


def long_baseline(mode):
    """Per person x strain baseline log2 titer. mode='d0': timepoint '0' only (0.269 run.py).
    mode='pv': the organizers' "Pre-vacc" row = arithmetic mean of all baseline draws
    (task sheet footnote **). In public data Pre-vacc == day 0, so CV is identical;
    in LJI it differs on 13% of cells (day -14 exists for 5 strains)."""
    d = {"d0": ser[ser.timepoint == "0"], "pv": ser[ser.timepoint == "Pre-vacc"],
         "all": ser[ser.timepoint.isin(BASE)]}[mode]
    return d.groupby(["participant_id", "virus_strain"]).agg(l2=("l2", "mean"), invax=("invax", "max")).reset_index()


def feats(ids, mode):
    b = long_baseline(mode)
    # ---- ours: 12-strain panel summaries (best_0269/run.py)
    p = b[b.virus_strain.isin(ALL12)].pivot(index="participant_id", columns="virus_strain", values="l2") \
        .reindex(index=ids, columns=ALL12)
    X = pd.DataFrame(index=ids)
    X["bl_gm"] = p.mean(1); X["bl_max"] = p.max(1); X["bl_min"] = p.min(1); X["bl_sd"] = p.std(1).fillna(0.0)
    X["frac_floor"] = (p <= FLOOR).sum(1) / p.notna().sum(1); X["n_strains"] = p.notna().sum(1)
    X["bl_CA09"] = p["H1N1 A/California/7/2009"]
    X["age"] = pd.to_numeric(meta.age.reindex(ids), errors="coerce")
    X["male"] = (meta.biological_sex.reindex(ids) == "Male").astype(float)
    s = meta.subject.reindex(ids)
    X["vacc_yes"] = s.map(vagg["sum"]).values; X["vacc_n"] = s.map(vagg["count"]).values
    # ---- mentor: summaries over ALL HAI strains tested (mentor run.py l.140-145)
    g = b.groupby("participant_id").l2
    gv = b[b.invax == 1].groupby("participant_id").l2.mean()
    gn = b[b.invax == 0].groupby("participant_id").l2.mean()
    C = pd.DataFrame({"b_gm_all": g.mean(), "b_gm_vax": gv, "b_gm_nonvax": gn, "b_max": g.max(), "b_min": g.min(),
                      "b_sd": g.std(), "b_n": g.count().astype(float), "b_range": g.max() - g.min(),
                      "b_frac_prot": b.assign(q=(b.l2 >= PROT).astype(float)).groupby("participant_id").q.mean()})
    return X.join(C.reindex(ids))


FS = {
    "ours11": ["bl_gm", "bl_max", "bl_min", "bl_sd", "bl_CA09", "frac_floor", "n_strains", "age", "male", "vacc_yes", "vacc_n"],
    "cemil4": ["b_gm_all", "b_gm_vax", "b_max", "b_n", "age", "male"],
    "cemil9": ["b_gm_all", "b_gm_vax", "b_gm_nonvax", "b_max", "b_min", "b_sd", "b_n", "b_range", "b_frac_prot", "age", "male"],
    "ours_vax": ["bl_gm", "bl_max", "bl_min", "bl_sd", "bl_CA09", "frac_floor", "n_strains", "age", "male",
                 "vacc_yes", "vacc_n", "b_gm_vax"],
    "union": ["bl_gm", "bl_max", "bl_min", "bl_sd", "bl_CA09", "frac_floor", "n_strains", "age", "male", "vacc_yes", "vacc_n",
              "b_gm_all", "b_gm_vax", "b_max", "b_n"],
}


class MedInd:
    """mentor's SimpleImputer(median, add_indicator=True), fitted on the training side only."""
    def fit(self, V):
        self.med = np.nan_to_num(np.nanmedian(V, 0)); self.ind = np.where(np.isnan(V).any(0))[0]; return self
    def transform(self, V):
        return np.hstack([np.where(np.isnan(V), self.med, V), np.isnan(V[:, self.ind]).astype(float)])


class MeanImp:
    """0.269 run.py prep(): training mean, no indicator."""
    def fit(self, V): self.mu = np.nan_to_num(np.nanmean(V, 0)); return self
    def transform(self, V): return np.where(np.isnan(V), self.mu, V)


LEARN = {
    "ridge10": [lambda: K.Ridge(10.0)],
    "ridge100": [lambda: K.Ridge(100.0)],
    "ens4": [lambda: K.Ridge(10.0), lambda: K.ElasticNet(0.05, 0.5),
             lambda: K.RandomForest(150, 6, 5), lambda: K.GradientBoosting(200, 0.05, 3)],
}


def fitpred(Xtr, ytr, Xte, learn, imp):
    I = (MedInd if imp == "medind" else MeanImp)().fit(Xtr)
    A, B = I.transform(Xtr), I.transform(Xte)
    ps = [m().fit(A, ytr).predict(B) for m in LEARN[learn]]
    return np.mean(ps, 0), np.mean([K.rankdata(q) for q in ps], 0)


# ------------------------------------------------------------------ labels
d28 = ser[ser.timepoint == "28"]
y12 = d28[d28.virus_strain.isin(ALL12)].groupby("participant_id").l2.mean()
yall = d28.groupby("participant_id").l2.mean()
has0 = set(ser[ser.timepoint == "0"].participant_id)
# evaluation pool = exactly the 0.269 run.py pool
ev = [i for i in y12.index if i in has0 and STUDY.get(i) not in (None, "2025LJI")]
# mentor-style training pool for yall: anyone with D28 + baseline, not LJI
tr_all = [i for i in yall.index if i in has0 and cohort(i) != "2025LJI"]
pool = sorted(set(ev) | set(tr_all))
F = feats(pool, "d0")
st = pd.Series({i: STUDY.get(i, cohort(i)) for i in pool})
sj = pd.Series({i: meta.subject.get(i, i) if i in meta.index else i for i in pool})
vc = st.reindex(ev).value_counts(); FOLDS = sorted(vc[vc >= MIN_FOLD].index)
LJI = [i for i in IDX]
F_lji = {m: feats(LJI, m) for m in ("d0", "pv")}
print(f"eval pool {len(ev)} people, {len(FOLDS)} folds | yall training pool {len(tr_all)} people, "
      f"{st.reindex(tr_all).nunique()} studies")


def variant(fs, learn, imp, label):
    trpool = ev if label == "y12" else tr_all
    ylab = y12 if label == "y12" else yall
    rows = []
    for s in FOLDS:
        held = [i for i in ev if st[i] == s]
        hs = set(sj[held])
        trn = [i for i in trpool if st[i] != s and sj[i] not in hs]
        pv, pr = fitpred(F.loc[trn, FS[fs]].values.astype(float), ylab[trn].values,
                         F.loc[held, FS[fs]].values.astype(float), learn, imp)
        yt = y12[held].values
        rows.append(dict(study=s, n=len(held), rho_val=K.spearman(pv, yt), rho_rank=K.spearman(pr, yt),
                         rmse=float(np.sqrt(np.mean((pv - yt) ** 2)))))
    f = pd.DataFrame(rows)
    full = {}
    for m in ("d0", "pv"):
        pv, pr = fitpred(F.loc[trpool, FS[fs]].values.astype(float), ylab[trpool].values,
                         F_lji[m][FS[fs]].values.astype(float), learn, imp)
        full[m] = pd.Series(pv, index=LJI)
    return f, full


GRID = [  # (tag, featureset, learner, imputer, training label)
    ("B0",        "ours11", "ens4",     "mean",   "y12"),   # the 0.269 column (value-averaged)
    ("O_r10",     "ours11", "ridge10",  "mean",   "y12"),
    ("O_r100",    "ours11", "ridge100", "medind", "y12"),
    ("Ovax_r10",  "ours_vax","ridge10", "medind", "y12"),
    ("Ovax_ens",  "ours_vax","ens4",    "medind", "y12"),
    ("M1",        "cemil4", "ridge100", "medind", "y12"),   # mentor 2.2 exact recipe, our label
    ("M1yall",    "cemil4", "ridge100", "medind", "yall"),  # mentor 2.2 exact recipe AND label
    ("M2",        "cemil9", "ridge10",  "medind", "y12"),
    ("M2yall",    "cemil9", "ridge10",  "medind", "yall"),
    ("M2r100",    "cemil9", "ridge100", "medind", "y12"),
    ("U_ens",     "union",  "ens4",     "medind", "y12"),
    ("U_r100",    "union",  "ridge100", "medind", "y12"),
    ("M1ens",     "cemil4", "ens4",     "medind", "y12"),
    ("M2ens",     "cemil9", "ens4",     "medind", "y12"),
    ("M2ens_yall","cemil9", "ens4",     "medind", "yall"),
]

import pickle
CACHE = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
ONLY = sys.argv[1:]           # python3 mentor_32.py B0 M1 ...  -> compute only these, then stop
summ, perf, preds = [], [], {}
for tag, fs, lr, imp, lab in GRID:
    pk = os.path.join(CACHE, tag + ".pkl")
    if ONLY and tag not in ONLY: 
        if not os.path.exists(pk): continue
    if os.path.exists(pk) and not (ONLY and tag in ONLY):
        f, full = pickle.load(open(pk, "rb"))
    else:
        f, full = variant(fs, lr, imp, lab); pickle.dump((f, full), open(pk, "wb"))
    f["tag"] = tag; perf.append(f); preds[tag] = full
    summ.append(dict(tag=tag, features=fs, learner=lr, imputer=imp, train_label=lab,
                     loso_mean=f.rho_val.mean(), loso_rank_avg=f.rho_rank.mean(), worst=f.rho_val.min(),
                     n_pos=int((f.rho_val > 0).sum()), rmse=f.rmse.mean()))
    print(f"{tag:11s} {fs:7s} {lr:8s} {lab:4s}  LOSO {f.rho_val.mean():.3f} (rank-avg {f.rho_rank.mean():.3f})"
          f"  worst {f.rho_val.min():.3f}  pos {int((f.rho_val>0).sum())}/{len(f)}  RMSE {f.rmse.mean():.3f}", flush=True)
if ONLY: sys.exit(0)

P = pd.concat(perf); P.to_csv(os.path.join(HERE, "cv_32_perfold.csv"), index=False)

# ---- blends of B0 with the mentor variants, fold-by-fold (needs per-fold predictions -> recompute cheaply)
S = pd.DataFrame(summ)
wide = P.pivot(index="study", columns="tag", values="rho_val")
for t in S.tag:
    S.loc[S.tag == t, "beats_B0_folds"] = int((wide[t] > wide["B0"]).sum())
S.to_csv(os.path.join(HERE, "cv_32_summary.csv"), index=False)

# ------------------------------------------------------------------ submissions
w42 = pd.read_csv(W42, dtype=str).set_index("participant_id").reindex(IDX)   # strings: 3.1/3.3 copied byte-for-byte
b0 = preds["B0"]["d0"]
rows = []
for tag in S.tag:
    for m in ("d0", "pv"):
        name = f"sub_31W42_32{tag}" + ("_pv" if m == "pv" else "")
        col = 2 ** preds[tag][m].reindex(IDX)          # titer scale -> usable for RMSE too
        out = pd.DataFrame({"participant_id": IDX, "Task3.1": w42["Task3.1"].values,
                            "Task3.2": col.values, "Task3.3": w42["Task3.3"].values})
        assert out.notna().all().all()
        out.to_csv(os.path.join(OUT, name + ".csv"), index=False)
        rows.append(dict(file=name + ".csv", task31="W42 (verbatim)", task32=tag, lji_baseline=m,
                         loso=float(S.loc[S.tag == tag, "loso_mean"].iloc[0]),
                         rho_vs_current32=K.spearman(col.values, w42["Task3.2"].astype(float).values)))
M = pd.DataFrame(rows); M.to_csv(os.path.join(HERE, "submissions_manifest.csv"), index=False)
print(M.round(3).to_string(index=False))

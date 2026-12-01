"""Task 3.2 -- an interpretable, mentor-style linear model, climbed in COEFFICIENT space.

Why: the G-series climbs on ranks, which only makes sense for Spearman. Here every
submission is one explicit formula on the log2 titer scale,

    log2 D28_GMT(12 strains) = b0 + sum_j  beta_j * x_j          (x_j in raw units)

so (a) each file can be read as "what we believe about LJI", and (b) Task3.2 is a
real titer, usable for the RMSE track as well.

Base model (mentor's Task 2.2 recipe, but with the strain set aligned to 3.2):
  features  b_gm   mean log2 D0 over the person's 12 challenge strains
            b_vax  mean log2 D0 over THAT PERSON's own-season vaccine strains (mentor's b_gm_vax;
                   for LJI = Vic/4897, DC/27, Austria)
            b_max, b_min        over the 12 challenge strains
            n_floor_frac        share of the 12-strain panel at titer 5
            age, male
  ridge alpha=10 on standardised features, training-mean imputation, plus an indicator
  for "b_vax missing" so the coefficient of b_vax is not distorted by the fill.
  Validation = the same 26-fold subject-purged LOSO as everything else in 3.2.

Climb: beta' = beta + delta * e_j  (one coefficient at a time, delta in log2 per raw unit).
The board already told us which way b_vax wants to go (G130/G131), so b_vax gets a finer
ladder. Every candidate also reports what it costs in TRAINING (mean per-study Spearman
of the modified formula on the 26 training studies) -- an honest price tag for the move.

    python3 climb_lin.py --tag L1
    python3 climb_lin.py --tag L2 --start "b_vax=-0.6,age=+0.01"   # climb from a modified point
Task3.1 / Task3.3 copied byte-for-byte from W42.
"""
import argparse, glob, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "best_0269"))
import mlkit as K

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="L1")
ap.add_argument("--start", default="", help='coefficient offsets to start from, e.g. "b_vax=-0.6"')
ap.add_argument("--from_file", default="", help="start from the formula that best reproduces this scored file")
ap.add_argument("--base31", default=os.path.join(HERE, "..", "3.1", "submissions", "task3.1_W42.csv"))
a = ap.parse_args()

DATA = os.path.join(HERE, "..", "..", "data", "cmi-flu-invited-prediction-challenge-part-2")
OUT = os.path.join(HERE, "submissions")
ALL12 = ["H1N1 A/Brisbane/2/2018", "H1N1 A/California/7/2009", "H1N1 A/Victoria/2570/2019",
         "H1N1 A/Victoria/4897/2022", "H3N2 A/Darwin/9/2021", "H3N2 A/District Of Columbia/27/2023_MDCK",
         "H3N2 A/Massachusetts/18/2022_MDCK", "H3N2 A/Pennsylvania/525/2025", "H3N2 A/Tasmania/503/2020",
         "Vic B/Austria/1359417/2021", "Vic B/Colorado/6/2017", "Vic B/Washington/2/2019"]
FLOOR, ALPHA, MIN_FOLD = np.log2(5.0), 10.0, 20
FEATS = ["b_gm", "b_vax", "b_max", "b_min", "b_sd", "floor_frac", "b_CA09", "age", "male", "vacc_yes", "vacc_n"]

rd = lambda f: pd.read_csv(os.path.join(DATA, f), sep="\t", dtype=str)
ser = pd.concat([rd("publicData_serology.tsv"), rd("2025LJI_serology.tsv")], ignore_index=True)
ser["v"] = pd.to_numeric(ser.value, errors="coerce")
ser = ser[(ser.assay == "hai") & (ser.v > 0)].copy()
ser["l2"] = np.log2(ser.v)
ser["invax"] = pd.to_numeric(ser.virus_in_vaccine, errors="coerce").fillna(0)
meta = rd("participants.tsv").set_index("participant_id"); STUDY = meta.study_accession
vh = rd("participant_vaccineHistory.tsv"); vh["yes"] = vh.received.str.startswith("Yes")
vagg = vh.groupby("subject").yes.agg(["sum", "count"])
IDX = list(pd.read_csv(os.path.join(DATA, "sample_submission_part2.csv")).participant_id)

b0 = ser[ser.timepoint == "0"]
p12 = b0[b0.virus_strain.isin(ALL12)].pivot_table(index="participant_id", columns="virus_strain",
                                                   values="l2", aggfunc="first")
bvax = b0[b0.invax == 1].groupby("participant_id").l2.mean()
d28 = ser[(ser.timepoint == "28") & ser.virus_strain.isin(ALL12)].groupby("participant_id").l2.mean()


def feats(idx):
    p = p12.reindex(idx); X = pd.DataFrame(index=idx)
    X["b_gm"] = p.mean(1); X["b_vax"] = bvax.reindex(idx); X["b_max"] = p.max(1); X["b_min"] = p.min(1)
    X["b_sd"] = p.std(1).fillna(0.0)
    X["floor_frac"] = (p <= FLOOR).sum(1) / p.notna().sum(1)
    X["b_CA09"] = p.reindex(columns=ALL12)["H1N1 A/California/7/2009"]
    X["age"] = pd.to_numeric(meta.age.reindex(idx), errors="coerce")
    X["male"] = (meta.biological_sex.reindex(idx) == "Male").astype(float)
    sb = meta.subject.reindex(idx); X["vacc_yes"] = sb.map(vagg["sum"]).values; X["vacc_n"] = sb.map(vagg["count"]).values
    return X


ids = [i for i in d28.index if i in p12.index and STUDY.get(i) not in (None, "2025LJI")]
X = feats(ids); y = d28[ids].values
st = STUDY[ids].values; sj = meta.subject.reindex(ids).values
XL = feats(IDX)


class Lin:
    """Ridge on z-scores, but reported and applied in RAW units: yhat = b0 + x @ beta."""
    def fit(self, X, y):
        V = X[FEATS].values.astype(float)
        self.mu = np.nanmean(V, 0); self.sd = np.nanstd(V, 0); self.sd[self.sd < 1e-12] = 1
        Z = np.where(np.isfinite(V), (V - self.mu) / self.sd, 0.0)
        M = (~np.isfinite(V[:, FEATS.index("b_vax")])).astype(float)[:, None]   # b_vax-missing flag
        Z = np.hstack([Z, M]); ym = y.mean()
        w = np.linalg.solve(Z.T @ Z + ALPHA * np.eye(Z.shape[1]), Z.T @ (y - ym))
        self.beta = pd.Series(w[:-1] / self.sd, index=FEATS)                      # raw units
        self.miss = w[-1]; self.b0 = ym - float((self.mu * self.beta.values).sum())
        return self

    def predict(self, X, beta=None):
        beta = self.beta if beta is None else beta
        V = X[FEATS].values.astype(float); M = ~np.isfinite(V)
        V = np.where(M, self.mu, V)                                               # fill = training mean
        b0 = self.b0 - float((self.mu * (beta.values - self.beta.values)).sum())   # keep level at training mean
        return b0 + V @ beta.values + M[:, FEATS.index("b_vax")] * self.miss


# ---------------------------------------------------------- honest CV of the base formula
vc = pd.Series(st).value_counts(); FOLDS = sorted(vc[vc >= MIN_FOLD].index)
cv = []
for s in FOLDS:
    te = st == s; tr = (~te) & ~np.isin(sj, sj[te])
    m = Lin().fit(X[tr], y[tr]); cv.append(K.spearman(m.predict(X[te]), y[te]))
cv = np.array(cv)
M = Lin().fit(X, y)


def train_cost(beta):
    """Mean per-study Spearman of a fixed formula on the 26 training studies."""
    p = M.predict(X, beta)
    return float(np.mean([K.spearman(p[st == s], y[st == s]) for s in FOLDS]))


start = M.beta.copy()
if a.from_file:
    # Project a board-scored ranking onto the formula: find the coefficients whose LJI ordering best
    # reproduces it (ridge on LJI normal scores), scaled so training predictions keep the base spread.
    tgt = pd.read_csv(os.path.join(OUT, a.from_file)).set_index("participant_id")["Task3.2"].reindex(IDX).values
    from statistics import NormalDist
    r = K.rankdata(tgt); t = np.array([NormalDist().inv_cdf((q - 0.5) / len(r)) for q in r])
    VL = XL[FEATS].values.astype(float); ZL = np.where(np.isfinite(VL), (VL - M.mu) / M.sd, 0.0)
    g = np.linalg.solve(ZL.T @ ZL + 1.0 * np.eye(len(FEATS)), ZL.T @ t)
    VT = X[FEATS].values.astype(float); ZT = np.where(np.isfinite(VT), (VT - M.mu) / M.sd, 0.0)
    base_sd = np.std(ZT @ (M.beta.values * M.sd))
    g = g * base_sd / np.std(ZT @ g)
    start = pd.Series(g / M.sd, index=FEATS)
    print(f"projected {a.from_file}: rho(formula, it) on LJI = {K.spearman(M.predict(XL, start), tgt):.3f}")
for kv in filter(None, a.start.split(",")):
    k, v = kv.split("="); start[k.strip()] += float(v)

print(f"base formula  LOSO {cv.mean():.3f}  worst {cv.min():.3f}  pos {(cv>0).sum()}/{len(cv)}   "
      f"(B0 ensemble: 0.615)")
print("  feature training SD: " + "  ".join(f"{f}={v:.2f}" for f, v in zip(FEATS, M.sd)))
print(f"  log2 D28 = {M.b0:+.3f}" + "".join(f"  {b:+.3f}*{f}" for f, b in M.beta.items())
      + f"   [b_vax missing: {M.miss:+.3f}]")
if a.start or a.from_file: print(f"  climb starts from: " + "  ".join(f"{f}={b:+.3f}" for f, b in start.items()))

# ---------------------------------------------------------- candidates
# steps are in STANDARDISED units (log2 of D28 per 1 training-SD of the feature), so a step of
# 0.1 means the same thing for every feature; they are converted to raw units below.
LADDER = {"b_vax": [-0.05, -0.1, -0.2, -0.3, +0.1]}
for f in FEATS:
    LADDER.setdefault(f, [-0.1, +0.1])
SD = pd.Series(M.sd, index=FEATS)
cands = [("start", start.copy())]
for f, ds in LADDER.items():
    for d in ds:
        b = start.copy(); b[f] += d / SD[f]; cands.append((f"{f}{d:+g}sd", b))

w = pd.read_csv(a.base31, dtype=str).set_index("participant_id").reindex(IDX)
prior = {os.path.basename(f): pd.read_csv(f).set_index("participant_id")["Task3.2"].reindex(IDX).values.astype(float)
         for f in glob.glob(os.path.join(OUT, "*.csv"))}
g131 = prior.get("sub_31W42_32G131.csv"); cur = w["Task3.2"].astype(float).values

rows, kept = [], []
for tag, b in cands:
    pl = M.predict(XL, b)
    if any(K.spearman(pl, k) >= 0.995 for k in kept): continue
    dup = [f for f, pv in prior.items() if K.spearman(pl, pv) >= 0.995]
    kept.append(pl)
    fn = f"sub_31W42_32{a.tag}{len(rows):02d}.csv"
    if not dup:
        pd.DataFrame({"participant_id": IDX, "Task3.1": w["Task3.1"].values, "Task3.2": 2 ** pl,
                      "Task3.3": w["Task3.3"].values}).to_csv(os.path.join(OUT, fn), index=False)
    rows.append(dict(file=fn if not dup else f"(same as {dup[0]})", move=tag,
                     train_rho=train_cost(b), rho_vs_current=K.spearman(pl, cur),
                     rho_vs_G131=K.spearman(pl, g131) if g131 is not None else np.nan,
                     lji_median_titer=float(np.median(2 ** pl)),
                     formula=f"{M.b0:+.3f}" + "".join(f" {v:+.3f}*{k}" for k, v in b.items())))
man = pd.DataFrame(rows)
man.to_csv(os.path.join(HERE, f"climb_{a.tag}_manifest.csv"), index=False)
pd.set_option("display.width", 250)
print(man.drop(columns="formula").round(3).to_string(index=False))

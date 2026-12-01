"""Recovery quality vs downstream usefulness, for the four imputable columns.
VARIANT 2 (2026-09-08): SDY515 removed; reads feature_screen_v2.csv.

Mask-and-recover: hide 20% of the observed cells at random, impute, compare the
filled values with the truth. rho = did the ordering come back; sd_ratio =
sd(imputed)/sd(truth), where <1 means the imputer returned values tighter than
reality, which makes a column look cleaner to the model than it is.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "../data_preview")
import cmiflu as cf
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import nan_euclidean_distances
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer

K = 5; RNG = np.random.RandomState(0); MASK = 0.20
DROP = ["SDY515"]                        # <- the one switch
screen = pd.read_csv("feature_screen_v2.csv"); KEEP = screen.loc[screen.verdict=="keep","feature"].tolist()
y = cf.label("1.1"); table,_ = cf.build_feature_table(y); train = table[table.is_flu_arm].copy()
train = train[~train.study_accession.isin(DROP)].copy()
STUDIES = train.study_accession.value_counts().index.tolist(); study = train.study_accession.values
ASSAY = [c for c in KEEP if c.startswith(("cyto_","flow_","sero_"))]
CORE  = ["cyto_IP10","cyto_MCP1","cyto_GMCSF","cyto_MIP1B","cyto_IFNG"]
IMPUTABLE = ["cyto_MCP1","cyto_GMCSF","cyto_MIP1B","cyto_IL10"]
pct = lambda s: s.rank(pct=True)
R = np.column_stack([train.groupby("study_accession")[c].transform(pct) for c in ASSAY])

class MedianRank:
    name="median-rank"
    def fit(self,X,s): return self
    def transform(self,X,s): return np.where(np.isnan(X),0.5,X)
class KNN:
    def __init__(self,cols,distance_cols=None,same_study=False,name=None):
        self.cols=cols; self.dcols=[cols.index(c) for c in (distance_cols or cols)]
        self.same_study=same_study; self.name=name
    def fit(self,X,s): self.ref,self.ref_study=X,s; return self
    def transform(self,X,s):
        out=X.copy(); D=nan_euclidean_distances(X[:,self.dcols],self.ref[:,self.dcols])
        for i in range(X.shape[0]):
            for j in np.where(np.isnan(X[i]))[0]:
                ok=~np.isnan(self.ref[:,j])
                if self.same_study: ok &= (self.ref_study==s[i])
                cand=np.where(ok&np.isfinite(D[i]))[0]
                if not len(cand): out[i,j]=0.5; continue
                out[i,j]=self.ref[cand[np.argsort(D[i,cand])[:K]],j].mean()
        return out
class MICE:
    name="MICE"
    def fit(self,X,s): self.imp=IterativeImputer(max_iter=10,random_state=0).fit(X); return self
    def transform(self,X,s): return np.clip(self.imp.transform(X),0,1)

def build():
    return [MedianRank(),
            KNN(ASSAY, same_study=True, name="kNN within study"),
            KNN(ASSAY, distance_cols=CORE, name="kNN core-5"),
            MICE()]

idx = [ASSAY.index(c) for c in IMPUTABLE]
obs = [(i,j) for j in idx for i in np.where(~np.isnan(R[:,j]))[0]]
hide = [obs[k] for k in RNG.choice(len(obs), int(MASK*len(obs)), replace=False)]
Rm = R.copy()
for i,j in hide: Rm[i,j]=np.nan

rows=[]
for imp in build():
    F = imp.fit(Rm, study).transform(Rm, study)
    truth = np.array([R[i,j] for i,j in hide]); got = np.array([F[i,j] for i,j in hide])
    rows.append({"imputer": imp.name,
                 "recovery rho": round(float(spearmanr(truth,got).statistic), 3),
                 "sd ratio": round(float(got.std(ddof=1)/truth.std(ddof=1)), 3)})
q = pd.DataFrame(rows)
# downstream LOSO_3 of "+ scattered (<imputer>)" from imputation_downstream_v2.csv
# (v1 hard-coded the v1 numbers here; v2 reads them)
ds = pd.read_csv("imputation_downstream_v2.csv").set_index("config").LOSO_3
q["downstream LOSO"] = q.imputer.map({"median-rank": ds["+ scattered (median_rank)"],
                                      "kNN within study": ds["+ scattered (knn_within_study)"],
                                      "kNN core-5": ds["+ scattered (knn_core)"],
                                      "MICE": ds["+ scattered (mice)"]})
BASELINE_LOSO = ds["baseline (IP10+age+sex)"]
q = q.sort_values("recovery rho", ascending=False)
print("Four imputable columns (MCP1, GMCSF, MIP1B, IL10); %d cells hidden of %d observed\n"
      % (len(hide), len(obs)))
print(q.to_string(index=False))
print("\nbaseline, no imputation at all: %.3f" % BASELINE_LOSO)
q.to_csv("deck_imputer_compare_v2.csv", index=False)

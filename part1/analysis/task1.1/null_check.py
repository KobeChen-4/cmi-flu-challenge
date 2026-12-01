"""Permutation null for the exhaustive search.

Shuffle the outcome within each study -- same marginals, zero real relationship --
then run the SAME complete search over all 131,071 admissible subsets. Whatever
the search reports now is by construction pure selection noise. Several seeds,
because one permutation is itself a draw.
"""
import sys, time, itertools, numpy as np
from multiprocessing import Pool
sys.argv = ["x", "1"]
exec(open("exhaustive_subsets.py").read().split("if __name__")[0])

DROP = ["cyto_IL2","cyto_IL5","cyto_IL7","cyto_IL6",
        "sero_hai_H1N1_A_California_7_2009","flow_B_cells","flow_CD4_T_cells",
        "flow_CD8_T_cells","flow_Naive_B_cells","flow_T_cells"]
ADM  = [i for i, c in enumerate(POOL) if c not in DROP]
SUBS = [list(c) for r in range(1, len(ADM)+1) for c in itertools.combinations(ADM, r)]
Y0, YT0 = Y.copy(), YT.copy()
BASE_REAL = 0.3006

def repermute(seed):
    rng = np.random.RandomState(seed)
    Yp, YTp = Y0.copy(), YT0.copy()
    for s in STUDIES:
        m = np.where(TE[s])[0]; perm = rng.permutation(m)
        Yp[m], YTp[m] = Y0[perm], YT0[perm]
    Y[:], YT[:] = Yp, YTp
    for s in STUDIES:
        r = rank1(YT[TE[s]]); r -= r.mean(); RY[s] = r/np.linalg.norm(r)
        OUT[s] = prep(~TE[s])
        for i in STUDIES:
            if i != s: INN[(s,i)] = prep(~TE[s] & ~TE[i])

def flat(cols): return float(np.mean(list(folds_for(cols).values())))

if __name__ == "__main__":
    rows = []
    import os
    for seed in [int(x) for x in os.environ.get('SEEDS','0,1').split(',')]:
        repermute(seed); t0 = time.time()
        with Pool(4) as pool: sc = np.array(pool.map(flat, SUBS, chunksize=500))
        rows.append({"seed": seed, "best_found": round(sc.max(), 4),
                     "n_above_0.3006": int((sc > BASE_REAL).sum()),
                     "pct_above": round(100*(sc > BASE_REAL).mean(), 2),
                     "median": round(float(np.median(sc)), 4)})
        print("  seed %d done %.0fs" % (seed, time.time()-t0), flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    import os
    if os.path.exists("deck_null_check.csv"):
        df = pd.concat([pd.read_csv("deck_null_check.csv"), df]).drop_duplicates("seed").sort_values("seed")
    df.to_csv("deck_null_check.csv", index=False)
    print("\nPERMUTED OUTCOME -- no real relationship exists")
    print(df.to_string(index=False))
    print("\nREAL DATA for comparison:  best_found +0.4697   n_above 3062 (2.34%)   median +0.0864")

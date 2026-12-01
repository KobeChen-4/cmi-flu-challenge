"""Full exhaustive search over the ADMISSIBLE predictors.

The pool is defined before looking at any outcome: drop the 6 block and 4
near-block columns, because filling their holes means inventing an assay a
study never ran. That leaves 15 assay columns plus age and sex = 17, so the
whole space is 2^17 - 1 = 131,071 subsets and can be enumerated completely.

Two runs, and the second is the one that matters:
  FLAT    every subset scored on all four folds -- "does anything beat baseline?"
  NESTED  the entire search repeated inside each fold's three training studies,
          its winner applied to the held-out study -- "is searching worth it?"
"""
import sys, os, time, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
sys.argv = ["x", "1"]
exec(open("exhaustive_subsets.py").read().split("if __name__")[0])

DROP = ["cyto_IL2","cyto_IL5","cyto_IL7","cyto_IL6",                       # near-block
        "sero_hai_H1N1_A_California_7_2009","flow_B_cells","flow_CD4_T_cells",
        "flow_CD8_T_cells","flow_Naive_B_cells","flow_T_cells"]            # block
ADM = [i for i, c in enumerate(POOL) if c not in DROP]
BASE = sorted([POOL.index(c) for c in ["cyto_IP10", "age", "sex"]])
SUBS = [list(c) for r in range(1, len(ADM) + 1) for c in itertools.combinations(ADM, r)]

def flat(cols):
    f = folds_for(cols); v = list(f.values())
    return (float(np.mean(v)), float(np.mean([f[s] for s in STUDIES if s != "SDY515"])),
            float(min(v)), tuple(cols))

def inner_best(a):
    s, lo, hi = a
    global ALPHA_
    T = [i for i in STUDIES if i != s]
    best = (-9.0, None, None)
    for cols in SUBS[lo:hi]:
        ix = np.ix_(cols, cols)
        for al in ALPHAS:
            ALPHA_ = al
            tot = sum(score(INN[(s,i)][0], INN[(s,i)][1][ix], INN[(s,i)][2][cols], cols, TE[i], i)
                      for i in T)
            if tot > best[0]: best = (tot, tuple(cols), al)
    return best

if __name__ == "__main__":
    MODE = os.environ.get("MODE", "flat")
    print("admissible pool: %d columns -> %d subsets (2^%d - 1)"
          % (len(ADM), len(SUBS), len(ADM)), flush=True)
    print("dropped: 6 block + 4 near-block", flush=True)
    t0 = time.time()
    if MODE == "flat":
        with Pool(4) as pool: res = pool.map(flat, SUBS, chunksize=500)
        b = flat(BASE)[0]
        res.sort(key=lambda r: -r[0])
        pd.DataFrame([{"features": " + ".join(POOL[c] for c in r[3]), "p": len(r[3]),
                       "LOSO_4": round(r[0],4), "LOSO_3": round(r[1],4),
                       "worst_fold": round(r[2],4)} for r in res[:300]]
                     ).to_csv("deck_admissible_top.csv", index=False)
        sc = np.array([r[0] for r in res])
        np.save("admissible_scores.npy", sc.astype(np.float32))
        print("\nbaseline IP10+age+sex = %+.4f" % b)
        print("beat it: %d of %d (%.2f%%) | max %+.4f | 99th pct %+.4f | median %+.4f"
              % ((sc>b).sum(), len(sc), 100*(sc>b).mean(), sc.max(),
                 np.percentile(sc,99), np.median(sc)))
        print("\nTOP 6:")
        print(pd.read_csv("deck_admissible_top.csv").head(6).to_string(index=False))
    else:
        NCH = 16
        tasks = [(s, k*len(SUBS)//NCH, (k+1)*len(SUBS)//NCH) for s in STUDIES for k in range(NCH)]
        with Pool(4) as pool: res = pool.map(inner_best, tasks)
        rows = []
        for j, s in enumerate(STUDIES):
            _, cols, al = max(res[j*NCH:(j+1)*NCH], key=lambda r: r[0]); cols = list(cols)
            globals()["ALPHA_"] = al
            mu, G, b_ = OUT[s]
            rows.append({"held_out": s, "picked": " + ".join(POOL[c] for c in cols),
                         "p": len(cols), "alpha": al,
                         "on_held_out": round(score(mu, G[np.ix_(cols,cols)], b_[cols], cols, TE[s], s), 4)})
        nested = pd.DataFrame(rows)
        fx = folds_for(BASE); nested["fixed_baseline"] = [round(fx[s],4) for s in nested.held_out]
        print(nested.to_string(index=False))
        print("\n  exhaustive search, nested   %+.4f" % nested.on_held_out.mean())
        print("  fixed baseline              %+.4f" % nested.fixed_baseline.mean())
        print("  cost of searching           %+.4f" % (nested.on_held_out.mean()-nested.fixed_baseline.mean()))
        nested.to_csv("deck_admissible_nested.csv", index=False)
    print("elapsed %.0fs" % (time.time()-t0))

# histogram of the flat scores, for the deck

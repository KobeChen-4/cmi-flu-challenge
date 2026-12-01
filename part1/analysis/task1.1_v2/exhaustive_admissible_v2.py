"""Full exhaustive search over the ADMISSIBLE predictors -- VARIANT 2
(2026-09-08): SDY515 removed from the pool.

In v1 the admissible pool was made by dropping the 6 block and 4 near-block
columns by hand. In v2 none of those ten columns survives feature_screen_v2
(each needed SDY515 to reach three studies), so the admissibility rule and the
screen coincide: DROP is empty and the pool is the whole v2 screen, 16 assay
columns plus age and sex = 18, i.e. 2^18 - 1 = 262,143 subsets.

Two runs, and the second is the one that matters:
  FLAT    every subset scored on all three folds -- "does anything beat baseline?"
  NESTED  the entire search repeated inside each fold's two training studies,
          its winner applied to the held-out study -- "is searching worth it?"
"""
import sys, os, time, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
sys.argv = ["x", "1"]
exec(open("exhaustive_subsets_v2.py").read().split("if __name__")[0])

DROP = []        # v1 dropped 10 block/near-block columns; none survives the v2 screen
ADM = [i for i, c in enumerate(POOL) if c not in DROP]
BASE = sorted([POOL.index(c) for c in ["cyto_IP10", "age", "sex"]])
SUBS = [list(c) for r in range(1, len(ADM) + 1) for c in itertools.combinations(ADM, r)]

def flat(cols):
    f = folds_for(cols); v = list(f.values())
    return (float(np.mean(v)), float(min(v)), tuple(cols))

def inner_best(a):
    s, lo, hi = a
    global ALPHA_
    T = [i for i in STUDIES if i != s]
    best = (-9.0, None, None)
    for cols in SUBS[lo:hi]:
        ix = np.ix_(cols, cols)
        for al in ALPHAS:
            ALPHA_ = al
            tot = sum(score(INN[(s,i)][0], INN[(s,i)][1][ix], INN[(s,i)][2][cols], cols, TE[i], i, INN[(s,i)][3])
                      for i in T)
            if tot > best[0]: best = (tot, tuple(cols), al)
    return best

if __name__ == "__main__":
    MODE = os.environ.get("MODE", "flat")
    SUF = "" if FILL == "median" else "_" + FILL      # output files carry the fill method
    print("fill: %s" % FILL, flush=True)
    print("admissible pool: %d columns -> %d subsets (2^%d - 1)"
          % (len(ADM), len(SUBS), len(ADM)), flush=True)
    print("dropped by hand: none (the v2 screen already removed the 10 block/near-block columns)", flush=True)
    t0 = time.time()
    if MODE == "flat":
        with Pool(4) as pool: res = pool.map(flat, SUBS, chunksize=500)
        res_unsorted = list(res)
        b = flat(BASE)[0]
        res.sort(key=lambda r: -r[0])
        pd.DataFrame([{"features": " + ".join(POOL[c] for c in r[2]), "p": len(r[2]),
                       "LOSO_3": round(r[0],4), "worst_fold": round(r[1],4)} for r in res[:300]]
                     ).to_csv("deck_admissible_top_v2%s.csv" % SUF, index=False)
        # saved in ENUMERATION order (same order as SUBS), not sorted, so a reader can
        # rebuild the subset behind every score with itertools.combinations
        sc_all = np.array([r[0] for r in res_unsorted])
        np.save("admissible_scores_v2%s.npy" % SUF, sc_all.astype(np.float32))
        sc = np.array([r[0] for r in res])
        print("\nbaseline IP10+age+sex = %+.4f" % b)
        print("beat it: %d of %d (%.2f%%) | max %+.4f | 99th pct %+.4f | median %+.4f"
              % ((sc>b).sum(), len(sc), 100*(sc>b).mean(), sc.max(),
                 np.percentile(sc,99), np.median(sc)))
        print("\nTOP 6:")
        print(pd.read_csv("deck_admissible_top_v2%s.csv" % SUF).head(6).to_string(index=False))
    else:
        NCH = 16
        tasks = [(s, k*len(SUBS)//NCH, (k+1)*len(SUBS)//NCH) for s in STUDIES for k in range(NCH)]
        with Pool(4) as pool: res = pool.map(inner_best, tasks)
        rows = []
        for j, s in enumerate(STUDIES):
            _, cols, al = max(res[j*NCH:(j+1)*NCH], key=lambda r: r[0]); cols = list(cols)
            globals()["ALPHA_"] = al
            mu, G, b_, Ms = OUT[s]
            rows.append({"held_out": s, "picked": " + ".join(POOL[c] for c in cols),
                         "p": len(cols), "alpha": al,
                         "on_held_out": round(score(mu, G[np.ix_(cols,cols)], b_[cols], cols, TE[s], s, Ms), 4)})
        nested = pd.DataFrame(rows)
        fx = folds_for(BASE); nested["fixed_baseline"] = [round(fx[s],4) for s in nested.held_out]
        print(nested.to_string(index=False))
        print("\n  exhaustive search, nested   %+.4f" % nested.on_held_out.mean())
        print("  fixed baseline              %+.4f" % nested.fixed_baseline.mean())
        print("  cost of searching           %+.4f" % (nested.on_held_out.mean()-nested.fixed_baseline.mean()))
        nested.to_csv("deck_admissible_nested_v2%s.csv" % SUF, index=False)
    print("elapsed %.0fs" % (time.time()-t0))


"""Is an exhaustive predictor search worth doing? Nest it inside the CV.

The flat search finds 2,600 subsets that beat the baseline. That number is an
order statistic over 160k noisy estimates, so it proves nothing on its own. The
honest test is to run the ENTIRE search inside each fold's three training
studies, then apply that fold's winner to the study it has never seen -- exactly
what a practitioner who trusted the search would end up shipping.

If the nested winner beats the fixed baseline, search helps. If it does not,
the baseline is not merely convenient, it is the better estimator.
"""
import sys, os, time, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
sys.argv = ["x", "1"]
exec(open("exhaustive_subsets.py").read().split("if __name__")[0])

KMAX = int(os.environ.get("KMAX", 5))
SUBS = [list(c) for r in range(1, KMAX + 1) for c in itertools.combinations(range(P), r)]
BASE = sorted([POOL.index("cyto_IP10"), POOL.index("age"), POOL.index("sex")])

def inner_best(args):
    """Best (subset, alpha) judged ONLY inside fold s's three training studies."""
    s, lo, hi = args
    global ALPHA_
    T = [i for i in STUDIES if i != s]
    best = (-9.0, None, None)
    for cols in SUBS[lo:hi]:
        ix = np.ix_(cols, cols)
        for a in ALPHAS:
            ALPHA_ = a
            tot = 0.0
            for i in T:
                mu2, G2, b2 = INN[(s, i)]
                tot += score(mu2, G2[ix], b2[cols], cols, TE[i], i)
            if tot > best[0]: best = (tot, tuple(cols), a)
    return best

if __name__ == "__main__":
    t0 = time.time()
    NCH = 16
    tasks = [(s, k * len(SUBS) // NCH, (k + 1) * len(SUBS) // NCH)
             for s in STUDIES for k in range(NCH)]
    with Pool(4) as pool:
        res = pool.map(inner_best, tasks)

    rows = []
    for j, s in enumerate(STUDIES):
        cand = max(res[j * NCH:(j + 1) * NCH], key=lambda r: r[0])
        _, cols, a = cand
        cols = list(cols)
        mu, G, b = OUT[s]
        globals()["ALPHA_"] = a
        got = score(mu, G[np.ix_(cols, cols)], b[cols], cols, TE[s], s)
        globals()["ALPHA_"] = a
        rows.append({"held_out": s, "n": int(TE[s].sum()),
                     "search_picked": " + ".join(POOL[c] for c in cols),
                     "p": len(cols), "alpha": a, "score_on_held_out": round(got, 4)})
    nested = pd.DataFrame(rows)

    fixed = folds_for(BASE)
    nested["fixed_baseline"] = [round(fixed[s], 4) for s in nested.held_out]
    print(nested.to_string(index=False))
    print("\nMEAN OVER FOUR FOLDS")
    print("  exhaustive search, nested   %+.4f" % nested.score_on_held_out.mean())
    print("  fixed baseline IP10+age+sex %+.4f" % nested.fixed_baseline.mean())
    print("  search minus baseline       %+.4f" % (nested.score_on_held_out.mean()
                                                   - nested.fixed_baseline.mean()))
    print("\nsubsets searched per fold: %d (every combination of up to %d of %d columns)"
          % (len(SUBS), KMAX, P))
    print("elapsed %.0fs" % (time.time() - t0))
    nested.to_csv("deck_nested_exhaustive.csv", index=False)

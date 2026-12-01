"""Does "good on the other three studies" transfer to the LJI-like study?

SDY180 is the training study whose age distribution matches 2025LJI (median 30.5
vs 35.5, sd 8.8 vs 8.8, 89% of its subjects inside LJI's age window). Treat it as
a stand-in for the target.

Rank all 131,071 subsets using ONLY SDY56 / SDY519 / SDY515 -- SDY180 takes no
part in the ranking -- then ask how the top of that ranking actually does on
SDY180. If subset choice carries transferable signal, the top should beat the
field. If it does not, "3,062 subsets beat the baseline" was noise, from a third
independent direction.
"""
import sys, time, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
sys.argv = ["x", "1"]
exec(open("exhaustive_subsets.py").read().split("if __name__")[0])

DROP = ["cyto_IL2","cyto_IL5","cyto_IL7","cyto_IL6",
        "sero_hai_H1N1_A_California_7_2009","flow_B_cells","flow_CD4_T_cells",
        "flow_CD8_T_cells","flow_Naive_B_cells","flow_T_cells"]
ADM  = [i for i, c in enumerate(POOL) if c not in DROP]
SUBS = [list(c) for r in range(1, len(ADM)+1) for c in itertools.combinations(ADM, r)]
BASE = sorted([POOL.index(c) for c in ["cyto_IP10","age","sex"]])
TARGET = "SDY180"
OTHERS = [s for s in STUDIES if s != TARGET]

def both(cols):
    """(rank score from the other three only, honest score on SDY180)"""
    global ALPHA_
    ix = np.ix_(cols, cols)
    best, ba = -9.0, ALPHAS[0]
    for a in ALPHAS:                      # choose alpha inside the other three too
        ALPHA_ = a
        tot = sum(score(INN[(TARGET,i)][0], INN[(TARGET,i)][1][ix], INN[(TARGET,i)][2][cols],
                        cols, TE[i], i) for i in OTHERS)
        if tot > best: best, ba = tot, a
    ALPHA_ = ba
    mu, G, b = OUT[TARGET]
    return (best/3.0, score(mu, G[ix], b[cols], cols, TE[TARGET], TARGET))

if __name__ == "__main__":
    t0 = time.time()
    with Pool(4) as pool: res = pool.map(both, SUBS, chunksize=500)
    rank_sc = np.array([r[0] for r in res]); sdy180 = np.array([r[1] for r in res])
    bi = SUBS.index(BASE)
    print("ranked on SDY56/SDY519/SDY515 only; scored on SDY180 (n=18)\n")
    print("  correlation between the two, over all %d subsets: Spearman %+.3f"
          % (len(SUBS), pd.Series(rank_sc).corr(pd.Series(sdy180), method="spearman")))
    print("\n  the whole field on SDY180: median %+.3f | 75th %+.3f | 95th %+.3f | max %+.3f"
          % (np.median(sdy180), np.percentile(sdy180,75), np.percentile(sdy180,95), sdy180.max()))
    print("\n  baseline IP10+age+sex on SDY180: %+.3f   (its rank-score percentile: %.0f)"
          % (sdy180[bi], 100*(rank_sc < rank_sc[bi]).mean()))
    order = np.argsort(-rank_sc)
    print("\n  taking the best subsets BY THE OTHER THREE STUDIES, how they do on SDY180:")
    for n in [1, 10, 100, 1000, 10000]:
        sel = order[:n]
        print("    top %-6d mean %+.3f   median %+.3f   best %+.3f"
              % (n, sdy180[sel].mean(), np.median(sdy180[sel]), sdy180[sel].max()))
    print("    all      mean %+.3f   median %+.3f" % (sdy180.mean(), np.median(sdy180)))
    pd.DataFrame({"rank_score_other_three": np.round(rank_sc,4), "sdy180": np.round(sdy180,4),
                  "features": [" + ".join(POOL[c] for c in s) for s in SUBS]}
                 ).sort_values("rank_score_other_three", ascending=False).head(200).to_csv(
                 "deck_transfer_sdy180.csv", index=False)
    print("\nelapsed %.0fs" % (time.time()-t0))

"""Is IP10 + age + sex itself over-specified? -- VARIANT 2 (2026-09-08),
SDY515 removed. In v1 age alone scored +0.305, more than the three-column
baseline, but only through the SDY515 fold; this re-asks the question on the
three remaining studies. Score every subset of the three, and then run
the same nested selection over just those seven candidates: if picking among
seven still loses to a fixed choice, the model should not be selected at all.
"""
import sys, itertools, numpy as np, pandas as pd
sys.argv = ["x", "1"]
exec(open("exhaustive_subsets_v2.py").read().split("if __name__")[0])

TRIO = ["cyto_IP10", "age", "sex"]
IDX  = {c: POOL.index(c) for c in TRIO}
CAND = [list(c) for r in (1, 2, 3) for c in itertools.combinations(TRIO, r)]

rows = []
for names in CAND:
    cols = sorted(IDX[c] for c in names)
    f = folds_for(cols)
    rows.append({"features": " + ".join(names), "p": len(names),
                 **{s: round(f[s], 3) for s in STUDIES},
                 "LOSO_3": round(float(np.mean(list(f.values()))), 4)})
o = pd.DataFrame(rows).sort_values("LOSO_3", ascending=False)
print(o.to_string(index=False))
o.to_csv("deck_small_models_v2.csv", index=False)

# nested selection over these seven only
print("\nNESTED SELECTION OVER THESE SEVEN CANDIDATES")
tot = []
for s in STUDIES:
    T = [i for i in STUDIES if i != s]
    best = (-9.0, None, None)
    for names in CAND:
        cols = sorted(IDX[c] for c in names); ix = np.ix_(cols, cols)
        for a in ALPHAS:
            globals()["ALPHA_"] = a
            v = sum(score(INN[(s, i)][0], INN[(s, i)][1][ix], INN[(s, i)][2][cols],
                          cols, TE[i], i) for i in T)
            if v > best[0]: best = (v, names, a)
    cols = sorted(IDX[c] for c in best[1])
    globals()["ALPHA_"] = best[2]
    mu, G, b = OUT[s]
    got = score(mu, G[np.ix_(cols, cols)], b[cols], cols, TE[s], s)
    tot.append(got)
    print("  %-7s picked %-28s alpha %-6s -> %+.3f" % (s, " + ".join(best[1]), best[2], got))
print("  mean %+.4f   (fixed IP10+age+sex %+.4f)"
      % (np.mean(tot), o.loc[o.features == "cyto_IP10 + age + sex", "LOSO_3"].iloc[0]))

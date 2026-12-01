import sys, itertools, numpy as np
sys.argv = ["x", "1"]
exec(open("exhaustive_subsets.py").read().split("if __name__")[0])
BASE = sorted([POOL.index(c) for c in ["cyto_IP10","age","sex"]])
Y0, YT0 = Y.copy(), YT.copy()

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

rng2 = np.random.RandomState(7)
SINGLES = [[i] for i in range(P)]
for seed in [0, 1, 2]:
    repermute(seed)
    base = float(np.mean(list(folds_for(BASE).values())))
    sing = [float(np.mean(list(folds_for(c).values()))) for c in SINGLES]
    rand5 = [float(np.mean(list(folds_for(sorted(rng2.choice(P,5,replace=False).tolist())).values())))
             for _ in range(300)]
    print("seed %d | baseline %+.3f | 27 single columns: mean %+.3f  median %+.3f | "
          "300 random 5-col subsets: mean %+.3f  median %+.3f"
          % (seed, base, np.mean(sing), np.median(sing), np.mean(rand5), np.median(rand5)))

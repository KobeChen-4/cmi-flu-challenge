"""Optional second output: the same model, on the titer scale instead of ranks.

`run.py` writes rank averages into Task3.2 and Task3.3 (values 1.00-39.75). Real
day-28 and day-365 geomeans have median 56.6 and 25.9. Spearman cannot see the
difference, which is why the public board reads 0.269 either way, but the
post-challenge evaluation announces the top three in EITHER Spearman OR

    RMSE = sqrt( mean( (log2 y - log2 yhat)^2 ) )

and on that metric the rank column hands over about 1.5 log2 units for nothing.

The fix is to average the learners' log2 predictions instead of their ranks, and
to quantile-map the Task 3.1 column onto a calibrated titer scale so its ordering
is untouched. Measured on the same folds as run.py:

    Task 3.2   Spearman 0.616 either way   RMSE 1.374 calibrated vs 2.256 as ranks
    Task 3.3   Spearman 0.676 either way   RMSE 1.117 calibrated vs 1.590 as ranks

    python3 rmse_fix.py   ->  submission_calibrated.csv
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlkit as K
import run as R          # reuse the same tables, folds and learners


def value_version(tp):
    X, y, study, subj, Xte = R.build(tp)
    big = study.value_counts()
    folds = sorted(big[big >= R.MIN_FOLD].index)
    rows = []
    for s in folds:
        held = (study == s).values
        trn = (~held) & (~subj.isin(set(subj[held])).values)
        Xa, mu = R.prep(X[trn])
        Xb, _ = R.prep(X[held], mu)
        ps = [m().fit(Xa, y[trn]).predict(Xb) for m in R.LEARNERS]
        val = np.mean(ps, axis=0)                       # mean of log2 predictions
        rnk = np.mean([K.rankdata(p) for p in ps], axis=0)
        rows.append(dict(study=s,
                         rho_value=K.spearman(val, y[held]),
                         rho_rank=K.spearman(rnk, y[held]),
                         rmse_value=np.sqrt(np.mean((val - y[held]) ** 2)),
                         rmse_rank=np.sqrt(np.mean((np.log2(rnk) - y[held]) ** 2))))
    f = pd.DataFrame(rows)
    print(f"  Spearman  value {f.rho_value.mean():.3f}  rank {f.rho_rank.mean():.3f}")
    print(f"  RMSE      value {f.rmse_value.mean():.3f}  rank {f.rmse_rank.mean():.3f}")
    Xa, mu = R.prep(X)
    Xb, _ = R.prep(Xte, mu)
    ps = [m().fit(Xa, y).predict(Xb) for m in R.LEARNERS]
    return f, pd.Series(np.mean(ps, axis=0), index=Xte.index)


print("Task 3.2")
f32, v32 = value_version("28")
print("Task 3.3")
f33, v33 = value_version("365")
f32.to_csv(os.path.join(HERE, "rmse_task3.2.csv"), index=False)
f33.to_csv(os.path.join(HERE, "rmse_task3.3.csv"), index=False)

# Task 3.1 carries a reversed ridge output, which is not on a titer scale either.
# Build the scale from the UNREVERSED three-strain model -- the same ridge on the
# same feature as run.py, just read as a titer -- then quantile-map the reversed
# ordering onto it. The ordering is preserved exactly, so Spearman is unchanged.
sub = pd.read_csv(os.path.join(HERE, "submission.csv"))
cal = np.sort(2 ** K.Ridge(10.0).fit(R.Xtr, R.y31.values).predict(R.Xte))
r = K.rankdata(sub["Task3.1"].values).astype(int) - 1
sub["Task3.1"] = cal[r]
sub["Task3.2"] = 2 ** v32.reindex(sub.participant_id).values
sub["Task3.3"] = 2 ** v33.reindex(sub.participant_id).values
assert sub.notna().all().all()
sub.to_csv(os.path.join(HERE, "submission_calibrated.csv"), index=False)

old = pd.read_csv(os.path.join(HERE, "submission.csv"))
print("\nordering preserved against submission.csv:")
for c in ["Task3.1", "Task3.2", "Task3.3"]:
    print(f"  {c}  rho {K.spearman(old[c], sub[c]):.4f}")
print("\nvalues now:")
print(sub[["Task3.1", "Task3.2", "Task3.3"]].describe().T[["min", "50%", "max"]].round(1).to_string())
print("real training medians: 3.1 20.0 | 3.2 56.6 | 3.3 25.9")
print("\nwrote submission_calibrated.csv")

import pandas as pd, numpy as np, os, sys
A = os.path.expanduser("~/mnt/Ay-lab/analysis/data_preview/")
O = os.path.expanduser("~/verify/out/")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 90)

def compare(task):
    print(f"\n#################### compare task {task}")
    ex = pd.read_csv(A+f"task{task}_features.csv", index_col=0)
    me = pd.read_csv(O+f"indep_task{task}_features.csv", index_col=0)
    me.columns = [c.replace("_||_", "_") if not c.startswith("flowfull_") else c for c in me.columns]
    print("existing:", ex.shape, " independent:", me.shape)
    # rows
    a, b = set(ex.index), set(me.index)
    print(f"rows: only in existing {len(a-b)}, only in independent {len(b-a)}, common {len(a&b)}")
    if a-b: print("  only existing:", sorted(a-b)[:10])
    if b-a: print("  only independent:", sorted(b-a)[:10])
    # columns (ignore my flowfull_ diagnostics and extra descriptor columns)
    mine_cmp = [c for c in me.columns if not c.startswith("flowfull_") and c not in ("arm_description","nonflu_reason","y_unit","y_definition","y_nrows")]
    ca, cb = set(ex.columns), set(mine_cmp)
    print(f"cols: only in existing {len(ca-cb)}, only in independent {len(cb-ca)}, common {len(ca&cb)}")
    if ca-cb: print("  only existing:", sorted(ca-cb))
    if cb-ca: print("  only independent:", sorted(cb-ca))
    common_rows = sorted(a&b); common_cols = sorted(ca&cb)
    ex2, me2 = ex.loc[common_rows, common_cols], me.loc[common_rows, common_cols]
    rows = []
    for c in common_cols:
        x, y = ex2[c], me2[c]
        if x.dtype == object or y.dtype == object or x.dtype == bool or y.dtype == bool:
            xs, ys = x.astype(str), y.astype(str)
            neq = (xs != ys)
            rows.append({"col": c, "type": "text", "n_ex": x.notna().sum(), "n_me": y.notna().sum(), "null_ex_only": int((x.isna() & y.notna()).sum()), "null_me_only": int((y.isna() & x.notna()).sum()), "n_diff": int(neq.sum()), "max_rel": np.nan})
            continue
        both = x.notna() & y.notna()
        rel = ((x - y).abs() / x.abs().clip(lower=1e-12))[both]
        rows.append({"col": c, "type": "num", "n_ex": int(x.notna().sum()), "n_me": int(y.notna().sum()), "null_ex_only": int((x.isna() & y.notna()).sum()), "null_me_only": int((y.isna() & x.notna()).sum()), "n_diff": int((rel > 1e-9).sum()), "max_rel": float(rel.max()) if both.any() else np.nan})
    r = pd.DataFrame(rows)
    bad = r[(r.n_diff > 0) | (r.null_ex_only > 0) | (r.null_me_only > 0)]
    print(f"\ncolumns identical on all common rows: {len(r) - len(bad)} / {len(r)}")
    print("columns with ANY difference:")
    print(bad.to_string() if len(bad) else "  none")
    r.to_csv(O+f"compare_task{task}.csv", index=False)
    return ex, me, bad

for t in sys.argv[1:] or ["1.1","1.2"]:
    compare(t)

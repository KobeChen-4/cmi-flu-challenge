"""Minimal numpy implementations of the learners and imputers this analysis needs.

scikit-learn and scipy cannot be installed in this environment (no package index
reachable), so every method used in 04_imputation_bench.py and 05_grid.py lives
here. Each one is the standard textbook algorithm; the point of the grid is to
compare strategies, not to squeeze the last decimal out of any single learner.
"""
import numpy as np

SEED = 0


# --------------------------------------------------------------------- metrics
def rankdata(x):
    """Average ranks, ties shared. Same convention as scipy.stats.rankdata."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(1, len(x) + 1)
    # average ties
    vals, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(vals))
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------------ preprocess
class Standardiser:
    def fit(self, X):
        self.mu = np.nanmean(X, axis=0)
        self.sd = np.nanstd(X, axis=0)
        self.sd[self.sd < 1e-12] = 1.0
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


# --------------------------------------------------------------------- linear
class Ridge:
    """Closed-form ridge. Intercept kept out of the penalty."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.s = Standardiser().fit(X)
        Z = self.s.transform(X)
        self.ym = y.mean()
        yc = y - self.ym
        p = Z.shape[1]
        self.w = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(p), Z.T @ yc)
        return self

    def predict(self, X):
        return self.s.transform(X) @ self.w + self.ym


class ElasticNet:
    """Coordinate descent on standardised features.

    l1_ratio = 1 is LASSO, 0 is ridge. Matches the glmnet objective
    (1/2n)||y-Xw||^2 + alpha*(l1_ratio*||w||_1 + (1-l1_ratio)/2*||w||_2^2).
    """

    def __init__(self, alpha=0.1, l1_ratio=0.5, n_iter=300, tol=1e-6):
        self.alpha, self.l1_ratio, self.n_iter, self.tol = alpha, l1_ratio, n_iter, tol

    def fit(self, X, y):
        self.s = Standardiser().fit(X)
        Z = self.s.transform(X)
        n, p = Z.shape
        self.ym = y.mean()
        r = y - self.ym
        w = np.zeros(p)
        zz = (Z ** 2).sum(axis=0) / n
        l1, l2 = self.alpha * self.l1_ratio, self.alpha * (1 - self.l1_ratio)
        for _ in range(self.n_iter):
            dmax = 0.0
            for j in range(p):
                wj = w[j]
                rho = Z[:, j] @ (r + Z[:, j] * wj) / n
                new = np.sign(rho) * max(abs(rho) - l1, 0.0) / (zz[j] + l2)
                if new != wj:
                    r -= Z[:, j] * (new - wj)
                    w[j] = new
                    dmax = max(dmax, abs(new - wj))
            if dmax < self.tol:
                break
        self.w = w
        return self

    def predict(self, X):
        return self.s.transform(X) @ self.w + self.ym


# ----------------------------------------------------------------------- trees
class _Tree:
    """Regression CART with squared-error splits."""

    def __init__(self, max_depth=6, min_leaf=5, max_features=None, rng=None):
        self.max_depth, self.min_leaf = max_depth, min_leaf
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(SEED)

    def fit(self, X, y):
        self.node = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        if len(y) == 0:
            return ("leaf", 0.0)
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or y.std() < 1e-12:
            return ("leaf", y.mean())
        n, p = X.shape
        cols = np.arange(p)
        if self.max_features and self.max_features < p:
            cols = self.rng.choice(p, self.max_features, replace=False)
        best = (np.inf, None, None)
        lo, hi = self.min_leaf - 1, n - self.min_leaf
        if hi <= lo:
            return ("leaf", y.mean())
        for j in cols:
            v = X[:, j]
            order = np.argsort(v, kind="mergesort")
            ys, vs = y[order], v[order]
            csum = np.cumsum(ys)
            csq = np.cumsum(ys ** 2)
            tot, totsq = csum[-1], csq[-1]
            i = np.arange(lo, hi)
            nl = i + 1.0
            nr = n - nl
            sse = (csq[i] - csum[i] ** 2 / nl) + ((totsq - csq[i]) - (tot - csum[i]) ** 2 / nr)
            # A pair of values can differ only in the last bits, in which case
            # their midpoint rounds onto one of them and the "split" puts every
            # row on one side -- that produced empty leaves (mean of nothing).
            # Require a gap wide enough that the midpoint lies strictly between.
            gap = vs[i + 1] - vs[i]
            scale = np.maximum(np.abs(vs[i]), np.abs(vs[i + 1]))
            sse = np.where(gap > 1e-9 * np.maximum(scale, 1.0), sse, np.inf)
            k = int(np.argmin(sse))
            if sse[k] < best[0]:
                thr = vs[i[k]] + (vs[i[k] + 1] - vs[i[k]]) / 2
                if vs[i[k]] < thr < vs[i[k] + 1]:
                    best = (sse[k], j, thr)
        if best[1] is None:
            return ("leaf", y.mean())
        _, j, thr = best
        m = X[:, j] <= thr
        if m.all() or not m.any():
            return ("leaf", y.mean())
        return ("split", j, thr, self._grow(X[m], y[m], depth + 1), self._grow(X[~m], y[~m], depth + 1))

    def _one(self, x, node):
        while node[0] == "split":
            node = node[3] if x[node[1]] <= node[2] else node[4]
        return node[1]

    def predict(self, X):
        return np.array([self._one(x, self.node) for x in X])


class RandomForest:
    """Bagged trees with a random feature subset per split.

    The 1st-place model in the 3rd CMI-PB challenge was a random forest on
    PCA-reduced features (Shinde et al. 2026, bioRxiv 2026.08.25.746820).
    """

    def __init__(self, n_trees=100, max_depth=6, min_leaf=5, max_features=None, seed=SEED):
        self.n_trees, self.max_depth, self.min_leaf = n_trees, max_depth, min_leaf
        self.max_features, self.seed = max_features, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, p = X.shape
        mf = self.max_features or max(1, int(np.sqrt(p)) + 1)
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, n)
            t = _Tree(self.max_depth, self.min_leaf, mf, np.random.default_rng(rng.integers(1 << 30)))
            self.trees.append(t.fit(X[idx], y[idx]))
        return self

    def predict(self, X):
        return np.mean([t.predict(X) for t in self.trees], axis=0)


class GradientBoosting:
    """Depth-limited trees fitted on residuals, shrunk by a learning rate.

    Stands in for the XGBoost pipeline that placed 3rd in the 3rd CMI-PB
    challenge (Mao, per Shinde et al. 2026).
    """

    def __init__(self, n_trees=200, lr=0.05, max_depth=3, min_leaf=5, subsample=0.8, seed=SEED):
        self.n_trees, self.lr, self.max_depth = n_trees, lr, max_depth
        self.min_leaf, self.subsample, self.seed = min_leaf, subsample, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n = len(y)
        self.base = y.mean()
        r = y - self.base
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.choice(n, max(2 * self.min_leaf, int(self.subsample * n)), replace=False)
            t = _Tree(self.max_depth, self.min_leaf, None, rng).fit(X[idx], r[idx])
            r = r - self.lr * t.predict(X)
            self.trees.append(t)
        return self

    def predict(self, X):
        out = np.full(len(X), self.base)
        for t in self.trees:
            out += self.lr * t.predict(X)
        return out


# ------------------------------------------------------------------- imputers
def soft_impute(M, rank=3, n_iter=200, tol=1e-5):
    """Matrix completion by iterative soft-thresholded SVD.

    The nuclear-norm family benchmarked in Einav & Cleary 2022 (Cell Systems
    13:561) for extrapolating antibody-virus measurements.
    """
    M = np.asarray(M, float)
    miss = np.isnan(M)
    col = np.nanmean(M, axis=0)
    col = np.where(np.isfinite(col), col, np.nanmean(M))
    X = np.where(miss, col, M)
    lam = None
    for _ in range(n_iter):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        if lam is None:
            lam = s[min(rank, len(s) - 1)] if len(s) > rank else s[-1]
        s2 = np.maximum(s - lam, 0)
        Xn = (U * s2) @ Vt
        new = np.where(miss, Xn, M)
        if np.linalg.norm(new - X) / (np.linalg.norm(X) + 1e-12) < tol:
            X = new
            break
        X = new
    return X


def iterative_impute(M, n_iter=10, alpha=1.0):
    """Round-robin conditional regression, i.e. MICE with a ridge learner.

    Chained-equation imputation is what Jolani et al. 2015 (Stat Med 34:1841)
    extend to predictors that are systematically missing in whole studies.
    """
    M = np.asarray(M, float).copy()
    miss = np.isnan(M)
    col = np.nanmean(M, axis=0)
    col = np.where(np.isfinite(col), col, 0.0)
    for j in range(M.shape[1]):
        M[miss[:, j], j] = col[j]
    for _ in range(n_iter):
        for j in range(M.shape[1]):
            if not miss[:, j].any():
                continue
            other = [k for k in range(M.shape[1]) if k != j]
            tr = ~miss[:, j]
            if tr.sum() < 5:
                continue
            m = Ridge(alpha).fit(M[np.ix_(tr, other)], M[tr, j])
            M[miss[:, j], j] = m.predict(M[np.ix_(miss[:, j], other)])
    return M


def forest_transfer(src_X, src_y, tgt_X, n_trees=200, n_feat=3, keep=5, seed=SEED):
    """Learn virus-to-virus relationships in a source study, apply to a target.

    This is the Einav & Ma 2023 scheme (Cell Rep Methods 3:100540): many small
    trees are grown on random subsets of the overlapping viruses, each is scored
    by held-out error inside the source dataset, and the best few are averaged to
    predict the virus-of-interest in the target dataset.

    src_X : source-study titers for the overlapping strains (n_src x p)
    src_y : source-study titers for the strain to predict (n_src,)
    tgt_X : target-study titers for the same overlapping strains (n_tgt x p)
    """
    rng = np.random.default_rng(seed)
    n, p = src_X.shape
    cand = []
    for _ in range(n_trees):
        cols = rng.choice(p, min(n_feat, p), replace=False)
        tr = rng.random(n) < 0.7
        if tr.sum() < 5 or (~tr).sum() < 3:
            continue
        t = _Tree(max_depth=3, min_leaf=3, max_features=None, rng=rng)
        t.fit(src_X[np.ix_(tr, cols)], src_y[tr])
        err = np.sqrt(np.mean((t.predict(src_X[np.ix_(~tr, cols)]) - src_y[~tr]) ** 2))
        cand.append((err, cols, t))
    if not cand:
        return np.full(len(tgt_X), np.nanmean(src_y))
    cand.sort(key=lambda c: c[0])
    best = cand[:keep]
    preds = np.array([t.predict(tgt_X[:, cols]) for _, cols, t in best])
    return preds.mean(axis=0)

"""Statistics: variability budget, coordination test, route-entropy test, pseudo-reaction nulls."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm, rankdata
from scipy.stats import t as tdist

from infoflow.utils import bh_adjust

EPS = 1e-6


def to_linear(X):
    """log2(x + 1) -> x"""
    return np.maximum(np.exp2(X) - 1.0, 0.0)


def rho(comp, X, and_rule="min"):
    return np.log2(comp.activity(to_linear(X), and_rule) + 1.0)


def remove_covariates(X, d, Z):
    """X genes x samples. Covariate effects estimated jointly with disease and removed; group means stay."""
    if Z is None or Z.shape[1] == 0:
        return X
    D = np.column_stack([np.ones(len(d)), d, Z])
    B, *_ = np.linalg.lstsq(D, X.T, rcond=None)
    return X - (Z @ B[2:]).T


def clean_covariates(Z):
    """Median imputation, z-scores, constant or collinear columns dropped."""
    if Z is None:
        return None
    Z = np.array(Z, float)
    keep = []
    for j in range(Z.shape[1]):
        z = Z[:, j]
        if np.isfinite(z).mean() < 0.8:
            continue
        z = np.where(np.isfinite(z), z, np.nanmedian(z))
        if z.std() < 1e-9:
            continue
        z = (z - z.mean()) / z.std()
        if keep:
            Q = np.column_stack([np.ones(len(z))] + keep)
            r = z - Q @ np.linalg.lstsq(Q, z, rcond=None)[0]
            if r.std() < 0.05:
                continue
        keep.append(z)
    return np.column_stack(keep) if keep else None


# ------------------------------------------------------------------ pseudo-reactions
def pseudo_maps(mean, sd, rule_genes, pool, rules_idx, n_maps, rng, k=40):
    """For each map, every rule gene is replaced by a random gene of `pool` matched on mean and SD, no gene
    used twice within a map (a repeat inside one rule would create perfect correlation).
    rule_genes, pool: row indices into the all-gene matrix. Returns n_maps x len(rule_genes)."""
    f = np.column_stack([rankdata(mean) / len(mean), rankdata(sd) / len(sd)])
    k = min(k, len(pool))
    _, nn = cKDTree(f[pool]).query(f[rule_genes], k=k)
    nn = nn.reshape(len(rule_genes), k)
    out = np.empty((n_maps, len(rule_genes)), int)
    for b in range(n_maps):
        used = set()
        for i in rng.permutation(len(rule_genes)):
            c = nn[i, rng.permutation(k)]
            j = next((x for x in c if x not in used), None)
            if j is None:
                j = next((x for x in rng.permutation(len(pool)) if x not in used), c[0])
            used.add(j)
            out[b, i] = pool[j]
    return out


# ------------------------------------------------------------------ budget
def _var(R):
    return R.var(axis=1, ddof=1)


def _cov(A, B):
    return ((A - A.mean(1, keepdims=True)) * (B - B.mean(1, keepdims=True))).sum(1) / (A.shape[1] - 1)


def budget(comp, X, rng, n_dec=20, X2=None, and_rule="min"):
    """V_R, V_dec, V_G of one group. With X2 (the same samples measured on a disjoint half of the
    nuclei or reads) variances are covariances between halves, so independent sampling noise drops out."""
    G, n = X.shape
    f = (lambda A, B: _cov(A, B)) if X2 is not None else (lambda A, B: _var(A))
    R = rho(comp, X, and_rule)
    R2 = rho(comp, X2, and_rule) if X2 is not None else None
    VR = f(R, R2)
    s2 = f(X, X2) if X2 is not None else _var(X)
    dec = np.zeros(len(VR))
    for _ in range(n_dec):
        idx = np.argsort(rng.random((G, n)), axis=1)
        A = rho(comp, np.take_along_axis(X, idx, 1), and_rule)
        B = rho(comp, np.take_along_axis(X2, idx, 1), and_rule) if X2 is not None else None
        dec += f(A, B)
    m = comp.values(to_linear(X), and_rule).mean(1)
    out = {"VR": VR, "Vdec": dec / n_dec, "VG": comp.leaf_variance(m, np.maximum(s2, 0))}
    if X2 is not None:
        tot = 0.5 * (_var(R) + _var(R2))
        out["reliability"] = VR / np.maximum(tot, EPS)
    return out


def terms(b):
    l = {k: np.log2(np.maximum(b[k], EPS)) for k in ("VR", "Vdec", "VG")}
    return {"total": l["VR"], "source": l["VG"], "redundancy": l["Vdec"] - l["VG"], "coordination": l["VR"] - l["Vdec"]}


def budget_shift(comp, X, d, rng, n_dec=20, n_boot=200, X2=None, and_rule="min"):
    """Disease minus control for every term; bootstrap SE over individuals."""
    g1, g0 = np.where(d == 1)[0], np.where(d == 0)[0]

    def one(i1, i0, nd):
        a = budget(comp, X[:, i1], rng, nd, None if X2 is None else X2[:, i1], and_rule)
        b = budget(comp, X[:, i0], rng, nd, None if X2 is None else X2[:, i0], and_rule)
        return a, b

    a, b = one(g1, g0, n_dec)
    ta, tb = terms(a), terms(b)
    obs = {k: ta[k] - tb[k] for k in ta}
    bs = {k: [] for k in obs}
    for _ in range(n_boot):
        x, y = one(rng.choice(g1, len(g1)), rng.choice(g0, len(g0)), 4)
        tx, ty = terms(x), terms(y)
        for k in obs:
            bs[k].append(tx[k] - ty[k])
    se = {k: (np.std(v, axis=0, ddof=1) if n_boot > 1 else np.full(len(obs[k]), np.nan)) for k, v in bs.items()}
    return {"obs": obs, "se": se, "dis": ta, "ctl": tb, "raw_dis": a, "raw_ctl": b, "boot": bs}


# ------------------------------------------------------------------ coordination test
def _equalize(X, i1, i0):
    """Give both groups the pooled mean and SD of every gene: only the dependence between genes can differ."""
    m1, m0 = X[:, i1].mean(1, keepdims=True), X[:, i0].mean(1, keepdims=True)
    s1, s0 = X[:, i1].std(1, ddof=1, keepdims=True), X[:, i0].std(1, ddof=1, keepdims=True)
    n1, n0 = len(i1), len(i0)
    m = (n1 * m1 + n0 * m0) / (n1 + n0)
    s = np.sqrt(((n1 - 1) * s1**2 + (n0 - 1) * s0**2) / (n1 + n0 - 2))
    return ((X[:, i1] - m1) / np.maximum(s1, EPS)) * s + m, ((X[:, i0] - m0) / np.maximum(s0, EPS)) * s + m


def _coord_stat(comp, X, i1, i0, and_rule="min"):
    A, B = _equalize(X, i1, i0)
    return np.log2(np.maximum(_var(rho(comp, A, and_rule)), EPS)) - np.log2(np.maximum(_var(rho(comp, B, and_rule)), EPS))


def coordination_test(comp, X, d, rng, n_perm=1000, ok=None, and_rule="min"):
    """H0: the dependence between the genes of a rule is the same in both groups. Gene means and variances are
    equalized first, so a change of either cannot produce a signal. Labels are permuted after each gene is
    standardized within its group."""
    i1, i0 = np.where(d == 1)[0], np.where(d == 0)[0]
    A, B = _equalize(X, i1, i0)
    Y = np.empty_like(X)
    Y[:, i1], Y[:, i0] = A, B
    obs = _coord_stat(comp, Y, i1, i0, and_rule)
    ok = np.ones(len(obs), bool) if ok is None else ok
    s1, s2, cnt, med = np.zeros(len(obs)), np.zeros(len(obs)), np.zeros(len(obs)), []
    for _ in range(n_perm):
        p = rng.permutation(X.shape[1])
        x = _coord_stat(comp, Y, p[: len(i1)], p[len(i1) :], and_rule)
        s1 += x
        s2 += x * x
        cnt += np.abs(x) >= np.abs(obs)
        med.append(np.median(x[ok]))
    mu, sd = s1 / n_perm, np.sqrt(np.maximum(s2 / n_perm - (s1 / n_perm) ** 2, 1e-12))
    med = np.array(med)
    m = float(np.median(obs[ok])) if ok.any() else np.nan
    p = 2 * norm.sf(np.abs(obs - mu) / sd)
    return {
        "dK": obs - mu,
        "z": (obs - mu) / sd,
        "p": p,
        "p_perm": (cnt + 1) / (n_perm + 1),
        "q": _bh(p, ok),
        "median": m - float(med.mean()),
        "p_median": float((np.sum(np.abs(med - med.mean()) >= abs(m - med.mean())) + 1) / (n_perm + 1)),
    }


def _bh(p, ok):
    q = np.full(len(p), np.nan)
    if ok.any():
        q[ok] = bh_adjust(p[ok])
    return q


# ------------------------------------------------------------------ route entropy
def ols_group(Y, d, Z=None):
    """Y features x samples ~ disease + covariates -> (beta, t, p)."""
    n = len(d)
    C = np.ones((n, 1)) if Z is None else np.column_stack([np.ones(n), Z])
    Q, _ = np.linalg.qr(C)
    dr = d - Q @ (Q.T @ d)
    Yr = Y - (Y @ Q) @ Q.T
    sxx = dr @ dr
    b = Yr @ dr / sxx
    dof = n - C.shape[1] - 1
    s2 = np.maximum((Yr**2).sum(1) - b**2 * sxx, 0) / dof
    t = b / np.sqrt(np.maximum(s2 / sxx, 1e-300))
    return b, t, 2 * tdist.sf(np.abs(t), dof), Yr, dr, dof


def group_test(Y, d, Z, rng, n_perm=1000, ok=None):
    b, t, p, Yr, dr, dof = ols_group(Y, d, Z)
    ok = np.ones(len(b), bool) if ok is None else ok
    out = {
        "beta": b,
        "t": t,
        "p": p,
        "q": _bh(p, ok),
        "median_t": float(np.median(t[ok])) if ok.any() else np.nan,
        "median_beta": float(np.median(b[ok])) if ok.any() else np.nan,
    }
    if ok.any() and n_perm:
        Yo = Yr[ok]
        ss = (Yo**2).sum(1)
        cnt = 0
        for _ in range(n_perm):
            x = rng.permutation(dr)
            bb = Yo @ x / (x @ x)
            tt = bb / np.sqrt(np.maximum(np.maximum(ss - bb**2 * (x @ x), 0) / dof / (x @ x), 1e-300))
            cnt += abs(np.median(tt)) >= abs(out["median_t"])
        out["p_median"] = (cnt + 1) / (n_perm + 1)
    return out


def int_rows(Y):
    return norm.ppf((rankdata(Y, axis=1) - 0.5) / Y.shape[1])


def two_sided_rank(x, null):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not len(null) or not np.isfinite(x):
        return np.nan
    lo, hi = (np.sum(null <= x) + 1) / (len(null) + 1), (np.sum(null >= x) + 1) / (len(null) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def thin(counts, lib, target, rng):
    """Binomial thinning of count profiles (genes x samples) to a common library size: after it, sampling noise
    has the same size in every sample. Samples below the target keep their counts."""
    p = np.minimum(target / np.maximum(lib, 1), 1.0)
    return rng.binomial(np.maximum(np.rint(counts), 0).astype(np.int64), p[None, :]), np.minimum(lib, target)

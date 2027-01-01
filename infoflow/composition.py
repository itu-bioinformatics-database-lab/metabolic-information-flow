"""Tissue-composition scores and composition-adjusted shift estimates.

Stromal and immune scores are single-sample gene-set enrichment scores
(ssGSEA; Barbie et al., 2009; weight exponent 0.25, as in ESTIMATE) of the
ESTIMATE signatures. Their sum is the ESTIMATE score: higher values mean more
stromal and immune admixture, i.e., lower tumor purity.

For brain tissue the relevant composition axis is the balance of neurons and
glia, so neurodegeneration cohorts are scored with canonical marker genes of
neurons, astrocytes, microglia and oligodendrocytes instead.
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


def ssgsea(X, gene_set, alpha=0.25):
    """X: samples x genes (DataFrame). Returns a Series of enrichment scores."""
    genes = np.asarray(X.columns)
    hit = np.isin(genes, list(gene_set))
    n_hit = int(hit.sum())
    if n_hit < 10:
        return pd.Series(np.nan, index=X.index)
    vals = X.values.astype(float)
    out = np.empty(len(X))
    N = vals.shape[1]
    for i in range(len(X)):
        r = rankdata(np.nan_to_num(vals[i], nan=np.nanmin(vals[i]) if np.isfinite(vals[i]).any() else 0.0))
        order = np.argsort(-r, kind="mergesort")
        h = hit[order]
        w = np.where(h, r[order] ** alpha, 0.0)
        p_hit = np.cumsum(w) / w.sum()
        p_miss = np.cumsum(~h) / (N - n_hit)
        out[i] = np.sum(p_hit - p_miss)
    return pd.Series(out, index=X.index)


BRAIN_MARKERS = {
    "neuron": [
        "SNAP25",
        "SYT1",
        "STMN2",
        "GAP43",
        "RBFOX3",
        "SYN1",
        "GABRA1",
        "VSNL1",
        "NRGN",
        "CALY",
        "ENO2",
        "SLC17A7",
        "GAD1",
        "GAD2",
        "NEFL",
    ],
    "astrocyte": ["GFAP", "AQP4", "ALDH1L1", "SLC1A2", "SLC1A3", "GJA1", "SOX9", "ALDOC", "GLUL", "FGFR3", "NDRG2", "SLC4A4"],
    "microglia": ["CX3CR1", "P2RY12", "TMEM119", "CSF1R", "C1QA", "C1QB", "C1QC", "AIF1", "ITGAM", "TYROBP", "CD68", "HEXB"],
    "oligodendrocyte": ["MBP", "PLP1", "MOG", "MAG", "MOBP", "CLDN11", "OLIG2", "CNP", "ERMN", "OPALIN", "ST18", "ENPP6"],
}


def estimate_scores(Xsym, sets):
    st = ssgsea(Xsym, set(sets["stromal"]))
    im = ssgsea(Xsym, set(sets["immune"]))
    return pd.DataFrame({"stromal": st, "immune": im, "estimate": st + im})


def composition_scores(Xsym, sets, regime):
    """(scores, covariate columns, axis column). For tumours the axis is the ESTIMATE
    score (admixture); for brain it is the neuronal score."""
    if regime == "Cancer":
        if sets is None:
            return None, [], None
        return estimate_scores(Xsym, sets), ["stromal", "immune"], "estimate"
    sc = pd.DataFrame({k: ssgsea(Xsym, set(v)) for k, v in BRAIN_MARKERS.items()})
    return sc, list(BRAIN_MARKERS), "neuron"


def _ols_t(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = res @ res / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return beta, np.full(len(beta), np.nan)
    return beta, beta / np.sqrt(np.clip(np.diag(cov), 1e-300, None))


def adjusted_shifts(CI, healthy, comp, covariates):
    """Per pathway: disease effect on rank-transformed per-sample CI, without and with
    the composition scores as covariates. Effects are mean-rank differences scaled
    to [-1, 1] (comparable to a rank-biserial correlation)."""
    from scipy.stats import t as tdist

    n = CI.shape[0]
    dis = (~healthy).astype(float)
    Z = comp[covariates].values
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    X0 = np.column_stack([np.ones(n), dis])
    X1 = np.column_stack([np.ones(n), dis, Z])
    rows = []
    for k in range(CI.shape[1]):
        y = CI[:, k]
        ok = np.isfinite(y) & np.isfinite(Z).all(1)
        if ok.sum() < 10 or dis[ok].sum() < 3 or (1 - dis[ok]).sum() < 3:
            rows.append((np.nan, np.nan, np.nan, np.nan))
            continue
        yr = rankdata(y[ok]) / ok.sum()
        b0, _ = _ols_t(yr, X0[ok])
        b1, t1 = _ols_t(yr, X1[ok])
        p1 = 2 * tdist.sf(abs(t1[1]), max(ok.sum() - X1.shape[1], 1))
        rows.append((2 * b0[1], 2 * b1[1], t1[1], p1))
    return pd.DataFrame(rows, columns=["effect_unadjusted", "effect_adjusted", "t_adjusted", "p_adjusted"])


def within_disease_assoc(CI, healthy, comp, axis):
    """Spearman correlation, across disease samples, between per-sample CI and the
    composition axis (ESTIMATE score: negative = CI higher in purer tumours)."""
    d = ~healthy
    e = comp[axis].values[d]
    out = []
    for k in range(CI.shape[1]):
        y = CI[d, k]
        ok = np.isfinite(y) & np.isfinite(e)
        out.append(spearmanr(y[ok], e[ok]).correlation if ok.sum() >= 10 and np.std(y[ok]) > 0 else np.nan)
    return np.array(out)


def purity_strata_shift(CI, healthy, comp):
    """Mean CI of disease samples in the purest and least pure ESTIMATE tertile minus
    the control mean, per pathway."""
    d = np.where(~healthy)[0]
    e = comp["estimate"].values[d]
    if len(d) < 15 or not np.isfinite(e).all():
        return None
    lo, hi = np.nanpercentile(e, [100 / 3, 200 / 3])
    pure, impure = d[e <= lo], d[e >= hi]
    ctrl = np.where(healthy)[0]
    mc = np.nanmean(CI[ctrl], axis=0)
    return pd.DataFrame({"dCI_high_purity": np.nanmean(CI[pure], axis=0) - mc, "dCI_low_purity": np.nanmean(CI[impure], axis=0) - mc})

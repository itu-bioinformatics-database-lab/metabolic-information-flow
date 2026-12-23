"""Module A: pathway entropy (CR) and canalization (CI).

Reference implementation (variant V0):
  * per SAMPLE, across the features of a pathway:
      H_T(s) = Shannon entropy (nats) of a 20-bin histogram of the pathway's
               gene values in sample s; H_R(s) likewise for its reactions;
      CR(s)  = H_R(s) / (H_T(s) + 1e-9)
      CI(s)  = 1 - var_R(s) / (var_T(s) + 1e-9)   (variance across features)
  * dCR = mean_disease(CR) - mean_control(CR); same for CI
  * Welch t-test across samples; Benjamini-Hochberg within cohort
  * pathways need >=1 measured gene, >=1 reaction and >=1 measured metabolite.
Variants V1-V6 change one choice at a time; sample-label and gene-label
permutations provide the null distributions.
"""

import numpy as np
import pandas as pd
from scipy.stats import entropy as sp_entropy
from scipy.stats import mannwhitneyu, ttest_ind

from .recon import compute_ras
from .utils import bh_adjust

VARIANTS = {
    "V0_original": dict(mode="original", rule="minsum", require_metab=True, harmonize=False),
    "V1_rule_meanmax": dict(mode="original", rule="meanmax", require_metab=True, harmonize=False),
    "V2_rule_geomeanmean": dict(mode="original", rule="geomeanmean", require_metab=True, harmonize=False),
    "V3_gene_level_gpr": dict(mode="gene_level", rule="minsum", require_metab=True, harmonize=False),
    "V4_no_metabolite_requirement": dict(mode="original", rule="minsum", require_metab=False, harmonize=False),
    "V5_log_harmonized": dict(mode="original", rule="minsum", require_metab=True, harmonize=True),
    "V6_min3_genes_reactions": dict(mode="original", rule="minsum", require_metab=True, harmonize=False, min_features=3),
}


def calc_shannon_rows(X, bins):
    """Shannon entropy (nats) of a 20-bin histogram, row-wise."""
    out = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        s = X[i]
        s = s[~np.isnan(s)]
        if len(s) < 2:
            out[i] = 0.0
            continue
        counts, _ = np.histogram(s, bins=bins, density=True)
        c = counts[counts > 0]
        out[i] = sp_entropy(c) if len(c) else 0.0
    return out


def row_var(X):
    n = np.sum(~np.isnan(X), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.nanvar(X, axis=1, ddof=1)
    v[n < 2] = np.nan
    return v


def build_pathways(recon, t_cols, m_cols, ras, mode, require_metab, min_features=1):
    """List of (pathway, rxn column indices, gene columns, metabolite columns)."""
    t_set, m_set = set(t_cols), set(m_cols)
    t_pos = {c: i for i, c in enumerate(t_cols)}
    out = []
    valid = None
    if mode == "gene_level":
        valid = ~np.all(np.isnan(ras), axis=0)
    for pw, rxns in recon.pathway_rxns.items():
        ridx = [recon.rxn_index[r] for r in rxns]
        if valid is not None:
            ridx = [j for j in ridx if valid[j]]
        genes, mets = set(), set()
        for j in ridx:
            rid = recon.rxn_ids[j]
            for gid in recon.rxn_genes[rid]:
                key = gid if mode == "original" else recon.gene_key(gid)
                if key in t_set:
                    genes.add(key)
            for mid in recon.rxn_mets[rid]:
                if mid in m_set:
                    mets.add(mid)
        if not genes or not ridx or (require_metab and not mets):
            continue
        if len(genes) < min_features or len(ridx) < min_features:
            continue
        out.append((pw, ridx, sorted(t_pos[g] for g in genes), sorted(mets)))
    return out


def per_sample_stats(Tvals, ras, pathways, bins):
    """Return dict of (n_samples x n_pathways) arrays: HT, HR, CR, varT, varR, CI."""
    n, P = Tvals.shape[0], len(pathways)
    res = {k: np.zeros((n, P)) for k in ("HT", "HR", "CR", "varT", "varR", "CI")}
    for k, (_, ridx, gidx, _) in enumerate(pathways):
        XT = Tvals[:, gidx]
        XR = ras[:, ridx]
        HT = calc_shannon_rows(XT, bins)
        HR = calc_shannon_rows(XR, bins)
        vT, vR = row_var(XT), row_var(XR)
        res["HT"][:, k], res["HR"][:, k] = HT, HR
        res["CR"][:, k] = HR / (HT + 1e-9)
        res["varT"][:, k], res["varR"][:, k] = vT, vR
        with np.errstate(invalid="ignore", divide="ignore"):
            res["CI"][:, k] = 1 - (vR / (vT + 1e-9))
    return res


def welch_p(a, b):
    """Welch t-test p-value (1.0 if undefined)."""
    if len(a) < 2 or len(b) < 2:
        return 1.0
    _, p = ttest_ind(a, b, equal_var=False)
    return 1.0 if p is None or np.isnan(p) else float(p)


def mwu_p(a, b):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    try:
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        return np.nan


def perm_p_matrix(X, sick, n_perm, rng):
    """Two-sided permutation p-values for the difference in (nan)means,
    for every column of X, by shuffling disease/control labels."""
    n = X.shape[0]
    W = (~np.isnan(X)).astype(float)
    Xf = np.nan_to_num(X)
    obs = _mean_diff(Xf, W, sick[None, :].astype(float))[0]
    exceed = np.zeros(X.shape[1])
    done = 0
    while done < n_perm:
        b = min(2000, n_perm - done)
        L = np.zeros((b, n))
        for i in range(b):
            L[i] = rng.permutation(sick)
        d = _mean_diff(Xf, W, L)
        exceed += np.sum(np.abs(d) >= np.abs(obs)[None, :] - 1e-12, axis=0)
        done += b
    return (exceed + 1) / (n_perm + 1)


def _mean_diff(Xf, W, L):
    with np.errstate(invalid="ignore", divide="ignore"):
        ms = (L @ Xf) / (L @ W)
        mc = ((1 - L) @ Xf) / ((1 - L) @ W)
    return ms - mc


def run_variant(prep, variant, cfg, rng, T_override=None, with_perm=True):
    """Compute the pathway table of one cohort under one variant."""
    spec = VARIANTS[variant]
    recon = prep.recon
    if spec["mode"] == "original":
        T = prep.Tid if T_override is None else T_override
        if spec["harmonize"] and prep.linear_scale:
            T = np.log2(T.clip(lower=0) + 1)
        leaves = {c: T[c].values.astype(float) for c in T.columns}
    else:
        T = prep.Tsym if T_override is None else T_override
        leaves = {c: T[c].values.astype(float) for c in T.columns}
    n = T.shape[0]
    ras = compute_ras(recon, n, leaves, mode=spec["mode"], rule=spec["rule"])
    pws = build_pathways(
        recon, list(T.columns), list(prep.M.columns), ras, spec["mode"], spec["require_metab"], spec.get("min_features", 1)
    )
    stats = per_sample_stats(T.values.astype(float), ras, pws, cfg["entropy_bins"])
    sick = ~prep.healthy
    rows = []
    for k, (pw, ridx, gidx, mets) in enumerate(pws):
        r = {
            "Cohort": prep.key,
            "Regime": prep.regime,
            "Variant": variant,
            "Pathway": pw,
            "n_genes": len(gidx),
            "n_reactions": len(ridx),
            "n_metabolites": len(mets),
            "n_reactions_zero_RAS": int(np.sum(np.all(np.nan_to_num(ras[:, ridx]) == 0, axis=0))),
            "frac_samples_HT_zero": float(np.mean(stats["HT"][:, k] == 0)),
        }
        for m in ("CR", "CI", "HT", "HR", "varT", "varR"):
            x = stats[m][:, k]
            r[f"mean_{m}_sick"] = float(np.nanmean(x[sick])) if sick.any() else np.nan
            r[f"mean_{m}_ctrl"] = float(np.nanmean(x[~sick])) if (~sick).any() else np.nan
            r[f"d{m}"] = r[f"mean_{m}_sick"] - r[f"mean_{m}_ctrl"]
        for m in ("CR", "CI"):
            x = stats[m][:, k]
            r[f"p_{m}_welch"] = welch_p(x[sick], x[~sick])
            r[f"p_{m}_mwu"] = mwu_p(x[sick], x[~sick])
        rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        return df, stats, pws
    if with_perm and cfg["n_perm_sample_labels"] > 0:
        for m in ("CR", "CI"):
            df[f"p_{m}_perm"] = perm_p_matrix(stats[m], sick, cfg["n_perm_sample_labels"], rng)
    for m in ("CR", "CI"):
        for t in ("welch", "mwu", "perm"):
            col = f"p_{m}_{t}"
            if col in df:
                df[f"q_{m}_{t}"] = bh_adjust(df[col].values)
    df = df.rename(columns={"dCR": "dCR", "dCI": "dCI"})
    return df, stats, pws


def gene_label_permutation(prep, cfg, seed, n_perm):
    """Shuffle expression profiles among measured genes (breaks the gene <-> GPR
    correspondence, keeps the expression distribution), recompute V0 shifts.
    Returns DataFrame (perm, Pathway, dCR, dCI)."""
    rng = np.random.default_rng(seed)
    out = []
    T = prep.Tid
    for b in range(n_perm):
        perm = rng.permutation(T.shape[1])
        Tp = pd.DataFrame(T.values[:, perm], index=T.index, columns=T.columns)
        df, _, _ = run_variant(prep, "V0_original", cfg, rng, T_override=Tp, with_perm=False)
        if not df.empty:
            out.append(df[["Pathway", "dCR", "dCI"]].assign(perm=b))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["Pathway", "dCR", "dCI", "perm"])

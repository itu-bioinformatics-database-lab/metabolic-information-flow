"""Label-blind conditioning of an expression matrix before the canalization analysis.

Problem: variation between individuals mixes the biology of interest with factors that move thousands of genes at once
(RNA quality, tissue composition, batch). They hide changes of single reactions and create co-variation between unrelated genes.

Algorithm (genes x samples, log2):
  1. known covariates are regressed out, group means stay;
  2. single values further than 4 robust SD from their gene's group median are pulled in to that limit;
  3. hidden factors: loadings are the leading components of the genes OUTSIDE the metabolic network after centring each
     group, so that no metabolic gene and no disease difference takes part in defining them. Each sample's factor scores are
     then read off its uncentred profile, which keeps a difference of the factor between groups visible, and the factors enter
     a joint regression with the disease label. (Scores taken from the centred profile would leave that difference in the
     data while shrinking the residuals: 28% false positives at the 5% level in our simulations.) A disease effect that runs
     along a factor through the whole transcriptome is removed too, which is the conservative choice;
  4. the number of factors k is chosen without looking at the disease label or at any metabolic gene: it maximizes how well
     correlation separates pairs from the same stable protein machine (ribosome, proteasome, spliceosome, ...) from pairs of
     different machines, on half of the machines. The other half is only used to report the gain.
"""

import re

import numpy as np
from scipy.stats import rankdata

GRID = (0, 1, 2, 3, 5, 8, 12, 16, 20, 30, 40)
MACHINES = {
    "ribosome_large": r"RPL\d+[AXL]?\d*$|RPLP\d$",
    "ribosome_small": r"RPS\d+[AXY]?\d*$|RPSA$",
    "mitoribosome_large": r"MRPL\d+$",
    "mitoribosome_small": r"MRPS\d+[A-C]?$",
    "proteasome_core": r"PSM[AB]\d+$",
    "proteasome_cap": r"PSM[CD]\d+$",
    "chaperonin": r"CCT\d[AB]?$|TCP1$",
    "MCM": r"MCM[2-7]$",
    "eIF3": r"EIF3[A-M]$",
    "Pol_II": r"POLR2[A-L]$",
    "exosome": r"EXOSC\d+$",
    "spliceosome_Sm": r"SNRP[A-G]\d?$|SNRPD\d$",
    "LSm": r"LSM\d+$",
    "COP9": r"COPS\d[AB]?$|GPS1$",
    "mediator": r"MED\d+$",
    "nucleoporins": r"NUP\d+$",
    "APC": r"ANAPC\d+$|CDC(16|23|26|27)$",
    "TFIID": r"TAF\d+$",
    "cohesin_condensin": r"SMC\d[AB]?$|NCAP[DGH]\d?$|RAD21$|STAG\d$",
    "prefoldin": r"PFDN\d$|VBP1$",
    "coatomer": r"COP[ABEGZ]\d?$|ARCN1$",
    "septins": r"SEPTIN\d+$",
    "ER_membrane": r"EMC\d+$",
    "Arp23": r"ARPC\d[A-C]?$|ACTR[23]$",
    "exocyst": r"EXOC\d$",
    "HOPS_VPS": r"VPS\d+[A-C]?$",
    "collagens": r"COL\dA\d$",
    "histone_acetyl": r"ING\d$|KAT\d[AB]$",
    "MHC_II": r"HLA-D[PQR][AB]\d$|CD74$",
    "complement_C1": r"C1Q[A-C]$|C1[RS]$",
}


def machines(genes, exclude, expressed):
    m = {}
    for n, p in MACHINES.items():
        ix = [i for i, g in enumerate(genes) if expressed[i] and g not in exclude and re.match(p, g)]
        if len(ix) >= 4:
            m[n] = np.array(ix)
    return m


def recovery(X, mods, names):
    """Mean over machines of the AUC: pairs within the machine against pairs with other machines."""
    use = np.concatenate([mods[n] for n in mods]) if mods else np.zeros(0, int)
    if len(names) == 0 or len(mods) < 3:
        return np.nan
    lab = np.concatenate([[n] * len(mods[n]) for n in mods])
    U = X[use] - X[use].mean(1, keepdims=True)
    U /= np.maximum(np.sqrt((U**2).sum(1, keepdims=True)), 1e-12)
    C = U @ U.T
    out = []
    for n in names:
        a = lab == n
        w = C[np.ix_(a, a)][np.triu_indices(a.sum(), 1)]
        b = C[np.ix_(a, ~a)].ravel()
        r = rankdata(np.r_[w, b])[: len(w)].sum()
        out.append((r - len(w) * (len(w) + 1) / 2) / (len(w) * len(b)))
    return float(np.mean(out))


def _centre(X, d):
    Y = X.copy()
    for g in np.unique(d):
        Y[:, d == g] -= Y[:, d == g].mean(1, keepdims=True)
    return Y


def condition(X, d, genes, metabolic, seed=0, grid=GRID):
    """X: genes x samples with known covariates already removed; d: group labels, used only to keep group means apart.
    Returns the conditioned matrix, the factors (samples x k) and a report."""
    n = X.shape[1]
    X = X.copy()
    for g in np.unique(d):
        k = d == g
        md = np.median(X[:, k], 1, keepdims=True)
        s = 1.4826 * np.median(np.abs(X[:, k] - md), 1, keepdims=True)
        s = np.where(s > 1e-6, s, np.inf)
        X[:, k] = np.clip(X[:, k], md - 4 * s, md + 4 * s)
    E = _centre(X, d)
    sd = E.std(1)
    expressed = (X.mean(1) > np.percentile(X.mean(1), 30)) & (sd > 1e-6)
    out = np.array([i for i, g in enumerate(genes) if g not in metabolic and expressed[i]])
    mods = machines(genes, metabolic, expressed)
    names = sorted(mods)
    rng = np.random.default_rng([seed, 11])
    names = [names[i] for i in rng.permutation(len(names))]
    pick, test = names[::2], names[1::2]
    rep = {"n_machines": len(names), "k": 0}
    if len(out) < 50:
        return X, np.zeros((n, 0)), rep
    base = np.setdiff1d(out, np.concatenate([mods[m] for m in test]) if test else [])  # machines kept for the report do not define factors
    S = E[base] / sd[base][:, None]
    w, V = np.linalg.eigh(S.T @ S)
    V = V[:, ::-1]
    ks = [k for k in grid if k <= max(0, n // 5)]
    score = {k: recovery(E - (E @ V[:, :k]) @ V[:, :k].T, mods, pick) for k in ks}
    fin = {k: v for k, v in score.items() if np.isfinite(v)}
    best = 0
    if fin:
        top = max(fin.values())
        best = min(k for k, v in fin.items() if v >= top - 0.005)  # the smallest k within 0.005 of the best
    W = V[:, :best]
    rep.update(
        {
            "k": int(best),
            "curve": {int(k): v for k, v in score.items()},
            "held_out_before": recovery(E, mods, test),
            "held_out_after": recovery(E - (E @ W) @ W.T, mods, test),
            "variance_removed_metabolic": float(
                1
                - np.sum((lambda Q: (Q - (Q @ W) @ W.T) ** 2)(E[[i for i, g in enumerate(genes) if g in metabolic]]))
                / max(np.sum(E[[i for i, g in enumerate(genes) if g in metabolic]] ** 2), 1e-12)
            ),
        }
    )
    if best == 0:
        return X, np.zeros((n, 0)), rep
    P = S @ W  # loadings, genes x k
    D = (X[base] - X[base].mean(1, keepdims=True)) / sd[base][:, None]
    F = np.linalg.lstsq(P, D, rcond=None)[0].T  # scores, samples x k
    F = (F - F.mean(0)) / np.maximum(F.std(0), 1e-12)
    J = np.column_stack([np.ones(n)] + ([(d == np.max(d)).astype(float)] if len(np.unique(d)) > 1 else []) + [F])
    B = np.linalg.lstsq(J, X.T, rcond=None)[0][-best:]
    return X - (F @ B).T, F, rep

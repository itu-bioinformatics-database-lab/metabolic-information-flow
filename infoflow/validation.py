"""Validation of the inferred reactionome against measured metabolites and
comparison with mean-based pathway analyses (mean RAS, pathway expression)."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, ttest_ind

from .utils import bh_adjust


def _rank_cols(X):
    return np.apply_along_axis(rankdata, 0, X)


def _spearman_vec(x, Y):
    """Spearman correlation of vector x with each column of Y."""
    rx = rankdata(x)
    rx = (rx - rx.mean()) / (rx.std() + 1e-12)
    RY = _rank_cols(Y)
    RY = (RY - RY.mean(0)) / (RY.std(0) + 1e-12)
    return (rx[:, None] * RY).mean(0)


def concordance(prep, ras, label, n_null, seed, samples="all"):
    """Spearman correlation between each measured metabolite and the net RAS of
    the reactions producing (+) minus consuming (-) it, versus a null of
    randomly drawn reactions with the same numbers of producers/consumers."""
    recon = prep.recon
    rng = np.random.default_rng(seed)
    mask = np.ones(len(prep.healthy), bool) if samples == "all" else ~prep.healthy
    R = np.nan_to_num(ras[mask])
    var_ok = R.std(0) > 0
    pool = np.where(var_ok)[0]
    rows, null_rows = [], []
    for m in prep.M.columns:
        y = prep.M[m].values[mask]
        if np.std(y) == 0:
            continue
        prod, cons = [], []
        for rid in recon.met_rxns.get(m, []):
            j = recon.rxn_index[rid]
            if not var_ok[j]:
                continue
            (prod if recon.rxn_mets[rid][m] > 0 else cons).append(j)
        if not prod and not cons:
            continue
        net = R[:, prod].sum(1) - R[:, cons].sum(1)
        if np.std(net) == 0:
            continue
        rho, p = spearmanr(net, y)
        nulls = []
        if len(pool) > len(prod) + len(cons):
            NETS = np.empty((R.shape[0], n_null))
            for b in range(n_null):
                pick = rng.choice(pool, len(prod) + len(cons), replace=False)
                NETS[:, b] = R[:, pick[: len(prod)]].sum(1) - R[:, pick[len(prod) :]].sum(1)
            ok = NETS.std(0) > 0
            nulls = _spearman_vec(y, NETS[:, ok]) if ok.any() else np.array([])
        emp = float((np.sum(np.abs(nulls) >= abs(rho)) + 1) / (len(nulls) + 1)) if len(nulls) else np.nan
        rows.append(
            {
                "Cohort": prep.key,
                "Regime": prep.regime,
                "ras": label,
                "samples": samples,
                "Metabolite": m,
                "n_producing": len(prod),
                "n_consuming": len(cons),
                "rho": rho,
                "p_spearman": p,
                "null_abs_rho_median": float(np.median(np.abs(nulls))) if len(nulls) else np.nan,
                "p_empirical": emp,
            }
        )
        if len(nulls):
            null_rows.append(np.abs(nulls))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["q_spearman"] = bh_adjust(df["p_spearman"].values)
        df["q_empirical"] = bh_adjust(df["p_empirical"].values)
    null_abs = np.concatenate(null_rows) if null_rows else np.array([])
    return df, null_abs


def concordance_summary(df, null_abs_by_key):
    rows = []
    for (c, lab, s), d in df.groupby(["Cohort", "ras", "samples"]):
        na = null_abs_by_key.get((c, lab, s), np.array([]))
        rows.append(
            {
                "Cohort": c,
                "Regime": d["Regime"].iloc[0],
                "ras": lab,
                "samples": s,
                "n_metabolites": len(d),
                "median_abs_rho": float(np.nanmedian(np.abs(d["rho"]))),
                "null_median_abs_rho": float(np.nanmedian(na)) if len(na) else np.nan,
                "frac_q_spearman_lt_0.05": float((d["q_spearman"] < 0.05).mean()),
                "frac_p_empirical_lt_0.05": float((d["p_empirical"] < 0.05).mean()),
                "frac_q_empirical_lt_0.05": float((d["q_empirical"] < 0.05).mean()),
                "frac_positive_rho": float((d["rho"] > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def pathway_level_concordance(prep, ras, label):
    """Spearman across pathways: standardized mean RAS shift vs standardized
    mean measured-metabolite shift (disease - control)."""
    recon = prep.recon
    sick = ~prep.healthy
    R = np.nan_to_num(ras)
    sdR = R.std(0)
    Rz = (R - R.mean(0)) / np.where(sdR > 0, sdR, 1)
    Mz = (prep.M - prep.M.mean()) / prep.M.std().replace(0, 1)
    mset = set(prep.M.columns)
    rows = []
    for pw, rxns in recon.pathway_rxns.items():
        idx = [recon.rxn_index[r] for r in rxns if sdR[recon.rxn_index[r]] > 0]
        mets = sorted({m for r in rxns for m in recon.rxn_mets[r] if m in mset})
        if not idx or not mets:
            continue
        dr = Rz[sick][:, idx].mean() - Rz[~sick][:, idx].mean()
        dm = Mz[mets].values[sick].mean() - Mz[mets].values[~sick].mean()
        rows.append(
            {
                "Cohort": prep.key,
                "ras": label,
                "Pathway": pw,
                "dRAS_z": dr,
                "dMet_z": dm,
                "n_reactions": len(idx),
                "n_metabolites": len(mets),
            }
        )
    df = pd.DataFrame(rows)
    if len(df) >= 5:
        r = spearmanr(df["dRAS_z"], df["dMet_z"])
        summ = {"Cohort": prep.key, "ras": label, "n_pathways": len(df), "rho": r.correlation, "p": r.pvalue}
    else:
        summ = {"Cohort": prep.key, "ras": label, "n_pathways": len(df), "rho": np.nan, "p": np.nan}
    return df, summ


def method_comparison(prep, v0_table, ras, alpha):
    """Pathways flagged by dCR/dCI vs mean-RAS (MaREA-like) vs pathway expression."""
    recon = prep.recon
    sick = ~prep.healthy
    pws = list(v0_table["Pathway"])
    T = prep.Tid
    Tz = (T - T.mean()) / T.std().replace(0, 1)
    tset = set(T.columns)
    rows = []
    for pw in pws:
        rxns = recon.pathway_rxns[pw]
        idx = [recon.rxn_index[r] for r in rxns]
        mras = np.nanmean(ras[:, idx], axis=1)
        genes = sorted({g for r in rxns for g in recon.rxn_genes[r] if g in tset})
        gexp = Tz[genes].values.mean(1) if genes else np.full(len(sick), np.nan)
        p1 = ttest_ind(mras[sick], mras[~sick], equal_var=False).pvalue
        p2 = ttest_ind(gexp[sick], gexp[~sick], equal_var=False).pvalue
        rows.append({"Pathway": pw, "p_meanRAS": p1, "p_pathwayExpr": p2})
    d = pd.DataFrame(rows)
    d["q_meanRAS"] = bh_adjust(d["p_meanRAS"].values)
    d["q_pathwayExpr"] = bh_adjust(d["p_pathwayExpr"].values)
    m = v0_table.merge(d, on="Pathway")
    sets = {
        "dCRdCI_welch": set(m.loc[(m["p_CR_welch"] < alpha) | (m["p_CI_welch"] < alpha), "Pathway"]),
        "dCRdCI_bh": set(m.loc[(m["q_CR_welch"] < alpha) | (m["q_CI_welch"] < alpha), "Pathway"]),
        "meanRAS_welch": set(m.loc[m["p_meanRAS"] < alpha, "Pathway"]),
        "meanRAS_bh": set(m.loc[m["q_meanRAS"] < alpha, "Pathway"]),
        "pathwayExpr_welch": set(m.loc[m["p_pathwayExpr"] < alpha, "Pathway"]),
        "pathwayExpr_bh": set(m.loc[m["q_pathwayExpr"] < alpha, "Pathway"]),
    }
    out = []
    for lvl in ("welch", "bh"):
        a = sets[f"dCRdCI_{lvl}"]
        b = sets[f"meanRAS_{lvl}"]
        c = sets[f"pathwayExpr_{lvl}"]
        jac = lambda x, y: len(x & y) / len(x | y) if (x | y) else np.nan
        out.append(
            {
                "Cohort": prep.key,
                "Regime": prep.regime,
                "level": lvl,
                "n_tested": len(m),
                "n_dCRdCI": len(a),
                "n_meanRAS": len(b),
                "n_pathwayExpr": len(c),
                "jaccard_vs_meanRAS": jac(a, b),
                "jaccard_vs_pathwayExpr": jac(a, c),
                "unique_to_dCRdCI": len(a - b - c),
                "unique_pathways": "; ".join(sorted(a - b - c)),
            }
        )
    return pd.DataFrame(out), m

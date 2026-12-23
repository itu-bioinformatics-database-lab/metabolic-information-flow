"""Module B: distance-resolved gene-metabolite mutual information.

Reference setting (mode='pooled', graph='original'):
  * features: genes / metabolites with variance > 95th percentile
    (variance over ALL samples, disease + control pooled)
  * MI = sklearn mutual_info_score on 5-quantile codes (pd.qcut), nats,
    over ALL samples pooled
  * L = shortest path in the gene-reaction-metabolite graph (compartments
    kept, no currency-metabolite removal); Weighted_MI = MI / L^2
Additions: within-group modes, per-pair permutation null (metabolite
profiles permuted across samples), excess MI, decay fits, degree-preserving
rewired networks, sample-size- and coverage-matched resampling.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .recon import distances_from_gene
from .utils import bh_adjust


def qcodes(x, q):
    """Equal-frequency codes: pd.qcut(x, q, duplicates='drop').cat.codes."""
    try:
        c = pd.qcut(pd.Series(x), q=q, duplicates="drop").cat.codes.values
    except (ValueError, IndexError):
        c = np.zeros(len(x), dtype=int)
    c = np.asarray(c, dtype=np.int64)
    c[c < 0] = 0
    return c


def mi_codes(a, b):
    """Plug-in MI (nats) of two code vectors; equals sklearn mutual_info_score."""
    ka, kb = int(a.max()) + 1, int(b.max()) + 1
    n = len(a)
    joint = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float)
    return _mi_from_joint(joint, n)


def _mi_from_joint(joint, n):
    pa = joint.sum(1, keepdims=True)
    pb = joint.sum(0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] / n * np.log(joint[nz] * n / (pa @ pb)[nz])))


def mi_null(a, b_perm):
    """MI of code vector a against each row of b_perm (B x n). Returns (B,)."""
    B, n = b_perm.shape
    ka = int(a.max()) + 1
    kb = int(b_perm.max()) + 1
    idx = a[None, :] * kb + b_perm + (np.arange(B) * ka * kb)[:, None]
    joint = np.bincount(idx.ravel(), minlength=B * ka * kb).reshape(B, ka, kb).astype(float)
    pa = joint.sum(2, keepdims=True)
    pb = joint.sum(1, keepdims=True)
    exp = pa * pb
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(joint > 0, joint / n * np.log(joint * n / exp), 0.0)
    return t.sum(axis=(1, 2))


def layer_of(L):
    return "L=2" if L <= 2 else ("L=4" if L <= 4 else ">=6")


def select_top(df, q):
    v = df.var()
    return list(v[v > v.quantile(q)].index)


def mode_mask(prep, mode):
    if mode == "pooled":
        return np.ones(len(prep.healthy), dtype=bool)
    if mode == "disease":
        return ~prep.healthy
    if mode == "control":
        return prep.healthy.copy()
    raise ValueError(mode)


def compute_pairs(
    prep,
    mode,
    graph_name,
    G,
    remove_currency,
    cfg,
    seed,
    n_perm=None,
    sample_idx=None,
    met_subset=None,
    genes=None,
    mets=None,
    dist_cache=None,
):
    """MI table for one cohort / mode / graph. Returns DataFrame."""
    recon = prep.recon
    mask = mode_mask(prep, mode)
    idx = np.where(mask)[0] if sample_idx is None else sample_idx
    T = prep.Tid.iloc[idx]
    M = prep.M.iloc[idx] if met_subset is None else prep.M.iloc[idx][met_subset]
    q = cfg["top_variance_quantile"]
    top_g = select_top(T, q) if genes is None else genes
    top_m = select_top(M, q) if mets is None else mets
    nb = cfg["mi_quantile_bins"]
    n_perm = cfg["n_perm_mi"] if n_perm is None else n_perm
    rng = np.random.default_rng(seed)
    gcodes = {g: qcodes(T[g].values, nb) for g in top_g}
    mcodes = {m: qcodes(M[m].values, nb) for m in top_m}
    perms = np.vstack([rng.permutation(len(idx)) for _ in range(n_perm)]) if n_perm > 0 else None
    mperm = {m: c[perms] for m, c in mcodes.items()} if n_perm > 0 else {}
    rows = []
    for g in top_g:
        if dist_cache is not None and g in dist_cache:
            d = {m: dist_cache[g][m] for m in top_m if m in dist_cache[g]}
        else:
            d = distances_from_gene(G, recon, g, top_m, remove_currency)
        for m, L in d.items():
            mi = mi_codes(gcodes[g], mcodes[m])
            r = {
                "Cohort": prep.key,
                "Regime": prep.regime,
                "mode": mode,
                "graph": graph_name,
                "Gene": g,
                "Gene_symbol": recon.gene_symbol.get(g, g),
                "Metabolite": m,
                "Distance_L": int(L),
                "Layer": layer_of(L),
                "Raw_MI": mi,
                "Weighted_MI": mi / (L**2),
                "n_samples": len(idx),
            }
            if n_perm > 0:
                nl = mi_null(gcodes[g], mperm[m])
                r.update(
                    {
                        "null_mean": float(nl.mean()),
                        "null_q95": float(np.percentile(nl, 95)),
                        "excess_MI": mi - float(nl.mean()),
                        "p_perm": float((np.sum(nl >= mi - 1e-12) + 1) / (n_perm + 1)),
                    }
                )
            rows.append(r)
    df = pd.DataFrame(rows)
    if not df.empty and "p_perm" in df:
        df["q_perm"] = bh_adjust(df["p_perm"].values)
    return df, top_g, top_m


def decay_summary(pairs, n_boot, rng):
    """Per cohort/mode/graph: layer means, slopes, power-law and exponential fits."""
    rows = []
    for (c, mode, gname), d in pairs.groupby(["Cohort", "mode", "graph"]):
        r = {
            "Cohort": c,
            "Regime": d["Regime"].iloc[0],
            "mode": mode,
            "graph": gname,
            "n_pairs": len(d),
            "n_samples": int(d["n_samples"].iloc[0]),
        }
        for lay in ("L=2", "L=4", ">=6"):
            s = d[d["Layer"] == lay]
            r[f"n_{lay}"] = len(s)
            r[f"meanMI_{lay}"] = s["Raw_MI"].mean() if len(s) else np.nan
            r[f"meanWMI_{lay}"] = s["Weighted_MI"].mean() if len(s) else np.nan
            if "excess_MI" in s:
                r[f"meanNull_{lay}"] = s["null_mean"].mean() if len(s) else np.nan
                r[f"meanExcess_{lay}"] = s["excess_MI"].mean() if len(s) else np.nan
        fit = _fits(d)
        r.update(fit)
        if n_boot and d["Gene"].nunique() > 3:
            genes = d["Gene"].unique()
            by_gene = {g: d[d["Gene"] == g] for g in genes}
            bs = []
            for _ in range(n_boot):
                pick = rng.choice(genes, len(genes), replace=True)
                bs.append(_fits(pd.concat([by_gene[g] for g in pick])))
            bs = pd.DataFrame(bs).replace([np.inf, -np.inf], np.nan)
            for k in ("slope_MI", "slope_excess", "beta_power", "lambda_exp"):
                if k in bs and bs[k].notna().sum() > 10:
                    r[f"{k}_ci_lo"] = float(np.nanpercentile(bs[k], 2.5))
                    r[f"{k}_ci_hi"] = float(np.nanpercentile(bs[k], 97.5))
        rows.append(r)
    return pd.DataFrame(rows)


def _fits(d):
    out = {}
    L = d["Distance_L"].values.astype(float)
    y = d["Raw_MI"].values
    if len(np.unique(L)) >= 2:
        out["slope_MI"] = float(np.polyfit(L, y, 1)[0])
        out["spearman_MI_L"] = float(spearmanr(L, y).correlation)
        if "excess_MI" in d:
            out["slope_excess"] = float(np.polyfit(L, d["excess_MI"].values, 1)[0])
        g = d.groupby("Distance_L")["Raw_MI"].agg(["mean", "size"])
        g = g[g["mean"] > 0]
        if len(g) >= 2:
            w = np.sqrt(g["size"].values)
            b = np.polyfit(np.log(g.index.values.astype(float)), np.log(g["mean"].values), 1, w=w)[0]
            e = np.polyfit(g.index.values.astype(float), np.log(g["mean"].values), 1, w=w)[0]
            out["beta_power"] = float(-b)
            out["lambda_exp"] = float(-1 / e) if e < 0 else np.inf
    return out


def longrange_pairs(pairs):
    """Counts and fractions of long-range pairs under several definitions."""
    rows = []
    defs = {}
    for (mode, gname), d in pairs.groupby(["mode", "graph"]):
        d = d.copy()
        # (a) layer-wise 95th percentile pooled over the cohorts of a regime
        thr = d.groupby("Layer")["Raw_MI"].quantile(0.95)
        d["sc_pooled_layer95"] = (d["Distance_L"] >= 4) & (d["Raw_MI"] > d["Layer"].map(thr))
        # (b) per cohort and layer
        thr2 = d.groupby(["Cohort", "Layer"])["Raw_MI"].transform(lambda x: x.quantile(0.95))
        d["sc_cohort_layer95"] = (d["Distance_L"] >= 4) & (d["Raw_MI"] > thr2)
        # (c) per cohort, global
        thr3 = d.groupby("Cohort")["Raw_MI"].transform(lambda x: x.quantile(0.95))
        d["sc_cohort_global95"] = (d["Distance_L"] >= 4) & (d["Raw_MI"] > thr3)
        # (d) above the pair's own permutation null, BH FDR < 0.05 (primary)
        if "q_perm" in d:
            d["sc_null_bh"] = (d["Distance_L"] >= 4) & (d["q_perm"] < 0.05) & (d["Raw_MI"] > d["null_q95"])
        defs[(mode, gname)] = d
        for col in [c for c in d.columns if c.startswith("sc_")]:
            for (c, lay), s in d[d["Distance_L"] >= 4].groupby(["Cohort", "Layer"]):
                rows.append(
                    {
                        "mode": mode,
                        "graph": gname,
                        "definition": col,
                        "Cohort": c,
                        "Regime": s["Regime"].iloc[0],
                        "Layer": lay,
                        "count": int(s[col].sum()),
                        "eligible_pairs": len(s),
                        "fraction": float(s[col].mean()),
                    }
                )
    return pd.DataFrame(rows), defs


def hubs(flagged, col, regime="Cancer"):
    d = flagged[(flagged["Regime"] == regime) & flagged[col]]
    if d.empty:
        return pd.DataFrame()
    deg = d.drop_duplicates(["Gene", "Metabolite"]).groupby("Gene_symbol")["Metabolite"].nunique()
    mu, sd = deg.mean(), deg.std(ddof=0)
    out = deg.rename("degree").reset_index().sort_values("degree", ascending=False)
    out["threshold_mu_2sd"] = mu + 2 * sd
    out["is_hub"] = out["degree"] >= mu + 2 * sd
    return out


# ---------------------------------------------------------------------------
# Rewired networks
# ---------------------------------------------------------------------------
def _bipartite_swap(edges, n_swaps, rng):
    u = np.array([e[0] for e in edges], dtype=object)
    v = np.array([e[1] for e in edges], dtype=object)
    present = set(zip(u, v))
    E = len(edges)
    if E < 2:
        return list(zip(u, v))
    i_all = rng.integers(0, E, n_swaps)
    j_all = rng.integers(0, E, n_swaps)
    for i, j in zip(i_all, j_all):
        if i == j:
            continue
        a, b, c, d = u[i], v[i], u[j], v[j]
        if a == c or b == d or (a, d) in present or (c, b) in present:
            continue
        present.discard((a, b))
        present.discard((c, d))
        present.add((a, d))
        present.add((c, b))
        v[i], v[j] = d, b
    return list(zip(u, v))


def rewired_distances(recon, needed, swaps_per_edge, seed):
    """Build one degree-preserving rewired gene-reaction-metabolite graph
    (gene-reaction and reaction-metabolite edges swapped separately) and
    return {(gene, metabolite): L} for the requested pairs."""
    import networkx as nx

    rng = np.random.default_rng(seed)
    gr, rm = [], []
    for rid in recon.rxn_ids:
        for g in recon.rxn_genes[rid]:
            gr.append(("G:" + g, "R:" + rid))
        for m in recon.rxn_mets[rid]:
            rm.append(("R:" + rid, "M:" + m))
    gr = list(dict.fromkeys(gr))
    rm = list(dict.fromkeys(rm))
    gr2 = _bipartite_swap(gr, swaps_per_edge * len(gr), rng)
    rm2 = _bipartite_swap(rm, swaps_per_edge * len(rm), rng)
    G = nx.Graph()
    G.add_edges_from(gr2)
    G.add_edges_from(rm2)
    out = {}
    for g, mets in needed.items():
        src = "G:" + g
        if src not in G:
            continue
        d = nx.single_source_shortest_path_length(G, src)
        for m in mets:
            L = d.get("M:" + m)
            if L is not None:
                out[(g, m)] = L
    return out


def rewired_comparison(pairs, rewired_list):
    """Compare observed distance dependence with rewired-network distances."""
    rows = []
    for (c, mode, gname), d in pairs.groupby(["Cohort", "mode", "graph"]):
        if gname != "original":
            continue
        obs = _fits(d).get("slope_MI", np.nan)
        obs_sp = _fits(d).get("spearman_MI_L", np.nan)
        sl, sp = [], []
        for rw in rewired_list:
            Lr = [rw.get((g, m)) for g, m in zip(d["Gene"], d["Metabolite"])]
            dd = d.assign(Distance_L=Lr).dropna(subset=["Distance_L"])
            if dd["Distance_L"].nunique() >= 2:
                f = _fits(dd)
                sl.append(f.get("slope_MI", np.nan))
                sp.append(f.get("spearman_MI_L", np.nan))
        sl, sp = np.array(sl, float), np.array(sp, float)
        if len(sl):
            rows.append(
                {
                    "Cohort": c,
                    "Regime": d["Regime"].iloc[0],
                    "mode": mode,
                    "observed_slope": obs,
                    "rewired_slope_mean": float(np.nanmean(sl)),
                    "rewired_slope_sd": float(np.nanstd(sl)),
                    "z_slope": float((obs - np.nanmean(sl)) / (np.nanstd(sl) + 1e-12)),
                    "p_slope_more_negative": float((np.sum(sl <= obs) + 1) / (len(sl) + 1)),
                    "observed_spearman": obs_sp,
                    "rewired_spearman_mean": float(np.nanmean(sp)),
                    "n_networks": len(sl),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Matched resampling
# ---------------------------------------------------------------------------
def resample_summary(df, rep, kind, target):
    out = {"rep": rep, "kind": kind, "target": target}
    for lay in ("L=2", "L=4", ">=6"):
        s = df[df["Layer"] == lay]
        out[f"meanMI_{lay}"] = s["Raw_MI"].mean() if len(s) else np.nan
        out[f"meanExcess_{lay}"] = s["excess_MI"].mean() if len(s) else np.nan
        out[f"frac_sig_{lay}"] = float((s["p_perm"] < 0.05).mean()) if len(s) else np.nan
    lr = df[df["Distance_L"] >= 4]
    out["frac_longrange_sig"] = float((lr["p_perm"] < 0.05).mean()) if len(lr) else np.nan
    out["n_pairs"] = len(df)
    f = _fits(df)
    out["slope_MI"] = f.get("slope_MI", np.nan)
    out["slope_excess"] = f.get("slope_excess", np.nan)
    return out

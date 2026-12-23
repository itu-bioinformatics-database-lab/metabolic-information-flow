"""Replication of Module A in transcriptome-only cohorts, composition control,
an empirical test of the mapping decomposition, and effect-size calibration."""

import itertools

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, spearmanr, wilcoxon

from . import composition as C
from . import module_a as A

VARIANT = "V4_no_metabolite_requirement"


# --------------------------------------------------------------------------- helpers
def _any_symbol(resolver, raw):
    """Approved HGNC symbol for any gene identifier (all genes, not only Recon3D)."""
    from .mapping import UNIPROT_RE, clean_gene_token

    t = clean_gene_token(raw)
    if not t:
        return None
    if t in resolver.approved:
        return t
    if t.startswith("ENSG"):
        return resolver.ens2sym.get(t.split(".")[0])
    if UNIPROT_RE.match(t):
        acc = t.split("-")[0]
        s = resolver.uni2sym.get(acc)
        if s:
            return s
        for ens in resolver.uni2ens.get(acc, []):
            if ens in resolver.ens2sym:
                return resolver.ens2sym[ens]
        nm = resolver.uni2name.get(acc)
        if nm:
            return nm if nm in resolver.approved else resolver.alias.get(nm)
        return None
    return resolver.alias.get(t)


def to_symbols(T, resolver):
    """Columns -> approved HGNC symbols; duplicate symbols averaged."""
    ren = {c: _any_symbol(resolver, c) for c in T.columns}
    ren = {c: v for c, v in ren.items() if v}
    X = T[list(ren)].copy()
    X.columns = [ren[c] for c in X.columns]
    return X.T.groupby(level=0).mean().T


def boot_median_ci(x, n_boot, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    b = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def separation_index(Tsym, healthy):
    """Median absolute Cohen's d (disease vs control) over Recon3D-mapped genes."""
    a, b = Tsym.values[~healthy], Tsym.values[healthy]
    va, vb = np.nanvar(a, 0, ddof=1), np.nanvar(b, 0, ddof=1)
    sd = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (np.nanmean(a, 0) - np.nanmean(b, 0)) / sd
    d = d[np.isfinite(d)]
    return float(np.median(np.abs(d))) if len(d) else np.nan


def mapping_prediction(prep, pathways, healthy):
    """Observed vs predicted dCI from Eq. (6): dCI_pred = -var(k) * d(mu^2 / sigma^2),
    with k the number of measured genes in each reaction's GPR and mu, sigma the mean
    and SD of the pathway's gene values in a sample."""
    recon = prep.recon
    T = prep.Tid.values.astype(float)
    cols = list(prep.Tid.columns)
    measured = set(cols)
    rows = []
    for pw, ridx, gidx, _ in pathways:
        X = T[:, gidx]
        if X.shape[1] < 2:
            rows.append((pw, np.nan, np.nan, np.nan))
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.nanmean(X, 1) ** 2 / np.nanvar(X, 1, ddof=1)
        q[~np.isfinite(q)] = np.nan
        dq = np.nanmean(q[~healthy]) - np.nanmean(q[healthy])
        k = np.array([len(set(recon.rxn_genes[recon.rxn_ids[j]]) & measured) for j in ridx], float)
        rows.append((pw, float(np.var(k)), dq, -float(np.var(k)) * dq))
    return pd.DataFrame(rows, columns=["Pathway", "var_k", "d_mu2_over_var", "dCI_predicted"])


# --------------------------------------------------------------------------- per cohort
def analyze_cohort(spec, prep, Xsym_all, sets, cfg, seed):
    """spec: dict(key, regime, study, tissue, set, block, case_ids optional)."""
    rng = np.random.default_rng(seed)
    healthy = np.asarray(prep.healthy, bool)
    df, stats, pws = A.run_variant(prep, VARIANT, cfg, rng)
    if df.empty:
        return None
    df.insert(0, "Set", spec["set"])
    df["sig"] = (df["q_CR_welch"] < 0.05) | (df["q_CI_welch"] < 0.05)
    dci = df["dCI"].values
    lo, hi = boot_median_ci(dci, cfg["n_bootstrap"], rng)
    nz = dci[np.isfinite(dci) & (dci != 0)]
    s = {
        **{k: spec[k] for k in ("key", "regime", "study", "tissue", "set", "block")},
        "n_disease": int((~healthy).sum()),
        "n_control": int(healthy.sum()),
        "mapped_genes": int(prep.Tsym.shape[1]),
        "n_pathways": len(df),
        "n_sig_bh": int(df["sig"].sum()),
        "median_dCI": float(np.nanmedian(dci)),
        "median_dCI_ci_lo": lo,
        "median_dCI_ci_hi": hi,
        "frac_dCI_positive": float(np.mean(nz > 0)) if len(nz) else np.nan,
        "p_wilcoxon_dCI": float(wilcoxon(nz).pvalue) if len(nz) >= 10 else np.nan,
        "median_dCR": float(np.nanmedian(df["dCR"].values)),
        "separation_index": separation_index(prep.Tsym, healthy),
    }
    sig = df["sig"].values
    s["median_dCI_sig"] = float(np.nanmedian(dci[sig])) if sig.any() else np.nan
    out = {"summary": s, "pathways": df}
    # mapping decomposition
    mp = mapping_prediction(prep, pws, healthy)
    mp.insert(0, "Cohort", spec["key"])
    mp["dCI_observed"] = dci
    ok = mp[["dCI_observed", "dCI_predicted"]].replace([np.inf, -np.inf], np.nan).dropna()
    ok = ok[ok.dCI_predicted != 0]
    s["mapping_rho"] = float(spearmanr(ok.dCI_observed, ok.dCI_predicted).correlation) if len(ok) >= 10 else np.nan
    s["mapping_sign_agreement"] = float(np.mean(np.sign(ok.dCI_observed) == np.sign(ok.dCI_predicted))) if len(ok) else np.nan
    out["mapping"] = mp
    # composition
    Xs = Xsym_all.reindex(prep.Tsym.index)
    comp, covs, axis = C.composition_scores(Xs, sets, spec["regime"])
    if comp is not None:
        comp.insert(0, "healthy", healthy)
        comp.insert(0, "Cohort", spec["key"])
        out["composition_scores"] = comp
        s["composition_covariates"] = "+".join(covs)
        genes = set(Xs.columns)
        if spec["regime"] == "Cancer":
            s["composition_marker_genes_found"] = sum(len(genes & set(sets[k])) for k in ("stromal", "immune"))
        else:
            s["composition_marker_genes_found"] = sum(len(genes & set(v)) for v in C.BRAIN_MARKERS.values())
        if comp[covs].notna().all().all():
            adj = C.adjusted_shifts(stats["CI"], healthy, comp, covs)
            adj.insert(0, "Pathway", df["Pathway"].values)
            adj.insert(0, "Cohort", spec["key"])
            adj["sig_unadjusted_bh"] = sig
            adj[f"rho_CI_{axis}_in_disease"] = C.within_disease_assoc(stats["CI"], healthy, comp, axis)
            st = C.purity_strata_shift(stats["CI"], healthy, comp) if spec["regime"] == "Cancer" else None
            if st is not None:
                adj = pd.concat([adj, st.reset_index(drop=True)], axis=1)
            out["composition"] = adj
            u, a = adj["effect_unadjusted"].values, adj["effect_adjusted"].values
            okk = np.isfinite(u) & np.isfinite(a)
            s["comp_median_effect_unadjusted"] = float(np.nanmedian(u))
            s["comp_median_effect_adjusted"] = float(np.nanmedian(a))
            s["comp_frac_sig_adjusted_p05"] = float(np.mean(adj["p_adjusted"].values[okk] < 0.05)) if okk.any() else np.nan
            s["comp_sign_kept_sig"] = float(np.mean(np.sign(u[okk & sig]) == np.sign(a[okk & sig]))) if (okk & sig).any() else np.nan
            s["comp_median_rho_CI_axis"] = float(np.nanmedian(adj[f"rho_CI_{axis}_in_disease"]))
            s[f"{axis}_dis_minus_ctrl_sd"] = float(
                (comp.loc[~healthy, axis].mean() - comp.loc[healthy, axis].mean()) / (comp[axis].std() or np.nan)
            )
            if st is not None:
                s["median_dCI_high_purity"] = float(np.nanmedian(st["dCI_high_purity"]))
                s["median_dCI_low_purity"] = float(np.nanmedian(st["dCI_low_purity"]))
    # matched tumour-normal pairs
    if spec.get("case_ids") is not None:
        cid = np.asarray(spec["case_ids"])
        both = sorted(set(cid[healthy]) & set(cid[~healthy]))
        if len(both) >= 8:
            CI = stats["CI"]
            diffs = []
            for c in both:
                t = np.where((cid == c) & ~healthy)[0][0]
                n = np.where((cid == c) & healthy)[0][0]
                diffs.append(CI[t] - CI[n])
            D = np.vstack(diffs)
            per_patient = np.nanmedian(D, axis=1)
            per_pathway = np.nanmean(D, axis=0)
            npos = int(np.sum(per_patient > 0))
            s.update(
                {
                    "paired_n": len(both),
                    "paired_median_patient_dCI": float(np.median(per_patient)),
                    "paired_frac_patients_positive": npos / len(both),
                    "paired_p_sign": float(binomtest(npos, len(both), 0.5).pvalue),
                    "paired_median_pathway_dCI": float(np.nanmedian(per_pathway)),
                }
            )
    return out


# --------------------------------------------------------------------------- regime level
def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))


def unit_permutation(summ, value="median_dCI", n_mc=200000, seed=1):
    """Permute regime labels over independent units (blocks of cohorts that share
    individuals or controls). Statistic: mean tumour unit - mean neurodegenerative unit."""
    u = summ.groupby("block").agg(v=(value, "mean"), regime=("regime", "first"))
    vals, lab = u["v"].values, (u["regime"] == "Cancer").values
    obs = vals[lab].mean() - vals[~lab].mean()
    n, k = len(vals), int(lab.sum())
    from math import comb

    if comb(n, k) <= n_mc:
        null = [vals[list(c)].mean() - np.delete(vals, list(c)).mean() for c in itertools.combinations(range(n), k)]
    else:
        rng = np.random.default_rng(seed)
        null = []
        for _ in range(n_mc):
            idx = rng.choice(n, k, replace=False)
            null.append(vals[idx].mean() - np.delete(vals, idx).mean())
    null = np.asarray(null)
    return {
        "n_units": n,
        "n_tumor_units": k,
        "diff": float(obs),
        "p_one_sided": float(np.mean(null >= obs - 1e-12)),
        "p_two_sided": float(np.mean(np.abs(null) >= abs(obs) - 1e-12)),
        "n_arrangements": len(null),
    }


def block_bootstrap_delta(summ, value, n_boot, seed):
    rng = np.random.default_rng(seed)
    blocks = {b: g for b, g in summ.groupby("block")}
    tb = [b for b, g in blocks.items() if g.regime.iloc[0] == "Cancer"]
    nb = [b for b, g in blocks.items() if g.regime.iloc[0] != "Cancer"]
    out = []
    for _ in range(n_boot):
        t = pd.concat([blocks[b] for b in rng.choice(tb, len(tb))])[value].values
        n = pd.concat([blocks[b] for b in rng.choice(nb, len(nb))])[value].values
        out.append(cliffs_delta(t, n))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def calibration(summ, n_boot, seed):
    """median_dCI ~ regime + separation_index (OLS), block bootstrap CI of the regime term."""
    d = summ[summ.set != "extension"].dropna(subset=["median_dCI", "separation_index"]).copy()
    d["is_tumor"] = (d.regime == "Cancer").astype(float)

    def fit(x):
        X = np.column_stack([np.ones(len(x)), x["is_tumor"], x["separation_index"]])
        b, *_ = np.linalg.lstsq(X, x["median_dCI"].values, rcond=None)
        return b

    b = fit(d)
    rng = np.random.default_rng(seed)
    blocks = {k: g for k, g in d.groupby("block")}
    keys = list(blocks)
    bs = []
    for _ in range(n_boot):
        x = pd.concat([blocks[k] for k in rng.choice(keys, len(keys))])
        if x.is_tumor.nunique() == 2:
            bs.append(fit(x))
    bs = np.asarray(bs)
    res = {
        "n_cohorts": len(d),
        "coef_tumor": float(b[1]),
        "coef_separation": float(b[2]),
        "coef_tumor_ci_lo": float(np.percentile(bs[:, 1], 2.5)),
        "coef_tumor_ci_hi": float(np.percentile(bs[:, 1], 97.5)),
        "coef_sep_ci_lo": float(np.percentile(bs[:, 2], 2.5)),
        "coef_sep_ci_hi": float(np.percentile(bs[:, 2], 97.5)),
        "rho_sep_dCI_all": float(spearmanr(d.separation_index, d.median_dCI).correlation),
    }
    for reg in ("Cancer", "Neuro"):
        g = d[d.regime == reg]
        res[f"separation_median_{reg}"] = float(g.separation_index.median())
        res[f"rho_sep_dCI_{reg}"] = float(spearmanr(g.separation_index, g.median_dCI).correlation) if len(g) >= 4 else np.nan
    return res


def regime_tests(summ, n_boot, seed):
    res = {}
    for name, sub in (("replication", summ[summ.set == "replication"]), ("all", summ[summ.set != "extension"])):
        t = sub[sub.regime == "Cancer"]
        n = sub[sub.regime != "Cancer"]
        r = {"n_tumor_cohorts": len(t), "n_neuro_cohorts": len(n)}
        for lab, g in (("tumor", t), ("neuro", n)):
            pos = int((g.median_dCI > 0).sum())
            r[f"{lab}_n_positive"] = pos
            r[f"{lab}_p_sign_one_sided"] = float(binomtest(pos, len(g), 0.5, alternative="greater").pvalue) if len(g) else np.nan
            r[f"{lab}_n_sig_positive"] = int(((g.median_dCI > 0) & (g.p_wilcoxon_dCI < 0.05)).sum())
            r[f"{lab}_median_of_medians"] = float(g.median_dCI.median()) if len(g) else np.nan
        if len(t) and len(n):
            r["cliffs_delta_cohorts"] = cliffs_delta(t.median_dCI, n.median_dCI)
            r["cliffs_ci_lo"], r["cliffs_ci_hi"] = block_bootstrap_delta(sub, "median_dCI", n_boot, seed)
            r["p_mwu_cohorts"] = float(mannwhitneyu(t.median_dCI, n.median_dCI, alternative="greater").pvalue)
            r.update({f"unitperm_{k}": v for k, v in unit_permutation(sub).items()})
        res[name] = r
    ext = summ[summ.set == "extension"]
    res["extension"] = {
        k: {"median_dCI": float(v.median_dCI), "p_wilcoxon_dCI": float(v.p_wilcoxon_dCI), "n_sig_bh": int(v.n_sig_bh)}
        for k, v in ext.set_index("key").iterrows()
    }
    return res

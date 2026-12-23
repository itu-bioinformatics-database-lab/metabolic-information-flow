"""Regime-level statistics on pathway shifts."""

import itertools

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import fisher_exact, mannwhitneyu, ttest_1samp, wilcoxon
from sklearn.decomposition import PCA

from .utils import COHORT_ORDER

SIG_DEFS = {
    "either_welch": lambda d, a: (d["p_CR_welch"] < a) | (d["p_CI_welch"] < a),
    "both_welch": lambda d, a: (d["p_CR_welch"] < a) & (d["p_CI_welch"] < a),
    "cr_welch": lambda d, a: d["p_CR_welch"] < a,
    "ci_welch": lambda d, a: d["p_CI_welch"] < a,
    "either_welch_bh": lambda d, a: (d["q_CR_welch"] < a) | (d["q_CI_welch"] < a),
    "either_perm_bh": lambda d, a: (d["q_CR_perm"] < a) | (d["q_CI_perm"] < a),
    "either_mwu_bh": lambda d, a: (d["q_CR_mwu"] < a) | (d["q_CI_mwu"] < a),
    "all_pathways": lambda d, a: pd.Series(True, index=d.index),
}


def quadrant(dcr, dci):
    if dcr < 0 and dci > 0:
        return "Q1_hyper_canalized"
    if dcr > 0 and dci < 0:
        return "Q2_decanalized"
    if dcr < 0 and dci < 0:
        return "Q3_entropic_collapse"
    if dcr > 0 and dci > 0:
        return "Q4_chaotic_expansion"
    return "on_axis"


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    gt = np.sum(a[:, None] > b[None, :])
    lt = np.sum(a[:, None] < b[None, :])
    return (gt - lt) / (len(a) * len(b))


def hodges_lehmann(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(np.median((a[:, None] - b[None, :]).ravel()))


def nested_bootstrap(df, value, n_boot, rng, stat):
    """Resample cohorts within regime, then pathways within each cohort."""
    groups = {}
    for reg in ("Cancer", "Neuro"):
        sub = df[df["Regime"] == reg]
        groups[reg] = [g[value].dropna().values for _, g in sub.groupby("Cohort")]
    out = []
    for _ in range(n_boot):
        samp = {}
        for reg, lst in groups.items():
            if not lst:
                samp[reg] = np.array([])
                continue
            pick = rng.integers(0, len(lst), len(lst))
            parts = [lst[i][rng.integers(0, len(lst[i]), len(lst[i]))] for i in pick if len(lst[i])]
            samp[reg] = np.concatenate(parts) if parts else np.array([])
        if len(samp["Cancer"]) and len(samp["Neuro"]):
            out.append(stat(samp["Cancer"], samp["Neuro"]))
    out = np.array(out)
    if len(out) == 0:
        return np.nan, np.nan
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def boot_median_ci(x, n_boot, rng):
    x = np.asarray(x)
    if len(x) < 2:
        return np.nan, np.nan
    meds = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def regime_arrangements(cohorts):
    """All assignments of 3 'neuro' cohorts among the available ones, keeping
    AD1 and MCI together (shared controls) whenever both are present."""
    neuro = [c for c in cohorts if c in ("AD1", "AD2", "MCI")]
    n_neuro = len(neuro)
    units = []
    block = [c for c in ("AD1", "MCI") if c in cohorts]
    if len(block) == 2:
        units.append(tuple(block))
    units += [(c,) for c in cohorts if not (len(block) == 2 and c in block)]
    arr = []
    for k in range(1, len(units) + 1):
        for combo in itertools.combinations(units, k):
            members = [c for u in combo for c in u]
            if len(members) == n_neuro:
                arr.append(set(members))
    return arr


def cohort_permutation_p(cohort_values, observed_neuro):
    """Exact permutation p for (mean cancer - mean neuro) of cohort-level values."""
    cohorts = list(cohort_values)
    arr = regime_arrangements(cohorts)

    def stat(neuro_set):
        a = [cohort_values[c] for c in cohorts if c not in neuro_set]
        b = [cohort_values[c] for c in cohorts if c in neuro_set]
        return np.mean(a) - np.mean(b)

    obs = stat(set(observed_neuro))
    vals = np.array([stat(s) for s in arr])
    p_one = float(np.mean(vals >= obs - 1e-12))
    p_two = float(np.mean(np.abs(vals) >= abs(obs) - 1e-12))
    return obs, p_one, p_two, len(arr)


def winsor_z(x, lo=2, hi=98):
    x = np.asarray(x, dtype=float)
    a, b = np.nanpercentile(x, lo), np.nanpercentile(x, hi)
    w = np.clip(x, a, b)
    sd = np.nanstd(w)
    return (w - np.nanmean(w)) / (sd if sd > 0 else 1.0)


def regime_tables(v0, cfg, rng):
    """All regime-level outputs for one pathway table (normally V0)."""
    a = cfg["alpha"]
    out = {}
    count_rows, quad_rows, fisher_rows, one_rows, two_rows = [], [], [], [], []
    for sname, fn in SIG_DEFS.items():
        sig = v0[fn(v0, a).fillna(False)].copy()
        sig["Quadrant"] = [quadrant(x, y) for x, y in zip(sig["dCR"], sig["dCI"])]
        for reg in ("Cancer", "Neuro"):
            s = sig[sig["Regime"] == reg]
            count_rows.append(
                {
                    "sig_def": sname,
                    "Regime": reg,
                    "n_significant": len(s),
                    "n_tested": int((v0["Regime"] == reg).sum()),
                    **{f"n_{c}": int((s["Cohort"] == c).sum()) for c in COHORT_ORDER if c in set(v0["Cohort"])},
                }
            )
            for q, cnt in s["Quadrant"].value_counts().items():
                quad_rows.append(
                    {
                        "sig_def": sname,
                        "Regime": reg,
                        "Quadrant": q,
                        "Count": int(cnt),
                        "Total": len(s),
                        "Percent": round(100 * cnt / max(len(s), 1), 2),
                    }
                )
            for m in ("dCR", "dCI"):
                x = s[m].dropna().values
                if len(x) >= 2:
                    t = ttest_1samp(x, 0)
                    try:
                        w = wilcoxon(x)
                        pw = float(w.pvalue)
                    except ValueError:
                        pw = np.nan
                    lo, hi = boot_median_ci(x, cfg["n_bootstrap"], rng)
                    one_rows.append(
                        {
                            "sig_def": sname,
                            "Regime": reg,
                            "Metric": m,
                            "n": len(x),
                            "mean": float(np.mean(x)),
                            "median": float(np.median(x)),
                            "median_ci_lo": lo,
                            "median_ci_hi": hi,
                            "p_ttest": float(t.pvalue),
                            "p_wilcoxon": pw,
                        }
                    )
        c = sig[sig["Regime"] == "Cancer"]
        n = sig[sig["Regime"] == "Neuro"]
        if len(c) and len(n):
            tab = [
                [int((c["Quadrant"] == "Q1_hyper_canalized").sum()), int((c["Quadrant"] != "Q1_hyper_canalized").sum())],
                [int((n["Quadrant"] == "Q1_hyper_canalized").sum()), int((n["Quadrant"] != "Q1_hyper_canalized").sum())],
            ]
            orr, p = fisher_exact(tab)
            fisher_rows.append(
                {
                    "sig_def": sname,
                    "cancer_Q1": tab[0][0],
                    "cancer_other": tab[0][1],
                    "neuro_Q1": tab[1][0],
                    "neuro_other": tab[1][1],
                    "odds_ratio_cancer_vs_neuro": orr,
                    "p": p,
                }
            )
            for m in ("dCR", "dCI"):
                xa, xb = c[m].dropna().values, n[m].dropna().values
                if len(xa) >= 2 and len(xb) >= 2:
                    pm = float(mannwhitneyu(xa, xb, alternative="two-sided").pvalue)
                    lo_c, hi_c = nested_bootstrap(sig.assign(v=sig[m]), "v", cfg["n_bootstrap"], rng, cliffs_delta)
                    lo_h, hi_h = nested_bootstrap(sig.assign(v=sig[m]), "v", cfg["n_bootstrap"], rng, hodges_lehmann)
                    cv = sig.groupby("Cohort")[m].mean().to_dict()
                    neuro_obs = [k for k in cv if k in ("AD1", "AD2", "MCI")]
                    if len(cv) >= 3 and neuro_obs:
                        obs, p1, p2, narr = cohort_permutation_p(cv, neuro_obs)
                    else:
                        obs, p1, p2, narr = np.nan, np.nan, np.nan, 0
                    two_rows.append(
                        {
                            "sig_def": sname,
                            "Metric": m,
                            "cancer_mean": float(np.mean(xa)),
                            "neuro_mean": float(np.mean(xb)),
                            "p_mwu": pm,
                            "cliffs_delta": cliffs_delta(xa, xb),
                            "cliffs_ci_lo": lo_c,
                            "cliffs_ci_hi": hi_c,
                            "hl_difference": hodges_lehmann(xa, xb),
                            "hl_ci_lo": lo_h,
                            "hl_ci_hi": hi_h,
                            "cohort_level_diff": obs,
                            "p_cohort_perm_one_sided": p1,
                            "p_cohort_perm_two_sided": p2,
                            "n_arrangements": narr,
                        }
                    )
    out["significance_counts"] = pd.DataFrame(count_rows)
    out["quadrants"] = pd.DataFrame(quad_rows)
    out["fisher_q1"] = pd.DataFrame(fisher_rows)
    out["one_sample"] = pd.DataFrame(one_rows)
    out["between_regime"] = pd.DataFrame(two_rows)
    return out


def burden_and_drivers(v0, cfg, sig_def="either_welch"):
    a = cfg["alpha"]
    res = {}
    rows = []
    for scope in ("all_pathways", sig_def):
        sub = v0[SIG_DEFS[scope](v0, a).fillna(False)].copy()
        if sub.empty:
            continue
        sub["zCR"] = winsor_z(sub["dCR"].values)
        sub["zCI"] = winsor_z(sub["dCI"].values)
        sub["M"] = np.sqrt(sub["zCR"] ** 2 + sub["zCI"] ** 2)
        b = sub.groupby(["Cohort", "Regime"])["M"].mean().reset_index().rename(columns={"M": "Burden"})
        b["scope"] = scope
        rows.append(b)
        cv = b.set_index("Cohort")["Burden"].to_dict()
        neuro_obs = [k for k in cv if k in ("AD1", "AD2", "MCI")]
        if neuro_obs and len(cv) > len(neuro_obs):
            obs, p1, p2, narr = cohort_permutation_p(cv, neuro_obs)
            res[f"burden_perm_{scope}"] = {
                "diff": obs,
                "p_one_sided": p1,
                "p_two_sided": p2,
                "n_arrangements": narr,
                "complete_separation": bool(min(v for k, v in cv.items() if k not in neuro_obs) > max(cv[k] for k in neuro_obs)),
            }
        drv = sub.groupby(["Regime", "Pathway"])["M"].mean().reset_index().sort_values(["Regime", "M"], ascending=[True, False])
        drv["scope"] = scope
        res[f"drivers_{scope}"] = drv
        res[f"shift_table_{scope}"] = sub
    res["burden"] = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return res


def penetrance(v0, cfg, sig_def="either_welch"):
    a = cfg["alpha"]
    sig = v0[SIG_DEFS[sig_def](v0, a).fillna(False)]
    rows = []
    for reg in ("Cancer", "Neuro"):
        cohorts = sorted(set(v0.loc[v0["Regime"] == reg, "Cohort"]))
        s = sig[sig["Regime"] == reg]
        for pw, g in s.groupby("Pathway"):
            rows.append(
                {
                    "Regime": reg,
                    "Pathway": pw,
                    "hits": g["Cohort"].nunique(),
                    "n_cohorts": len(cohorts),
                    "cohorts": ", ".join(sorted(g["Cohort"].unique())),
                    "penetrance_pct": round(100 * g["Cohort"].nunique() / max(len(cohorts), 1), 2),
                }
            )
    return pd.DataFrame(rows).sort_values(["Regime", "hits"], ascending=[True, False]) if rows else pd.DataFrame()


def pca_tables(v0, sig_def="either_welch", cfg=None):
    """PCA on raw shifts (missing set to 0) and, with
    winsorized and scaled shifts (pathways significant in at least one cohort)."""
    out = {}
    cr = v0.pivot_table(index="Cohort", columns="Pathway", values="dCR")
    ci = v0.pivot_table(index="Cohort", columns="Pathway", values="dCI")
    X = pd.concat([cr.add_prefix("CR|"), ci.add_prefix("CI|")], axis=1).fillna(0)
    if X.shape[0] >= 3:
        p = PCA(n_components=2).fit(X.values)
        comp = p.transform(X.values)
        out["pca_raw"] = pd.DataFrame(
            {
                "Cohort": X.index,
                "PC1": comp[:, 0],
                "PC2": comp[:, 1],
                "var1": p.explained_variance_ratio_[0],
                "var2": p.explained_variance_ratio_[1],
            }
        )
    a = cfg["alpha"] if cfg else 0.05
    sigpw = set(v0.loc[SIG_DEFS[sig_def](v0, a).fillna(False), "Pathway"])
    cols = [c for c in X.columns if c.split("|", 1)[1] in sigpw]
    if X.shape[0] >= 3 and cols:
        Xs = X[cols].copy()
        for c in cols:
            lo, hi = np.percentile(Xs[c], 2), np.percentile(Xs[c], 98)
            Xs[c] = Xs[c].clip(lo, hi)
            sd = Xs[c].std()
            Xs[c] = (Xs[c] - Xs[c].mean()) / (sd if sd > 0 else 1)
        p = PCA(n_components=2).fit(Xs.values)
        comp = p.transform(Xs.values)
        out["pca_scaled"] = pd.DataFrame(
            {
                "Cohort": Xs.index,
                "PC1": comp[:, 0],
                "PC2": comp[:, 1],
                "var1": p.explained_variance_ratio_[0],
                "var2": p.explained_variance_ratio_[1],
            }
        )
        load = pd.DataFrame({"feature": cols, "PC1": p.components_[0], "PC2": p.components_[1]})
        load["norm"] = np.sqrt(load["PC1"] ** 2 + load["PC2"] ** 2)
        out["pca_loadings"] = load.sort_values("norm", ascending=False)
    if cr.shape[0] >= 3:
        Z = linkage(cr.fillna(0).values, method="ward", metric="euclidean")
        d = dendrogram(Z, labels=list(cr.index), no_plot=True)
        out["ward_linkage"] = pd.DataFrame(Z, columns=["i", "j", "distance", "n"])
        out["ward_order"] = pd.DataFrame({"order": d["ivl"]})
    return out


def robustness_summary(tables, base="V0_original", sig_def="either_welch", alpha=0.05):
    """Sign preservation of significant V0 shifts under each variant."""
    b = tables[base]
    sig = b[SIG_DEFS[sig_def](b, alpha).fillna(False)][["Cohort", "Pathway", "dCR", "dCI"]]
    rows = []
    for v, t in tables.items():
        if v == base:
            continue
        m = sig.merge(t[["Cohort", "Pathway", "dCR", "dCI"]], on=["Cohort", "Pathway"], suffixes=("_v0", "_var"))
        rows.append(
            {
                "Variant": v,
                "n_sig_v0": len(sig),
                "n_matched": len(m),
                "pct_sign_preserved_dCR": round(100 * np.mean(np.sign(m["dCR_v0"]) == np.sign(m["dCR_var"])), 2) if len(m) else np.nan,
                "pct_sign_preserved_dCI": round(100 * np.mean(np.sign(m["dCI_v0"]) == np.sign(m["dCI_var"])), 2) if len(m) else np.nan,
                "spearman_dCR": m[["dCR_v0", "dCR_var"]].corr(method="spearman").iloc[0, 1] if len(m) > 2 else np.nan,
                "spearman_dCI": m[["dCI_v0", "dCI_var"]].corr(method="spearman").iloc[0, 1] if len(m) > 2 else np.nan,
                "n_sig_variant": int(SIG_DEFS[sig_def](t, alpha).fillna(False).sum()),
            }
        )
    return pd.DataFrame(rows)

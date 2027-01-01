#!/usr/bin/env python
"""Summary statistics over all cohorts, computed from the output of the other scripts.

python summarize.py --config <work>/reactions.json [--out <folder>] [--exclude <pattern>]

regime_comparison.csv      tumors against neurodegeneration over independent study units
pathway_meta_analysis.csv  CI shift of every pathway over the TCGA projects (random effects)
quadrants.csv              share of pathways per quadrant of input shift and CI shift
shift_burden.csv           shift burden, principal components and Ward cluster of every cohort
attenuation_models.csv     five models of excess mutual information against network distance
long_range_pairs.csv       pairs at a distance of 4 or more that exceed their own permutation null
route_entropy_meta.csv     route-entropy shift of every isozyme set over the TCGA projects

--exclude leaves out cohorts whose key matches a regular expression, as a sensitivity analysis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage

LAYERS = ["L=2", "L=4", "L=6", "L>=8"]
NOT_BULK = "snRNA|SEAAD|FreshMicro|MCSA"
SENSITIVITY = "noSevere|ADNC$|64810_trait"  # contrasts used only as sensitivity analyses
MIN_PROJECTS = 12


# ------------------------------------------------------------------ statistics
def bh_adjust(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    if not len(p):
        return p
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty(len(p))
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.minimum(q, 1)


def random_effects(effect, se):
    """DerSimonian-Laird meta-analysis: mean, standard error, p-value and I2."""
    effect, se = np.asarray(effect, float), np.asarray(se, float)
    w = 1 / se**2
    mean = (w * effect).sum() / w.sum()
    q = (w * (effect - mean) ** 2).sum()
    df = len(effect) - 1
    tau2 = max(0, (q - df) / (w.sum() - (w**2).sum() / w.sum()))
    w = 1 / (se**2 + tau2)
    mean, se_mean = (w * effect).sum() / w.sum(), 1 / np.sqrt(w.sum())
    return mean, se_mean, 2 * stats.norm.sf(abs(mean / se_mean)), max(0, (q - df) / q) if q > 0 else 0


def compare_units(a, b, n=20000, seed=0):
    """Cliff's delta and Hodges-Lehmann difference with 95% bootstrap intervals; permutation test of the labels."""
    rng = np.random.default_rng(seed)
    x, y = rng.choice(a, (n, len(a))), rng.choice(b, (n, len(b)))
    diff = x[:, :, None] - y[:, None, :]
    delta = np.sign(diff).mean(axis=(1, 2))
    shift = np.median(diff.reshape(n, -1), axis=1)
    pooled, observed = np.r_[a, b], abs(a.mean() - b.mean())
    null = np.empty(n)
    for i in range(n):
        z = rng.permutation(pooled)
        null[i] = z[: len(a)].mean() - z[len(a) :].mean()
    return {
        "units_tumor": len(a),
        "units_neurodegeneration": len(b),
        "median_tumor": np.median(a),
        "median_neurodegeneration": np.median(b),
        "positive_tumor": int((a > 0).sum()),
        "positive_neurodegeneration": int((b > 0).sum()),
        "difference": np.median(np.subtract.outer(a, b)),
        "difference_lo": np.percentile(shift, 2.5),
        "difference_hi": np.percentile(shift, 97.5),
        "delta": np.sign(np.subtract.outer(a, b)).mean(),
        "delta_lo": np.percentile(delta, 2.5),
        "delta_hi": np.percentile(delta, 97.5),
        "p_permutation": ((np.abs(null) >= observed).sum() + 1) / (n + 1),
    }


# ------------------------------------------------------------------ input
class Results:
    def __init__(self, paired, reactions, exclude=None):
        self.paired, self.reactions, self.exclude = Path(paired), Path(reactions), exclude

    def _keep(self, t, column="key"):
        return t[~t[column].str.contains(self.exclude)].copy() if self.exclude else t.copy()

    def cohorts(self, network):
        """One row per bulk contrast: CI, input variability and gain after removal of known covariates."""
        t = pd.read_csv(self.reactions / "08_gain" / "cohorts.csv")
        t = t[(t.network == network) & (t.variant == "adjusted")]
        return self._keep(t[~t.key.str.contains(f"{SENSITIVITY}|{NOT_BULK}")])

    def pathways(self):
        t = pd.read_csv(self.reactions / "08_gain" / "pathways.csv.gz")
        return self._keep(t[(t.network == "Recon3D") & (t.variant == "adjusted") & (t.pathway != "Miscellaneous")])


def units(table, column):
    """Mean per study unit; contrasts that share individuals or controls form one unit."""
    u = table.groupby(["regime", "block"])[column].mean()
    tumor = u.index.get_level_values("regime") == "Cancer"
    return u[tumor].to_numpy(float), u[~tumor].to_numpy(float)


# ------------------------------------------------------------------ summaries
def regime_comparison(r):
    rows = []
    for network in ("Recon3D", "Human-GEM"):
        t = r.cohorts(network)
        for quantity in ("source", "gain", "source_robust", "gain_robust"):
            a, b = units(t, quantity)
            if len(a) > 1 and len(b) > 1:
                rows.append({"network": network, "quantity": quantity, **compare_units(a, b)})
    t = shift_burden(r).merge(r.cohorts("Recon3D")[["key", "block"]], on="key")
    a, b = units(t, "burden")
    if len(a) > 1 and len(b) > 1:
        rows.append({"network": "Recon3D", "quantity": "burden", **compare_units(a, b)})
    return pd.DataFrame(rows)


def pathway_meta_analysis(r):
    rows = []
    t = r.pathways()
    for name, g in t[t.key.str.startswith("TCGA")].groupby("pathway"):
        g = g[g.se > 1e-4]
        if len(g) < MIN_PROJECTS:
            continue
        mean, se, p, i2 = random_effects(g.dCI, g.se)
        up, down = ((g.q < 0.05) & (g.dCI > 0)).sum(), ((g.q < 0.05) & (g.dCI < 0)).sum()
        rows.append({"pathway": name, "projects": len(g), "dCI": mean, "se": se, "I2": i2, "up": up, "down": down, "p": p})
    out = pd.DataFrame(rows, columns=["pathway", "projects", "dCI", "se", "I2", "up", "down", "p"])
    return out.assign(q=bh_adjust(out.p)).sort_values("p")


def quadrants(r):
    """Q1 more input, stronger buffering; Q2 more, weaker; Q3 less, weaker; Q4 less, stronger."""
    t = pd.read_csv(r.reactions / "08_gain" / "pathways.csv.gz")
    t = r._keep(t[(t.network == "Recon3D") & (t.variant == "adjusted")])
    bulk = r.cohorts("Recon3D").set_index("key").regime
    t = t[t.key.isin(bulk.index)]
    t["regime"] = t.key.map(bulk)
    t["quadrant"] = np.where(t.dsource > 0, np.where(t.dCI > 0, "Q1", "Q2"), np.where(t.dCI > 0, "Q4", "Q3"))
    share = t.groupby("regime").quadrant.value_counts(normalize=True).unstack().reindex(columns=["Q1", "Q2", "Q3", "Q4"])
    share.insert(0, "pairs", t.groupby("regime").size())
    return share.fillna(0).reset_index()


def shift_burden(r):
    """Mean shift magnitude per cohort after winsorization at 2% and 98%, with PCA and Ward clustering of the shifts."""
    bulk = r.cohorts("Recon3D").set_index("key")
    t = r.pathways()
    t = t[t.key.isin(bulk.index)]

    def scaled(column):
        x = t.pivot(index="key", columns="pathway", values=column)
        v = x.values[np.isfinite(x.values)]
        lo, hi = np.percentile(v, [2, 98])
        return x.clip(lo, hi) / np.std(np.clip(v, lo, hi))

    source, ci = scaled("dsource"), scaled("dCI")
    complete = source.notna().all() & ci.notna().all()
    x = np.hstack([source.loc[:, complete], ci.loc[:, complete]])
    out = pd.DataFrame({"regime": bulk.regime[source.index], "burden": np.sqrt(source**2 + ci**2).mean(axis=1)})
    if x.shape[1] > 1 and len(x) > 2:
        u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
        out["PC1"], out["PC2"] = (u * s)[:, :2].T
        out["ward_cluster"] = fcluster(linkage(x, "ward"), 2, "maxclust")
    return out.rename_axis("key").reset_index().sort_values("burden", ascending=False)


def attenuation_models(r):
    """Least-squares fits of excess MI at the four distances, weighted by the number of pairs."""
    t = pd.read_csv(r.reactions / "11_network" / "distance_profiles.csv")
    t = t[(t.statistic == "excess_MI") & (t.variant == "raw") & (t.graph == "original") & ~t.cohort.str.startswith("META")]
    distance = np.array([2, 4, 6, 8.0])
    exponents, rates = np.linspace(-3, 4, 1401), np.linspace(-0.8, 1.5, 2301)
    rows = []
    for _, row in r._keep(t, "cohort").iterrows():
        y, n = row[LAYERS].to_numpy(float), row[["n_" + c for c in LAYERS]].to_numpy(float)
        w = n / n.sum()

        def rmse(basis):
            a = (w * y * basis).sum() / (w * basis**2).sum()
            return np.sqrt((w * (y - a * basis) ** 2).sum())

        power = [rmse(distance**-b) for b in exponents]
        rows.append(
            {
                "cohort": row.cohort,
                "samples": row["mode"],
                **{c: row[c] for c in LAYERS},
                "beta": exponents[int(np.argmin(power))],
                "rmse_constant": rmse(np.ones(4)),
                "rmse_1/L": rmse(1 / distance),
                "rmse_1/L2": rmse(1 / distance**2),
                "rmse_power": min(power),
                "rmse_exponential": min(rmse(np.exp(-k * distance)) for k in rates),
            }
        )
    return pd.DataFrame(rows)


def long_range_pairs(r):
    t = pd.read_csv(r.paired / "04_moduleB" / "longrange_pairs_counts_fractions.csv")
    t = r._keep(t[(t.graph == "original") & (t.definition == "sc_null_bh")], "Cohort")
    t = t.groupby(["Cohort", "mode"])[["count", "eligible_pairs"]].sum()
    return t.assign(percent=100 * t["count"] / t.eligible_pairs).reset_index()


def route_entropy_meta(r):
    """Meta-analysis of every isozyme set, and the same sets calibrated against matched genes (Stouffer's method)."""
    t = pd.read_csv(r.reactions / "02_cohorts" / "rules.csv.gz")
    t = r._keep(t[(t.network == "Recon3D") & t.key.str.startswith("TCGA") & t.testable.astype(bool)])
    rows = []
    for rule, g in t.groupby("rule"):
        g = g[np.isfinite(g.adj_tH) & (g.adj_tH.abs() > 1e-6)]
        if len(g) < MIN_PROJECTS:
            continue
        mean, se, p, _ = random_effects(g.adj_dH, (g.adj_dH / g.adj_tH).abs())
        rows.append({"rule": rule, "projects": len(g), "dH": mean, "se": se, "lower": int((g.adj_dH < 0).sum()), "p": p})
    out = pd.DataFrame(rows, columns=["rule", "projects", "dH", "se", "lower", "p"])
    out["q"] = bh_adjust(out.p)

    m = pd.read_csv(r.reactions / "09_switch" / "rules.csv.gz")
    m = r._keep(m[(m.family == "TCGA") & (m.variant == "adjusted") & m.ok.astype(bool)])
    m["z"] = np.sign(m.t) * stats.norm.isf(m.frac_pseudo_more_extreme.clip(lower=1 / 61) / 2)
    g = m.groupby("rule").z.agg(["size", "sum"])
    g = g[g["size"] >= MIN_PROJECTS]
    matched = pd.Series(bh_adjust(2 * stats.norm.sf((g["sum"] / np.sqrt(g["size"])).abs())), index=g.index, dtype=float)
    return out.assign(q_matched=out.rule.map(matched)).sort_values("p")


SUMMARIES = (
    regime_comparison,
    pathway_meta_analysis,
    quadrants,
    shift_burden,
    attenuation_models,
    long_range_pairs,
    route_entropy_meta,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="reactions.json")
    ap.add_argument("--out", help="output folder (default: 14_summary in the results folder of the configuration)")
    ap.add_argument("--exclude", help="regular expression of cohort keys to leave out, e.g. ccRCC")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    paired = json.loads(Path(cfg["orig_config"]).read_text())["results_dir"]
    out = Path(args.out or Path(cfg["results_dir"]) / "14_summary")
    out.mkdir(parents=True, exist_ok=True)
    results = Results(paired, cfg["results_dir"], args.exclude)
    for make in SUMMARIES:
        table = make(results)
        table.to_csv(out / f"{make.__name__}.csv", index=False, float_format="%.6g")
        print(f"{make.__name__}.csv: {len(table)} rows")


if __name__ == "__main__":
    main()

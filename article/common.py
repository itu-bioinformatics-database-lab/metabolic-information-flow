"""Paths, labels, statistics and tables shared by make_figures.py and make_tables.py."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAIRED = RESULTS / "paired_cohorts"  # written by run_pipeline.py
REACTIONS = RESULTS / "reactions"  # written by run_reactions.py and run_variability.py
ENLARGED = RESULTS / "enlarged_rosmap"  # written by run_enlarged_rosmap.py

TUMOR_PAIRED = ["breast", "ccRCC3", "ccRCC4", "coad", "pdac", "prostat"]
BRAIN_PAIRED = ["AD1", "AD2", "MCI"]
PAIRED_COHORTS = TUMOR_PAIRED + BRAIN_PAIRED
LAYERS = ["L=2", "L=4", "L=6", "L>=8"]

SHORT = {"breast": "Breast", "coad": "COAD", "pdac": "PDAC", "prostat": "Prostate"}
LABELS = {
    **SHORT,
    "coad": "COAD (atlas)",
    "AD1": "AD1 (ROSMAP)",
    "AD2": "AD2 (Mayo)",
    "MCI": "MCI (ROSMAP)",
    "ROSMAP_tx_AD": "AD, ROSMAP repl.",
    "ROSMAP_tx_MCI": "MCI, ROSMAP repl.",
    "MayoRNASeq_tx_AD": "AD, Mayo repl.",
    "MSBB_FP_AD": "AD, MSBB FP",
    "MSBB_IFG_AD": "AD, MSBB IFG",
    "MSBB_STG_AD": "AD, MSBB STG",
    "MSBB_PHG_AD": "AD, MSBB PHG",
    "GSE132903_AD": "AD, MTG (GSE132903)",
    "GSE68719_PD": "PD (GSE68719)",
    "GSE64810_HD": "HD (GSE64810)",
}
SENSITIVITY = "noSevere|ADNC$|64810_trait"  # contrasts used only as sensitivity analyses
NUCLEI = "snRNA|SEAAD"
NOT_BULK = "snRNA|SEAAD|FreshMicro|MCSA"


def label(key):
    return LABELS.get(key, key.replace("TCGA_", ""))


def is_tcga(series):
    return series.str.startswith("TCGA")


# ------------------------------------------------------------------ statistics
def bh_adjust(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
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


def cliffs_delta(a, b):
    return float(np.sign(np.subtract.outer(np.asarray(a), np.asarray(b))).mean())


def bootstrap_difference(a, b, n=20000, seed=0):
    """Cliff's delta and the Hodges-Lehmann difference with 95% bootstrap intervals over units."""
    rng = np.random.default_rng(seed)
    x, y = rng.choice(a, (n, len(a))), rng.choice(b, (n, len(b)))
    diff = x[:, :, None] - y[:, None, :]
    delta = np.sign(diff).mean(axis=(1, 2))
    shift = np.median(diff.reshape(n, -1), axis=1)
    return {
        "delta": cliffs_delta(a, b),
        "delta_lo": np.percentile(delta, 2.5),
        "delta_hi": np.percentile(delta, 97.5),
        "difference": float(np.median(np.subtract.outer(a, b))),
        "difference_lo": np.percentile(shift, 2.5),
        "difference_hi": np.percentile(shift, 97.5),
    }


# ------------------------------------------------------------------ result tables
def variability(network="Recon3D", variant="adjusted", path=REACTIONS):
    """One row per contrast: CI, input variability and gain. Sensitivity contrasts are left out."""
    t = pd.read_csv(path / "08_gain" / "cohorts.csv")
    t = t[(t.network == network) & (t.variant == variant) & ~t.key.str.contains(SENSITIVITY)].copy()
    t["label"] = t.key.map(label)
    return t


def bulk_cohorts(network="Recon3D"):
    t = variability(network)
    return t[~t.key.str.contains(NOT_BULK)].copy()


def nuclei_contrasts():
    t = variability()
    return t[t.key.str.contains(NUCLEI)].copy()


def independent_controls(t):
    """The largest contrast of every block, so that no control individual counts twice."""
    return t.sort_values("n_control", ascending=False).drop_duplicates("block")


def pathway_shifts(keys=None):
    t = pd.read_csv(REACTIONS / "08_gain" / "pathways.csv.gz")
    t = t[(t.network == "Recon3D") & (t.variant == "adjusted")]
    return t if keys is None else t[t.key.isin(keys)].copy()


def tcga_keys():
    return sorted(k for k in pathway_shifts().key.unique() if k.startswith("TCGA"))


def quadrant_shares(t):
    """Q1 more input, stronger buffering; Q2 more, weaker; Q3 less, weaker; Q4 less, stronger."""
    q = np.where(t.dsource > 0, np.where(t.dCI > 0, "Q1", "Q2"), np.where(t.dCI > 0, "Q4", "Q3"))
    return pd.Series(q).value_counts(normalize=True).reindex(["Q1", "Q2", "Q3", "Q4"]).fillna(0)


def pathway_meta_analysis():
    """CI shift of every pathway over the TCGA projects."""
    rows = []
    for name, t in pathway_shifts(tcga_keys()).groupby("pathway"):
        t = t[t.se > 1e-4]
        if len(t) < 12 or name == "Miscellaneous":
            continue
        mean, se, p, i2 = random_effects(t.dCI, t.se)
        rows.append(
            {
                "pathway": name,
                "reactions": t.n_rules.median(),
                "dCI": mean,
                "se": se,
                "I2": i2,
                "up": int(((t.q < 0.05) & (t.dCI > 0)).sum()),
                "down": int(((t.q < 0.05) & (t.dCI < 0)).sum()),
                "p": p,
            }
        )
    out = pd.DataFrame(rows)
    out["q"] = bh_adjust(out.p)
    return out.sort_values("p")


def shift_magnitude():
    """Shift magnitude D per cohort and pathway, burden B, and the scaled shifts (winsorized at 2% and 98%)."""
    t = pathway_shifts(bulk_cohorts().key)
    t = t[t.pathway != "Miscellaneous"]

    def scaled(column):
        x = t.pivot(index="key", columns="pathway", values=column)
        v = x.values[np.isfinite(x.values)]
        lo, hi = np.percentile(v, [2, 98])
        return x.clip(lo, hi) / np.std(np.clip(v, lo, hi))

    source, ci = scaled("dsource"), scaled("dCI")
    magnitude = np.sqrt(source**2 + ci**2)
    return magnitude, source, ci


def summary_reactions(network="Recon3D", adjustment="adj"):
    """Coordination and route entropy per bulk cohort."""
    t = pd.read_csv(REACTIONS / "02_cohorts" / "summary.csv")
    t = t[(t.network == network) & (t.adjustment == adjustment) & t.set.isin(["discovery", "replication"])].copy()
    t["label"] = t.key.map(label)
    return t


def distance_profiles(path=REACTIONS):
    t = pd.read_csv(path / "11_network" / "distance_profiles.csv")
    return t


def excess_mi(path=REACTIONS):
    """Mean excess mutual information at each network distance, all mapped pairs."""
    t = distance_profiles(path)
    return t[(t.statistic == "excess_MI") & (t.variant == "raw") & (t.graph == "original") & ~t.cohort.str.startswith("META")].copy()


def attenuation_models(path=REACTIONS):
    """Five attenuation models per cohort and sample set, fitted by least squares weighted by the number of pairs."""
    distance = np.array([2, 4, 6, 8.0])
    rows = []
    for _, r in excess_mi(path).iterrows():
        y = r[LAYERS].to_numpy(float)
        n = r[["n_" + c for c in LAYERS]].to_numpy(float)
        w = n / n.sum()

        def rmse(basis):
            a = (w * y * basis).sum() / (w * basis**2).sum()
            return np.sqrt((w * (y - a * basis) ** 2).sum())

        exponents, rates = np.linspace(-3, 4, 1401), np.linspace(-0.8, 1.5, 2301)
        power = [rmse(distance ** (-b)) for b in exponents]
        exponential = [rmse(np.exp(-k * distance)) for k in rates]
        rows.append(
            {
                "cohort": r.cohort,
                "mode": r["mode"],
                "beta": exponents[int(np.argmin(power))],
                "constant": rmse(np.ones(4)),
                "1/L": rmse(1 / distance),
                "1/L2": rmse(1 / distance**2),
                "power": min(power),
                "exponential": min(exponential),
            }
        )
    return pd.DataFrame(rows)


def long_range_pairs(definition="sc_null_bh", path=None):
    """Pairs at L >= 4 that pass a definition, as count and percentage of eligible pairs."""
    path = path or PAIRED / "module_b" / "longrange_pairs_counts_fractions.csv"
    t = pd.read_csv(path)
    t = t[(t.graph == "original") & (t.definition == definition)]
    t = t.groupby(["Cohort", "mode"])[["count", "eligible_pairs"]].sum()
    t["percent"] = 100 * t["count"] / t.eligible_pairs
    return t


def resampling():
    return pd.read_csv(PAIRED / "module_b" / "matched_resampling_summary.csv")


def route_entropy_rules():
    """Route-entropy shift per isozyme set and TCGA project."""
    t = pd.read_csv(REACTIONS / "02_cohorts" / "rules.csv.gz")
    return t[(t.network == "Recon3D") & is_tcga(t.key) & t.testable].copy()


def route_entropy_meta_analysis():
    rows = []
    for rule, t in route_entropy_rules().groupby("rule"):
        t = t[np.isfinite(t.adj_tH) & (t.adj_tH.abs() > 1e-6)]
        if len(t) < 12:
            continue
        mean, se, p, _ = random_effects(t.adj_dH, (t.adj_dH / t.adj_tH).abs())
        rows.append(
            {
                "rule": rule,
                "projects": len(t),
                "dH": mean,
                "se": se,
                "lower": int((t.adj_dH < 0).sum()),
                "top_share_normal": t.topshare_control.median(),
                "top_share_tumor": t.topshare_disease.median(),
                "p": p,
            }
        )
    out = pd.DataFrame(rows)
    out["q"] = bh_adjust(out.p)
    return out


def route_entropy_matched():
    """The same sets after calibration against matched non-metabolic genes (Stouffer's method)."""
    t = pd.read_csv(REACTIONS / "09_switch" / "rules.csv.gz")
    t = t[(t.family == "TCGA") & (t.variant == "adjusted") & t.ok].copy()
    t["z"] = np.sign(t.t) * stats.norm.isf(t.frac_pseudo_more_extreme.clip(lower=1 / 61) / 2)
    g = t.groupby("rule").z.agg(["size", "sum"])
    g = g[g["size"] >= 12]
    z = g["sum"] / np.sqrt(g["size"])
    return pd.Series(bh_adjust(2 * stats.norm.sf(z.abs())), index=g.index, name="q_matched")


def replication_in_nuclei():
    """Agreement of route-entropy effects between ROSMAP and SEA-AD per cell class."""
    t = pd.read_csv(REACTIONS / "09_switch" / "between_cohorts.csv")
    t = t[t.a.str.startswith("snRNA") & t.family.str.startswith("AD_")].copy()
    t["cell_class"] = t.family.str.replace("AD_", "").str.capitalize().str.replace("Opc", "OPC")
    t["region"] = np.where(t.b.str.contains("DFC"), "DFC", "MTG")
    return t


def dependency_genes():
    """Dependency effects in both networks."""
    a = pd.read_csv(REACTIONS / "05_depmap" / "genes_Recon3D.csv")
    b = pd.read_csv(REACTIONS / "05_depmap" / "genes_Human-GEM.csv")
    t = a.merge(b[["gene", "t", "q_calibrated"]], on="gene", suffixes=("", "_h"))
    t["both"] = (t.q_calibrated < 0.05) & (t.q_calibrated_h < 0.05)
    return t.sort_values("t", ascending=False)


def simulations():
    return pd.read_csv(REACTIONS / "01_calibration" / "simulations.csv.gz")


def within_sample_index():
    """The within-sample index in TCGA: log-scale (P0) and linear-scale (P3) sums of isozymes."""
    t = pd.read_csv(REACTIONS / "02_cohorts" / "audit_published_index.csv")
    t = t[is_tcga(t.key)]
    log = t[t.variant == "P0"].sort_values("median_shift").set_index("key")
    linear = t[t.variant == "P3"].set_index("key").loc[log.index]
    return log, linear

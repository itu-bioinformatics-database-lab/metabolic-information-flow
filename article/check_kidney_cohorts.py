"""Sensitivity to the two ccRCC cohorts (Supplementary Note S4).

Several regions per tumor were sampled in the study behind ccRCC3 and ccRCC4, so that their specimens are not
independent individuals. The comparison of the regimes and the distance profile are repeated without them, from the
aggregate results in results/.
"""

import numpy as np
import pandas as pd

import common as c

KIDNEY = "ccRCC"
DISTANCES = ["L=2", "L=4", "L=6", "L>=8"]
NEURO = ["AD1", "AD2", "MCI"]


def permutation_p(a, b, n=20000, seed=0):
    """Two-sided permutation test of the regime labels on the difference of the means, as in run_variability.py."""
    rng = np.random.default_rng(seed)
    x, observed = np.r_[a, b], abs(a.mean() - b.mean())
    null = np.array([(lambda p: p[: len(a)].mean() - p[len(a) :].mean())(rng.permutation(x)) for _ in range(n)])
    return ((np.abs(null) >= observed).sum() + 1) / (n + 1)


def regimes(network):
    table = c.bulk_cohorts(network)
    for name, t in (("all", table), ("without ccRCC3/4", table[~table.key.str.contains(KIDNEY)])):
        for quantity in ("source", "gain"):
            units = t.groupby(["regime", "block"])[quantity].mean()
            a, b = units["Cancer"].values, units.drop("Cancer").values
            d = c.bootstrap_difference(a, b)
            print(
                f"{network:9s} {name:17s} {quantity:6s} units {len(a)}/{len(b)}  median {np.median(a):.2f}/{np.median(b):.2f}"
                f"  positive {(a > 0).sum()}/{(b > 0).sum()}  difference {d['difference']:.2f}"
                f" [{d['difference_lo']:.2f}, {d['difference_hi']:.2f}]  delta {d['delta']:.2f}"
                f" [{d['delta_lo']:.2f}, {d['delta_hi']:.2f}]  p {permutation_p(a, b):.4f}"
            )


def distance():
    t = pd.read_csv(c.REACTIONS / "11_network" / "distance_profiles.csv")
    t = t[(t.statistic == "excess_MI") & (t.variant == "raw") & (t.graph == "original") & (t["mode"] == "disease")]
    t = t.set_index("cohort")[DISTANCES] * 1e3
    tumors = [k for k in t.index if k not in NEURO]
    for name, keys in (
        ("tumors", tumors),
        ("tumors without ccRCC3/4", [k for k in tumors if KIDNEY not in k]),
        ("neurodegeneration", NEURO),
    ):
        print(f"excess MI (1e-3 nats), {name:24s}", "  ".join(f"{k} {v:.1f}" for k, v in t.loc[keys].mean().items()))


if __name__ == "__main__":
    for network in ("Recon3D", "Human-GEM"):
        regimes(network)
    distance()

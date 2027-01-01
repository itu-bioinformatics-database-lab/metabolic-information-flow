#!/usr/bin/env python
"""Supplementary Tables S1-S26 of the article as CSV files, from the tables in results/.

python article/make_tables.py [output folder]
"""

import json
import sys
from pathlib import Path

import pandas as pd

import common as c

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else c.ROOT / "supplementary_tables"
MODES = ["disease", "control", "pooled"]


def save(number, table):
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"Table_S{number:02d}.csv", index=False, float_format="%.6g")


def short(key):
    return c.SHORT.get(key, key.replace("TCGA_", ""))


def mapping_coverage():
    t = pd.read_csv(c.PAIRED / "cohorts" / "coverage.csv")
    t["Cohort"] = t.Cohort.map(short)
    save(
        1,
        t[
            [
                "Cohort",
                "n_disease",
                "n_control",
                "raw_gene_features",
                "mapped_genes",
                "pct_of_recon_gene_entries",
                "raw_metabolite_features",
                "mapped_metabolites",
                "pct_metabolites_mapped",
            ]
        ],
    )


def variability_budgets():
    columns = [
        "label",
        "n_disease",
        "n_control",
        "CI_control",
        "CI_control_lo",
        "CI_control_hi",
        "CI_passive_control",
        "CI_control_pseudo",
        "source",
        "source_lo",
        "source_hi",
        "source_pseudo",
        "source_p_pseudo",
        "gain",
        "gain_lo",
        "gain_hi",
    ]
    names = {
        "label": "cohort",
        "CI_passive_control": "ceiling",
        "CI_control_pseudo": "CI_matched",
        "source": "input",
        "source_lo": "input_lo",
        "source_hi": "input_hi",
        "source_pseudo": "input_matched",
        "source_p_pseudo": "p_input_against_matched",
    }
    bulk = c.bulk_cohorts()
    bulk = pd.concat([bulk[bulk.regime == "Cancer"].sort_values("key"), bulk[bulk.regime != "Cancer"].sort_values("key")])
    gem = c.bulk_cohorts("Human-GEM").set_index("key").loc[bulk.key]
    save(2, bulk[columns].rename(columns=names).assign(input_HumanGEM=gem.source.values, gain_HumanGEM=gem.gain.values))
    save(3, c.nuclei_contrasts().assign(label=lambda t: t.key)[columns].rename(columns=names).sort_values("cohort"))


def regime_comparison():
    tests = pd.read_csv(c.REACTIONS / "12_tests" / "regime_tests.csv")
    tests = tests[tests.variant == "adjusted"]
    rows = []
    for r in tests.itertuples():
        units = c.bulk_cohorts(r.network).groupby(["regime", "block"])[r.quantity].mean()
        difference = c.bootstrap_difference(units["Cancer"].values, units.drop("Cancer").values)
        rows.append(
            {
                "network": r.network,
                "quantity": r.quantity,
                "median_tumor": r.median_tumor,
                "median_neurodegeneration": r.median_neuro,
                "positive_tumor": r.positive_tumor,
                "positive_neurodegeneration": r.positive_neuro,
                **difference,
                "p": r.p_permutation,
            }
        )
    t = pd.DataFrame(rows)
    save(4, t.sort_values("network", key=lambda s: s != "Recon3D", kind="stable"))


def quadrants():
    bulk = c.bulk_cohorts()
    groups = {
        "Six paired tumor cohorts": c.TUMOR_PAIRED,
        "14 TCGA projects": c.tcga_keys(),
        "Three paired AD/MCI cohorts": c.BRAIN_PAIRED,
        "All 13 neurodegenerative cohorts": bulk[bulk.regime != "Cancer"].key,
    }
    rows = []
    for name, keys in groups.items():
        t = c.pathway_shifts(keys)
        rows.append(
            {
                "set": name,
                "pairs": len(t),
                **(100 * c.quadrant_shares(t)).to_dict(),
                "CI_shift_FDR_5": int((t.q < 0.05).sum()),
                "median_dCI": t.dCI.median(),
                "median_dinput": t.dsource.median(),
            }
        )
    save(5, pd.DataFrame(rows))


def pathways():
    save(6, c.pathway_meta_analysis().head(20))
    bulk = c.bulk_cohorts().set_index("key")
    magnitude, _, _ = c.shift_magnitude()
    t = c.pathway_shifts(bulk.index).merge(magnitude.stack().rename("D").reset_index(), on=["key", "pathway"])
    t["regime"] = t.key.map(bulk.regime)
    t = (
        t.groupby(["regime", "pathway"])
        .agg(D=("D", "mean"), cohorts=("D", "size"), dinput=("dsource", "median"), dCI=("dCI", "median"))
        .reset_index()
    )
    t = t[t.cohorts >= 8].sort_values(["regime", "D"], ascending=[True, False])
    save(7, t.groupby("regime").head(10))


def distance():
    order = {k: i for i, k in enumerate(c.PAIRED_COHORTS)}
    mi = c.excess_mi().merge(c.attenuation_models(), on=["cohort", "mode"])
    mi = mi.sort_values(["mode", "cohort"], key=lambda s: s.map(order if s.name == "cohort" else MODES.index))
    save(8, mi[["mode", "cohort", "n_samples", "n_L=2"] + c.LAYERS + ["beta", "constant", "1/L", "1/L2", "power", "exponential"]])

    t = c.distance_profiles()
    t = t[t.cohort.isin(["META_tumors", "META_neurodegeneration"]) & (t["mode"] == "disease") & (t.statistic == "abs_meta_z")]
    t = t[t.variant.isin(["raw", "pc", "conditioned"])]
    save(9, t[["cohort", "variant", "graph", "n_L=2"] + c.LAYERS + ["local", "p_local", "p_slope_rewired"]])

    null, layer = c.long_range_pairs(), c.long_range_pairs("sc_cohort_layer95")
    t = null.rename(columns={"count": "above_null", "percent": "percent_above_null"})
    t["above_95th_percentile"] = layer["count"]
    save(
        10,
        t.reset_index().sort_values(
            ["Cohort", "mode"], key=lambda s: s.map(order if s.name == "Cohort" else ["pooled", "disease", "control"].index)
        ),
    )

    t = c.resampling()
    t = t[t.kind.isin(["samples_disease", "coverage_disease", "samples_pooled"])]
    t = 100 * t.pivot(index="Cohort", columns="kind", values=["frac_longrange_sig_mean", "frac_longrange_sig_std"]).loc[c.PAIRED_COHORTS]
    t.columns = [f"{kind}_{stat[-4:].strip('_')}" for stat, kind in t.columns]
    save(11, t.reset_index())


def hubs():
    t = pd.read_csv(c.PAIRED / "module_b" / "hub_genes_tumor_vs_normal_effect.csv")
    genes = ["PCK1", "ADH1A", "LIPE", "ADH1C", "HPD", "SLC12A3", "HSD11B2", "ADH1B", "GPD1", "ALDH6A1"]
    save(12, t.pivot(index="Gene", columns="Cohort", values="cohens_d_tumor_minus_normal").loc[genes, c.TUMOR_PAIRED].reset_index())


def reactionome_against_metabolome():
    a = pd.read_csv(c.PAIRED / "validation" / "concordance_summary.csv")
    b = pd.read_csv(c.PAIRED / "validation" / "pathway_level_concordance_summary.csv")
    a = a[(a.ras == "V3_gene_level") & (a.samples == "disease")]
    b = b[b.ras == "V3_gene_level"][["Cohort", "n_pathways", "rho", "p"]]
    save(
        13,
        a.merge(b, on="Cohort")[
            [
                "Cohort",
                "n_metabolites",
                "median_abs_rho",
                "null_median_abs_rho",
                "frac_p_empirical_lt_0.05",
                "frac_q_empirical_lt_0.05",
                "n_pathways",
                "rho",
                "p",
            ]
        ],
    )

    t = pd.read_csv(c.REACTIONS / "11_network" / "direct_pairs_meta.csv.gz")
    t = t[(t["mode"] == "disease") & (t.variant == "raw")]
    keys = ["gene", "name", "role"]
    one = t[t.family == "tumors_one_ccRCC"][keys + ["meta_z", "q"]]
    t = t[t.family == "tumors"].merge(one, on=keys, suffixes=("", "_one_ccRCC"))
    t = t[(t.q < 0.05) & (t.q_one_ccRCC < 0.05)].sort_values("q_one_ccRCC").head(24)
    t["role"] = t.role.map({-1: "consumes", 1: "produces", 0: "both"})
    save(14, t[keys + ["meta_z", "agreement", "q", "meta_z_one_ccRCC", "q_one_ccRCC"]])


def coordination():
    columns = ["K_control_isozyme", "K_control_isozyme_pseudo", "K_control_isozyme_p_pseudo"]
    a = c.independent_controls(c.summary_reactions()).set_index("key").sort_values("label")
    b = c.summary_reactions("Human-GEM").set_index("key").loc[a.index, columns].add_suffix("_HumanGEM")
    save(15, a[["label", "n_control"] + columns].join(b))

    t = pd.read_csv(c.REACTIONS / "10_pairs" / "isozyme_pairs.csv")
    t = t[(t.group == "control") & ~t.key.str.contains(c.SENSITIVITY)]
    t["cells"] = t.key.str.contains(c.NUCLEI)
    t["higher"] = (t.p_other < 0.05) & (t.mean_r > t.mean_r_other)
    t["higher_metabolic"] = (t.p_metabolic < 0.05) & (t.mean_r > t.mean_r_metabolic)
    save(
        16,
        t.groupby(["layer", "cells", "pairs"])
        .agg(
            sets=("key", "size"),
            r=("mean_r", "median"),
            r_other_genes=("mean_r_other", "median"),
            higher_than_other=("higher", "sum"),
            r_metabolic_genes=("mean_r_metabolic", "median"),
            higher_than_metabolic=("higher_metabolic", "sum"),
        )
        .reset_index(),
    )


def route_entropy():
    columns = ["route_median_dH", "route_pseudo_median", "route_p_pseudo"]
    a = c.summary_reactions().set_index("key")
    a = a[a.index.str.startswith("TCGA")].sort_index()
    a["lower"], a["higher"] = a.route_n_fdr_down, a.route_n_fdr - a.route_n_fdr_down
    b = c.summary_reactions("Human-GEM").set_index("key").loc[a.index, columns].add_suffix("_HumanGEM")
    save(17, a[["label", "n_rules_tested"] + columns + ["lower", "higher"]].join(b))

    t = c.route_entropy_meta_analysis().merge(c.route_entropy_matched(), on="rule")
    save(18, t[(t.q < 0.05) & (t.q_matched < 0.05)].sort_values("dH"))
    save(
        19,
        c.replication_in_nuclei()[
            [
                "cell_class",
                "region",
                "variant",
                "n_rules",
                "rho",
                "rho_pseudo",
                "rho_pseudo_lo",
                "rho_pseudo_hi",
                "p_pseudo",
                "n_strong_in_a",
                "same_sign",
                "same_sign_pseudo",
            ]
        ],
    )


def dependency_and_knockdown():
    t = c.dependency_genes()
    save(
        20,
        t[t.both][
            ["gene", "partners", "subsystem", "t", "t_null_mean", "q_calibrated", "t_h", "q_calibrated_h", "mean_share", "frac_dependent"]
        ],
    )
    t = pd.DataFrame(json.loads((c.REACTIONS / "05_depmap" / "summary.json").read_text()))
    rows = [
        "n_genes",
        "median_t",
        "median_t_pseudo",
        "p_pseudo",
        "n_selective",
        "median_t_selective",
        "p_pseudo_selective",
        "frac_t_above_2",
        "frac_pseudo_t_above_2",
        "n_fdr",
    ]
    save(21, t.loc[rows, ["Recon3D", "Human-GEM"]].rename_axis("quantity").reset_index())
    save(22, pd.read_csv(c.REACTIONS / "04_perturb" / "summary.csv"))


def benchmark_and_calibration():
    t = pd.read_csv(c.REACTIONS / "13_prep" / "benchmark_summary.csv")
    planted = t[t.with_planted_effects].drop(columns=["with_planted_effects", "any_fdr_hit"], errors="ignore")
    null = t[~t.with_planted_effects][["test", "data", "false_positive_rate"]]
    save(23, planted.merge(null, on=["test", "data"], how="left", suffixes=("", "_null")))

    sims = c.simulations()
    tests = ["p_P0", "p_P3", "ps_P0", "ps_P3", "p_global_coordination", "ps_coordination", "p_global_route", "ps_route"]
    g = sims.assign(scenario=sims.scenario.fillna("no change")).groupby("scenario")
    save(24, g[tests].agg(lambda p: 100 * (p < 0.05).mean()).assign(sets=g.size()).reset_index())

    log, linear = c.within_sample_index()
    save(
        25,
        pd.DataFrame(
            {
                "project": [short(k) for k in log.index],
                "shift": log.median_shift.values,
                "matched": log.pseudo_median.values,
                "p_label": log.p_label.values,
                "p_matched": log.p_pseudo.values,
                "shift_linear": linear.median_shift.values,
                "p_matched_linear": linear.p_pseudo.values,
            }
        ),
    )


def enlarged_rosmap():
    rows = []
    files = {"article": (c.REACTIONS, None), "enlarged": (c.ENLARGED, c.ENLARGED / "14_rosmap_large" / "longrange_pairs.csv")}
    for name, (path, pairs) in files.items():
        beta = c.attenuation_models(path).set_index(["cohort", "mode"]).beta
        mi = c.excess_mi(path).set_index(["cohort", "mode"])
        percent = c.long_range_pairs(path=pairs).percent
        for network in ("Recon3D", "Human-GEM"):
            t = c.variability(network, path=path).set_index("key")
            for key in ("AD1", "MCI"):
                r = t.loc[key]
                rows.append(
                    {
                        "cohort": key,
                        "version": name,
                        "network": network,
                        **r[
                            [
                                "n_disease",
                                "n_control",
                                "source",
                                "source_lo",
                                "source_hi",
                                "p_source",
                                "source_pseudo",
                                "gain",
                                "gain_lo",
                                "gain_hi",
                                "p_gain",
                                "CI_control",
                                "CI_passive_control",
                                "CI_control_pseudo",
                            ]
                        ],
                        "excess_MI_L2": mi.loc[(key, "disease"), "L=2"],
                        "excess_MI_L8": mi.loc[(key, "disease"), "L>=8"],
                        **{f"beta_{m}": beta[(key, m)] for m in MODES},
                        **{f"long_range_percent_{m}": percent[(key, m)] for m in MODES},
                    }
                )
    save(26, pd.DataFrame(rows).sort_values(["cohort", "network", "version"], ascending=[True, False, True]))


if __name__ == "__main__":
    for make in (
        mapping_coverage,
        variability_budgets,
        regime_comparison,
        quadrants,
        pathways,
        distance,
        hubs,
        reactionome_against_metabolome,
        coordination,
        route_entropy,
        dependency_and_knockdown,
        benchmark_and_calibration,
        enlarged_rosmap,
    ):
        make()
    print("Tables written to", OUT)

#!/usr/bin/env python
"""Figures 2-6 and S1-S2 of the article from the tables in results/.

python article/make_figures.py [output folder]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import common as c

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else c.ROOT / "figures"

TUMOR, BRAIN, CELLS, MATCHED = "#B5473C", "#2F6594", "#3F8A5F", "#B0730F"
POOLED, DISEASE, CONTROL = "#7A4B9A", "#E08A2E", "#2E9AA0"
QUADRANTS = {"Q1": "#4FA796", "Q2": "#E3A63F", "Q3": "#A98BC4", "Q4": "#8DB6DC"}
STRONGER, WEAKER = "#2E7F71", "#B0730F"
GREY, LINE = "#D3D3D3", "#999999"
LEGEND = {"frameon": False, "handletextpad": 0.4, "columnspacing": 1.0, "labelspacing": 0.35, "borderaxespad": 0.1}
DASHED, DOTTED = (0, (2, 1.3)), (0, (1, 1.2))

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
    }
)


def dot(color, marker="o", size=5, **kw):
    return Line2D([], [], ls="", color=color, marker=marker, ms=size, **kw)


def bar(color, marker="o", size=4.5, **kw):
    return Line2D([], [], lw=1.4, color=color, marker=marker, ms=size, **kw)


def letter(ax, text, dx=-0.18, dy=1.03):
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def regime_colors(regime):
    return np.where(regime == "Cancer", TUMOR, BRAIN)


# ------------------------------------------------------------------ Fig. 2
def fig_transmission():
    bulk, nuclei = c.bulk_cohorts(), c.nuclei_contrasts()
    controls = c.independent_controls(bulk).sort_values("CI_control")
    tissue, brain = controls[controls.regime == "Cancer"], controls[controls.regime != "Cancer"]
    cells = nuclei[nuclei.key.str.contains("snRNA_.*_AD|DFC") & ~nuclei.key.str.contains("vascular")].sort_values("CI_control")

    fig, (a, b, g) = plt.subplots(1, 3, figsize=(6.95, 4.7), gridspec_kw={"width_ratios": [1.15, 0.95, 0.5]}, layout="constrained")
    start, ticks = 0, []
    for t, color in ((tissue, TUMOR), (brain, BRAIN), (cells, CELLS)):
        x = np.arange(len(t)) + start
        a.vlines(x, t.CI_control, t.CI_passive_control, color=GREY, lw=2.4, zorder=1)
        a.scatter(x, t.CI_passive_control, s=20, facecolor="white", edgecolor="k", lw=0.9, zorder=3)
        a.scatter(x, t.CI_control_pseudo, s=26, marker="_", color=MATCHED, lw=1.8, zorder=4)
        a.scatter(x, t.CI_control, s=20, color=color, zorder=3)
        ticks.append(x.mean())
        start = x[-1] + 2.2
    a.set(ylabel="Canalization Index (CI) in controls", ylim=(0.12, 0.58), xlim=(-1.4, start - 0.8))
    a.set_xticks(ticks, ["Normal\ntissue", "Brain\ncontrols", "Brain cell\nclasses"])
    a.tick_params(axis="x", length=0)
    letter(a, "a", -0.2)

    order = pd.concat([bulk[bulk.regime != "Cancer"].sort_values("source"), bulk[bulk.regime == "Cancer"].sort_values("source")])
    y = np.arange(len(order)) + (order.regime == "Cancer")
    colors = regime_colors(order.regime)
    b.hlines(y, order.source_lo, order.source_hi, color=colors, lw=1.3)
    b.scatter(order.source, y, c=colors, s=18, zorder=3)
    g.hlines(y, order.gain_lo, order.gain_hi, color=colors, lw=1.3)
    g.scatter(order.gain, y, marker="D", s=15, c="white", edgecolor=colors, lw=1.2, zorder=3)
    for ax in (b, g):
        ax.axvline(0, color=LINE, lw=0.8, zorder=0)
        ax.set_ylim(-0.8, y.max() + 0.8)
        ax.tick_params(axis="y", length=0)
    b.set_yticks(y, order.label, fontsize=6.8)
    g.set_yticks(y, [])
    g.set_xlim(-0.45, 0.45)
    g.set_xticks([-0.4, -0.2, 0, 0.2, 0.4], ["\u22120.4", "", "0", "", "0.4"])
    b.set_xlabel(r"$\Delta$ input (log$_2$)")
    g.set_xlabel(r"$\Delta$ gain (log$_2$)")
    letter(b, "b", -0.68)
    letter(g, "c", -0.12)
    handles = [
        dot("k", mfc="white"),
        dot(MATCHED, "_", 8, mew=1.8),
        dot(CELLS),
        dot(TUMOR),
        dot(BRAIN),
        bar(TUMOR),
        bar(BRAIN),
        bar(TUMOR, "D", mfc="white"),
        bar(BRAIN, "D", mfc="white"),
    ]
    names = [
        "a: ceiling (independent routes)",
        "a: matched non-metabolic genes",
        "a: observed CI, brain cell classes",
        "a: observed CI, normal tissue",
        "a: observed CI, brain controls",
        "b: input, tumors (95% interval)",
        "b: input, brain disease (95% interval)",
        "c: gain, tumors (95% interval)",
        "c: gain, brain disease (95% interval)",
    ]
    fig.legend(handles, names, loc="outside upper center", ncols=3, **LEGEND)
    save(fig, "Fig2")


# ------------------------------------------------------------------ Fig. 3
def fig_state_space():
    bulk = c.bulk_cohorts()
    tumors = c.pathway_shifts(bulk[bulk.regime == "Cancer"].key)
    brain = c.pathway_shifts(bulk[bulk.regime != "Cancer"].key)
    x0, x1, y0, y1 = -3.2, 4.6, -0.72, 0.72

    fig, (a, b, d) = plt.subplots(1, 3, figsize=(6.95, 2.85), gridspec_kw={"width_ratios": [1.2, 0.62, 0.95]}, layout="constrained")
    for name, box in {"Q1": (0, 0, x1, y1), "Q2": (0, y0, x1, -y0), "Q3": (x0, y0, -x0, -y0), "Q4": (x0, 0, -x0, y1)}.items():
        a.add_patch(Rectangle(box[:2], *box[2:], fc=QUADRANTS[name], alpha=0.22, lw=0, zorder=0))
        right, top = name in ("Q1", "Q2"), name in ("Q1", "Q4")
        a.text(x1 - 0.15 if right else x0 + 0.15, 0.65 if top else -0.65, name, ha="right" if right else "left", va="center")
    a.scatter(tumors.dsource, tumors.dCI, s=6, color=TUMOR, alpha=0.45, lw=0, zorder=2)
    a.scatter(brain.dsource, brain.dCI, s=8, marker="^", color=BRAIN, alpha=0.55, lw=0, zorder=3)
    a.axhline(0, color="k", lw=0.7)
    a.axvline(0, color="k", lw=0.7)
    a.set(xlim=(x0, x1), ylim=(y0, y1), xlabel=r"$\Delta$ input variability (log$_2$)", ylabel=r"$\Delta$CI")
    letter(a, "a", -0.24)

    bottom = np.zeros(2)
    shares = pd.DataFrame({"tumor": c.quadrant_shares(tumors), "brain": c.quadrant_shares(brain)}) * 100
    for name, row in shares.iterrows():
        b.bar([0, 1], row, bottom=bottom, color=QUADRANTS[name], edgecolor="white", lw=1, width=0.78)
        for i in (0, 1):
            b.text(i, bottom[i] + row.iloc[i] / 2 - 0.4, f"{row.iloc[i]:.0f}%", ha="center", va="center", fontsize=7)
        bottom += row.values
    b.set_xticks([0, 1], ["Tumors", "Brain\ndisease"])
    b.set(ylabel="Pathway\u2013cohort pairs (%)", ylim=(0, 100))
    b.tick_params(axis="x", length=0)
    letter(b, "b", -0.52)

    names = {
        "Glyoxylate and dicarboxylate metabolism": "Glyoxylate,\ndicarboxylate",
        "Methionine and cysteine metabolism": "Methionine,\ncysteine",
        "Starch and sucrose metabolism": "Starch, sucrose",
    }
    meta = c.pathway_meta_analysis()
    meta = meta[meta.q < 0.05].sort_values("dCI")
    for y, r in enumerate(meta.itertuples()):
        d.errorbar(r.dCI, y, xerr=1.96 * r.se, fmt="o", ms=5, color=STRONGER if r.dCI > 0 else WEAKER, lw=1.4)
    d.axvline(0, color=LINE, lw=0.8)
    d.set_yticks(range(len(meta)), [names.get(p, p.replace(" metabolism", "")) for p in meta.pathway])
    d.set(xlabel=r"$\Delta$CI, 14 TCGA projects", ylim=(-0.6, len(meta) - 0.4))
    d.tick_params(axis="y", length=0)
    letter(d, "c", -0.6)
    fig.legend(
        [dot(TUMOR), dot(BRAIN, "^")] + [Patch(fc=v) for v in QUADRANTS.values()] + [bar(STRONGER), bar(WEAKER)],
        [
            "Tumor pathways",
            "Brain disease pathways",
            "Q1: more input, stronger buffering",
            "Q2: more input, weaker buffering",
            "Q3: less input, weaker buffering",
            "Q4: less input, stronger buffering",
            "Stronger (95% interval)",
            "Weaker (95% interval)",
        ],
        loc="outside upper center",
        ncols=4,
        **{**LEGEND, "fontsize": 7.2, "columnspacing": 0.9, "handlelength": 1.4},
    )
    save(fig, "Fig3")


# ------------------------------------------------------------------ Fig. 4
def fig_burden():
    bulk = c.bulk_cohorts().set_index("key")
    magnitude, source, ci = c.shift_magnitude()
    burden = magnitude.mean(axis=1).sort_values()

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.95, 3.95), gridspec_kw={"width_ratios": [1.05, 1]}, layout="constrained")
    a.barh(range(len(burden)), burden, color=regime_colors(bulk.regime[burden.index]), height=0.72)
    a.set_yticks(range(len(burden)), bulk.label[burden.index], fontsize=6.9)
    a.set(xlabel="Global shift burden $B$", ylim=(-0.7, len(burden) - 0.3))
    a.tick_params(axis="y", length=0)
    letter(a, "a", -0.5)

    complete = source.notna().all() & ci.notna().all()
    x = np.hstack([source.loc[:, complete], ci.loc[:, complete]])
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    scores, explained = u * s, 100 * s**2 / (s**2).sum()
    tumor = (bulk.regime[source.index] == "Cancer").values
    b.scatter(*scores[tumor, :2].T, s=26, color=TUMOR, edgecolor="white", lw=0.4, zorder=3)
    b.scatter(*scores[~tumor, :2].T, s=30, marker="^", color=BRAIN, edgecolor="white", lw=0.4, zorder=3)
    offsets = {
        "TCGA_LIHC": (-18, 7),
        "TCGA_LUAD": (-9, 6),
        "TCGA_LUSC": (-24, -11),
        "ccRCC4": (-6, 6),
        "AD2": (-7, 7),
        "MCI": (4, 3),
        "TCGA_KICH": (4, 3),
        "TCGA_UCEC": (-30, -3),
    }
    for key, offset in offsets.items():
        i = list(source.index).index(key)
        b.annotate(bulk.label[key].split(" ")[0], scores[i, :2], xytext=offset, textcoords="offset points", fontsize=7)
    b.axhline(0, color="#CCCCCC", lw=0.7, zorder=0)
    b.axvline(0, color="#CCCCCC", lw=0.7, zorder=0)
    b.set(xlabel=f"PC1 ({explained[0]:.0f}% of variance)", ylabel=f"PC2 ({explained[1]:.0f}% of variance)")
    b.margins(0.12)
    letter(b, "b", -0.17)
    fig.legend(
        [Patch(fc=TUMOR), Patch(fc=BRAIN), dot(TUMOR), dot(BRAIN, "^")],
        ["Burden, tumor cohorts", "Burden, brain disease cohorts", "Tumor cohort", "Brain disease cohort"],
        loc="outside upper center",
        ncols=4,
        **LEGEND,
    )
    save(fig, "Fig4")


# ------------------------------------------------------------------ Fig. 5
def fig_distance():
    distance = np.array([2, 4, 6, 8])
    fig, ((a, b), (d, e)) = plt.subplots(2, 2, figsize=(6.95, 4.05), layout="constrained")
    above = {"loc": "lower center", "bbox_to_anchor": (0.5, 1.0), "ncols": 2, **LEGEND}

    mi = c.excess_mi()
    mi = mi[mi["mode"] == "disease"].set_index("cohort")
    for keys, color, marker in ((c.TUMOR_PAIRED, TUMOR, "o"), (c.BRAIN_PAIRED, BRAIN, "^")):
        y = 1e3 * mi.loc[keys, c.LAYERS].to_numpy(float)
        a.plot(distance, y.T, color=color, lw=0.8, alpha=0.4)
        a.plot(distance, y.mean(0)[0] * (2 / distance) ** 2, color=color, lw=1.4, ls=DASHED)
        a.plot(distance, y.mean(0), color=color, marker=marker, ms=5.5, lw=2.2)
    a.set_xticks(distance, ["2", "4", "6", "\u22658"])
    a.set(xlabel="Network distance $L$", ylabel="Excess MI (10$^{-3}$ nats)", ylim=(0, 40))
    a.legend(
        [
            Line2D([], [], marker="o", color=TUMOR, lw=2.2),
            Line2D([], [], marker="^", color=BRAIN, lw=2.2),
            Line2D([], [], color="#777777", lw=0.9),
            Line2D([], [], color="#444444", lw=1.4, ls=DASHED),
        ],
        ["Tumors, mean", "Brain disease, mean", "Single cohorts", "Predicted by 1/$L^2$"],
        **above,
    )
    letter(a, "a", -0.17, 1.1)

    position = {"disease": 0, "control": 1, "pooled": 2}
    marks = {k: dict(color=TUMOR, marker="o") if k in c.TUMOR_PAIRED else dict(color=BRAIN, marker="^") for k in c.PAIRED_COHORTS}
    for r in c.attenuation_models().itertuples():
        b.scatter(
            position[r.mode] + (c.PAIRED_COHORTS.index(r.cohort) - 4) * 0.07,
            r.beta,
            s=26,
            edgecolor="white",
            lw=0.4,
            zorder=3,
            **marks[r.cohort],
        )
    b.axhline(2, color="#444444", lw=1.4, ls=DASHED)
    b.axhline(0, color=LINE, lw=1)
    b.set_xticks([0, 1, 2], ["Disease\nsamples", "Control\nsamples", "Pooled\nsamples"])
    b.set(ylabel=r"Fitted exponent $\beta$", ylim=(-1, 2.3), xlim=(-0.5, 2.5))
    b.legend(
        [dot(TUMOR), dot(BRAIN, "^"), Line2D([], [], color=LINE, lw=1), Line2D([], [], color="#444444", lw=1.4, ls=DASHED)],
        ["Tumor cohort", "Brain disease cohort", r"No attenuation ($\beta$=0)", r"Inverse square ($\beta$=2)"],
        **above,
    )
    letter(b, "b", -0.17, 1.1)

    pairs = c.long_range_pairs().percent
    rows = np.arange(9)[::-1]
    for mode, color, marker, shift in (("pooled", POOLED, "o", 0.22), ("disease", DISEASE, "s", 0), ("control", CONTROL, "D", -0.22)):
        v = np.array([pairs.get((k, mode), np.nan) for k in c.PAIRED_COHORTS])
        d.hlines(rows + shift, 0, np.nan_to_num(v), color=color, lw=2.4)
        d.scatter(v, rows + shift, s=20, marker=marker, color=color, zorder=3, clip_on=False)
    d.set_yticks(rows, [c.SHORT.get(k, k) for k in c.PAIRED_COHORTS])
    d.set(xlabel="Long-range pairs beyond their null (%)", xlim=(-1.5, 92), ylim=(-0.6, 8.6))
    d.tick_params(axis="y", length=0)
    d.legend(
        [bar(POOLED), bar(DISEASE, "s"), bar(CONTROL, "D")], ["Pooled samples", "Disease samples only", "Control samples only"], **above
    )
    letter(d, "c", -0.22, 1.1)

    t = c.resampling().set_index(["kind", "Cohort"])
    for j, kind in enumerate(("samples_disease", "coverage_disease", "samples_pooled")):
        for i, k in enumerate(c.PAIRED_COHORTS):
            if (kind, k) in t.index:
                r = 100 * t.loc[(kind, k), ["frac_longrange_sig_mean", "frac_longrange_sig_std"]]
                e.errorbar(j + (i - 4) * 0.075, r.iloc[0], yerr=r.iloc[1], ms=5, mec="white", mew=0.4, lw=1.1, **marks[k])
    e.axhline(5, color="#444444", lw=1.4, ls=DOTTED)
    e.set_xticks([0, 1, 2], ["24 disease\nsamples", "141\nmetabolites", "35 pooled\nsamples"])
    e.set(ylabel="Pairs at $p$<0.05 (%)", ylim=(0, 90), xlim=(-0.5, 2.5))
    e.legend(
        [bar(TUMOR), bar(BRAIN, "^"), Line2D([], [], color="#444444", lw=1.4, ls=DOTTED)],
        ["Tumor cohort (bar: SD)", "Brain disease cohort (bar: SD)", "Chance (5%)"],
        **above,
    )
    letter(e, "d", -0.19, 1.1)
    for ax in (b, e):
        ax.tick_params(axis="x", length=0)
    save(fig, "Fig5")


# ------------------------------------------------------------------ Fig. 6
RECURRENT_SETS = {
    "or(LDHA,LDHB,LDHD)": "LDHA/B/D",
    "or(TK1,TK2)": "TK1/2",
    "or(ADH1A,ADH1B,ADH1C,ADH4,ADH5,ADH6,ADH7,ADHFE1)": "ADH family",
    "or(ACOT1,ACOT11,ACOT13,ACOT7)": "ACOT1/7/11/13",
    "or(SHMT1,SHMT2)": "SHMT1/2",
    "or(HK1,HK2,HK3)": "HK1/2/3",
    "or(SDS,SDSL)": "SDS/SDSL",
    "or(HAGH,HAGHL)": "HAGH/HAGHL",
}
SYNTHETIC_LETHAL = ["CDS2", "ENO1"]


def fig_redundancy():
    fig, ((a, b), (d, e)) = plt.subplots(2, 2, figsize=(6.95, 4.85), gridspec_kw={"width_ratios": [1, 1.08]}, layout="constrained")

    t = c.summary_reactions()
    t = t[c.is_tcga(t.key)].sort_values("route_median_dH")
    y = np.arange(len(t))[::-1]
    a.hlines(y, t.route_pseudo_median, t.route_median_dH, color=GREY, lw=2.4)
    a.scatter(t.route_pseudo_median, y, s=48, marker="|", color=MATCHED, lw=2, zorder=3)
    a.scatter(t.route_median_dH, y, s=26, c=np.where(t.route_p_pseudo < 0.05, TUMOR, "white"), edgecolor=TUMOR, lw=1.2, zorder=4)
    a.axvline(0, color=LINE, lw=0.8)
    a.set_yticks(y, t.label)
    a.set_xlabel(r"Median $\Delta$ route entropy (bits)")
    a.legend(
        [dot(TUMOR), dot(TUMOR, mfc="white", mew=1.2), dot(MATCHED, "|", 7, mew=2)],
        ["Metabolic genes, $p$<0.05 against matched", "Metabolic genes, not significant", "Matched non-metabolic genes"],
        loc="lower left",
        bbox_to_anchor=(-0.1, 1.0),
        **LEGEND,
    )
    letter(a, "a", -0.2, 1.13)

    rules, meta = c.route_entropy_rules(), c.route_entropy_meta_analysis().set_index("rule")
    for i, rule in enumerate(RECURRENT_SETS):
        y, r = len(RECURRENT_SETS) - 1 - i, meta.loc[rule]
        v = np.sort(rules[rules.rule == rule].adj_dH)
        color = POOLED if r.dH < 0 else DISEASE
        b.scatter(v, y + (np.arange(len(v)) % 3 - 1) * 0.2, s=13, color=color, alpha=0.45, lw=0)
        b.errorbar(r.dH, y, xerr=1.96 * r.se, fmt="D", ms=5.5, color=color, mec="k", mew=0.6, lw=2, zorder=4)
    b.axvline(0, color=LINE, lw=0.8)
    b.set_yticks(range(len(RECURRENT_SETS))[::-1], RECURRENT_SETS.values(), style="italic")
    b.set_xlabel(r"$\Delta$ route entropy, tumor minus normal (bits)")
    b.legend(
        [
            bar(POOLED, "D", mec="k", mew=0.6),
            bar(DISEASE, "D", mec="k", mew=0.6),
            (dot(POOLED, size=4, alpha=0.45), dot(DISEASE, size=4, alpha=0.45)),
        ],
        ["More concentrated in tumors (mean, 95% interval)", "More evenly spread in tumors (mean, 95% interval)", "Single TCGA projects"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
        loc="lower left",
        bbox_to_anchor=(-0.2, 1.0),
        **LEGEND,
    )
    letter(b, "b", -0.33, 1.13)

    t = c.replication_in_nuclei()
    t = t[t.variant == "adjusted"]
    y = np.arange(len(t))[::-1]
    d.hlines(y, t.rho_pseudo_lo, t.rho_pseudo_hi, color="#E9D3AE", lw=7)
    d.scatter(t.rho_pseudo, y, s=50, marker="|", color=MATCHED, lw=2, zorder=3)
    d.scatter(t.rho, y, s=28, color=BRAIN, edgecolor="white", lw=0.4, zorder=4)
    d.axvline(0, color=LINE, lw=0.8)
    d.set_yticks(y, t.cell_class + ", " + t.region)
    d.set_xlabel("ROSMAP\u2013SEA-AD agreement ($\\rho$)")
    d.legend(
        [dot(BRAIN), dot(MATCHED, "|", 7, mew=2), Patch(fc="#E9D3AE")],
        ["Metabolic genes", "Matched non-metabolic genes, median", "Matched non-metabolic genes, 95% range"],
        loc="lower left",
        bbox_to_anchor=(-0.3, 1.0),
        **LEGEND,
    )
    letter(d, "c", -0.46, 1.13)
    for ax in (a, b, d):
        ax.tick_params(axis="y", length=0)

    t = c.dependency_genes()
    t = t[t.both].head(16).reset_index(drop=True)
    known = t.gene.isin(SYNTHETIC_LETHAL)
    e.vlines(t.index, t.t_null_mean, t.t, color=GREY, lw=2.4)
    e.scatter(t.index, t.t_null_mean, s=48, marker="_", color=MATCHED, lw=2, zorder=3)
    e.scatter(t.index[~known], t.t[~known], s=28, color=CONTROL, zorder=4)
    e.scatter(t.index[known], t.t[known], s=75, marker="*", color=TUMOR, zorder=5)
    e.axhline(0, color=LINE, lw=0.8)
    e.set_xticks(t.index, t.gene, rotation=60, ha="right", rotation_mode="anchor", style="italic")
    e.set(ylabel="Protection by partners ($t$)", ylim=(-2.5, 25))
    e.legend(
        [dot(TUMOR, "*", 8), dot(CONTROL), dot(MATCHED, "_", 8, mew=2)],
        ["Actual partners, published synthetic-lethal pair", "Actual partners, other genes", "Matched genes as partners"],
        loc="lower left",
        bbox_to_anchor=(-0.1, 1.0),
        **LEGEND,
    )
    letter(e, "d", -0.24, 1.13)
    save(fig, "Fig6")


# ------------------------------------------------------------------ Supplementary figures
def fig_within_sample_index():
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(6.95, 3.25), gridspec_kw={"width_ratios": [0.95, 1, 1.1]}, layout="constrained")
    v = pd.read_csv(c.PAIRED / "module_a" / "pathway_shifts_V0.csv").mean_CI_ctrl
    counts = np.histogram(v[np.isfinite(v)], [-1e9, -10, -1, 0, 1.01])[0]
    a.bar(range(4), counts, color=["#C2614F", "#D98A78", "#EBB9AD", CONTROL], width=0.8)
    for i, n in enumerate(counts):
        a.text(i, n + 4, str(n), ha="center", fontsize=7.5)
    a.set_xticks(range(4), ["<\u221210", "\u221210\nto \u22121", "\u22121\nto 0", "0\nto 1"])
    a.tick_params(axis="x", length=0)
    a.set(xlabel="Within-sample index", ylabel="Pathway\u2013cohort pairs", ylim=(0, 290))
    a.legend(
        [Patch(fc="#C2614F"), Patch(fc=CONTROL)],
        ["Negative (expansion)", "Positive (compression)"],
        loc="lower left",
        bbox_to_anchor=(-0.12, 1.0),
        **LEGEND,
    )
    letter(a, "a", -0.28, 1.1)

    sims = c.simulations()
    sims["scenario"] = sims.scenario.fillna("none")
    scenarios = {"none": "No\nchange", "depth_down": "Depth\nlower", "variance_up": "Variance\nhigher", "mean_spread": "Means\nspread"}
    y = np.arange(4)[::-1]
    for shift, column, color, name in (
        (0.2, "p_P0", DISEASE, "Within-sample index"),
        (-0.2, "p_global_coordination", BRAIN, "Coordination (this work)"),
    ):
        b.barh(y + shift, [100 * (sims[sims.scenario == s][column] < 0.05).mean() for s in scenarios], height=0.37, color=color, label=name)
    b.axvline(5, color="#444444", lw=1.4, ls=DOTTED, label="Expected by chance (5%)")
    b.set_yticks(y, scenarios.values())
    b.set_xlabel("Simulations flagged (%)")
    b.legend(loc="lower left", bbox_to_anchor=(-0.3, 1.0), **LEGEND)
    letter(b, "b", -0.48, 1.1)

    log, linear = c.within_sample_index()
    y = np.arange(len(log))[::-1]
    d.scatter(log.pseudo_median, y, s=48, marker="|", color=MATCHED, lw=2, label="Matched genes, log-scale sum")
    d.scatter(log.median_shift, y, s=24, color=DISEASE, zorder=3, label="Metabolic genes, log-scale sum")
    d.scatter(linear.median_shift, y, s=24, marker="D", color=BRAIN, zorder=3, label="Metabolic genes, linear-scale sum")
    d.axvline(0, color=LINE, lw=0.8, zorder=0)
    d.set_yticks(y, [c.label(k) for k in log.index])
    d.set_xlabel("Median shift of the index")
    d.legend(loc="lower left", bbox_to_anchor=(-0.3, 1.0), **LEGEND)
    letter(d, "c", -0.42, 1.1)
    for ax in (b, d):
        ax.tick_params(axis="y", length=0)
    save(fig, "FigS1")


def fig_coordination():
    t = c.independent_controls(c.summary_reactions()).sort_values("K_control_isozyme")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    ax.hlines(y, t.K_control_isozyme_pseudo, t.K_control_isozyme, color=GREY, lw=2.4)
    ax.scatter(t.K_control_isozyme_pseudo, y, s=48, marker="|", color=MATCHED, lw=2, zorder=3)
    ax.scatter(t.K_control_isozyme, y, s=26, c=regime_colors(t.regime), zorder=4)
    ax.axvline(0, color=LINE, lw=0.8)
    ax.set_yticks(y, t.label)
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="Coordination of routes in controls, $K$ (log$_2$)", ylim=(-0.7, len(t) - 0.3))
    fig.legend(
        [dot(TUMOR), dot(BRAIN), dot(MATCHED, "|", 7, mew=2)],
        ["Isozymes, normal tissue", "Isozymes, brain controls", "Matched non-metabolic genes"],
        loc="outside upper center",
        ncols=2,
        **LEGEND,
    )
    save(fig, "FigS2")


if __name__ == "__main__":
    for draw in (fig_transmission, fig_state_space, fig_burden, fig_distance, fig_redundancy, fig_within_sample_index, fig_coordination):
        draw()
    print("Figures written to", OUT)

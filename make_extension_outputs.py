#!/usr/bin/env python
"""Fig. 4, Fig. S12 and Supplementary Tables S16-S20 from the extension and SEA-AD results.

Usage:  python make_extension_outputs.py --results results/extension --seaad results/seaad --out paper_outputs
Reads the files written by run_extension.py and run_seaad.py (copied to results/extension and
results/seaad) and writes Fig4.png, FigS12.png, supp_tables_ext.tex and supp_tables_seaad.tex.
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from scipy.stats import norm  # noqa: E402

CANCER_C, NEURO_C, SEAAD_C = "#B2182B", "#2166AC", "#1B7837"
CLASSES = ["excitatory", "inhibitory", "astrocyte", "oligodendrocyte", "opc", "microglia"]
SHORT = {"excitatory": "Exc. neurons", "inhibitory": "Inh. neurons", "astrocyte": "Astrocytes",
         "oligodendrocyte": "Oligodendro.", "opc": "OPCs", "microglia": "Microglia", "vascular": "Vascular cells"}
LONG = {"excitatory": "Excitatory neurons", "inhibitory": "Inhibitory neurons", "astrocyte": "Astrocytes",
        "oligodendrocyte": "Oligodendrocytes", "opc": "OPCs", "microglia": "Microglia", "vascular": "Vascular cells"}


def fnum(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}".replace("-", "$-$")


def fp(p):
    if pd.isna(p):
        return "--"
    if p < 1e-4:
        return f"$<10^{{{int(math.floor(math.log10(p))) + 1}}}$"
    if p < 0.001:
        return "$<10^{-3}$"
    return f"{p:.2g}" if p < 0.1 else f"{p:.2f}"


def wald_ci(est, p):
    z = norm.isf(np.clip(p, 1e-300, 1) / 2)
    se = np.abs(est) / np.where(z > 0, z, np.nan)
    return est - 1.96 * se, est + 1.96 * se


def figure4(s, tr, path, sea=None):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400})
    b = s[s.set.isin(["discovery", "replication"])].copy()

    def grp(r):
        if r.regime == "Cancer":
            return 0 if r.set == "discovery" else 1
        if r.set == "discovery":
            return 2
        return 4 if str(r.study).startswith("GSE") else 3
    b["grp"] = b.apply(grp, axis=1)
    fig = plt.figure(figsize=(7.2, 3.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.1], wspace=0.75, bottom=0.29, top=0.88)
    ax = fig.add_subplot(gs[0])
    rng = np.random.default_rng(3)
    for gi in range(5):
        g = b[b.grp == gi]
        c = CANCER_C if gi < 2 else NEURO_C
        x = gi + rng.uniform(-0.17, 0.17, len(g))
        ax.vlines(x, g.median_dCI_ci_lo, g.median_dCI_ci_hi, color=c, lw=0.6, alpha=0.6)
        ax.scatter(x, g.median_dCI, s=14, color=c, edgecolor="white", lw=0.3, zorder=3)
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_ylim(-3.5, 8)
    ax.set_yticks([-1, -0.1, 0, 0.1, 1])
    ax.set_yticklabels(["−1", "−0.1", "0", "0.1", "1"])
    ax.set_xticks(range(5))
    ax.set_xticklabels(["Tumor disc.", "TCGA", "AD/MCI disc.", "AMP-AD", "GEO"], rotation=35, ha="right",
                       rotation_mode="anchor")
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylabel(r"median $\Delta$CI per cohort (95% CI)")
    ax.set_title("Bulk: tumors positive,\nbrain null or negative", loc="left")
    ax2 = fig.add_subplot(gs[1])
    S2 = s[s.set == "celltype"].set_index("key")
    series = [("snRNA_{}_AD", "o", NEURO_C, True), ("snRNA_{}_MCI", "o", NEURO_C, False)]
    if sea is not None:
        series += [("SEAAD_DFC_{}_Dementia", "D", SEAAD_C, True), ("SEAAD_MTG_{}_Dementia", "D", SEAAD_C, False)]
    S2 = pd.concat([S2, sea.set_index("key")]) if sea is not None else S2
    offs = np.linspace(-0.3, 0.3, len(series))
    missing = {}
    for (pat, mk, col, filled), off in zip(series, offs):
        for i, c in enumerate(CLASSES):
            key = pat.format(c)
            if key not in S2.index:
                missing.setdefault(i, []).append(off)
                continue
            r = S2.loc[key]
            ax2.hlines(i + off, r.median_dCI_ci_lo, r.median_dCI_ci_hi, color=col, lw=0.8)
            ax2.scatter(r.median_dCI, i + off, marker=mk, s=14 if mk == "D" else 16, facecolor=col if filled else "white",
                        edgecolor=col, lw=0.8, zorder=3)
    for i, o in missing.items():
        ax2.text(0.008, i + np.mean(o), "n.a.", fontsize=6, color=SEAAD_C, ha="left", va="center")
    ax2.axvline(0, color="0.4", lw=0.6)
    ax2.set_yticks(range(6))
    ax2.set_yticklabels([SHORT[c] for c in CLASSES])
    ax2.set_ylim(len(CLASSES) - 0.45, -0.55)
    ax2.set_xlim(-0.08, 0.32)
    ax2.set_xticks([0, 0.1, 0.2, 0.3])
    ax2.set_xlabel(r"median $\Delta$CI (95% CI)")
    ax2.set_title("Within cells: neurons\nup in both cohorts" if sea is not None else "Within cells: positive\nin neurons", loc="left")
    ax3 = fig.add_subplot(gs[2])
    T = tr[(tr.score == "CS") & (tr.adjustment == "covariates")]
    rows = [("MSBB_FP_traits", "MSBB FP"), ("MSBB_IFG_traits", "MSBB IFG"), ("MSBB_PHG_traits", "MSBB PHG"),
            ("MSBB_STG_traits", "MSBB STG"), ("ROSMAP_bulk_traits", "ROSMAP DLPFC")] + \
        [(f"snRNA_{c}_traits", SHORT[c]) for c in CLASSES]
    yy, yt, yl = 0, [], []
    for key, lab in rows:
        for trait, off, mk in (("cerad_severity", -0.15, "o"), ("braak", 0.15, "s")):
            r = T[(T.Cohort == key) & (T.trait == trait)].iloc[0]
            lo, hi = wald_ci(r.estimate, r.p)
            ax3.hlines(yy + off, lo, hi, color=NEURO_C, lw=0.8)
            ax3.scatter(r.estimate, yy + off, marker=mk, s=15, facecolor=NEURO_C if r.q < 0.05 else "white",
                        edgecolor=NEURO_C, lw=0.8, zorder=3)
        yt.append(yy)
        yl.append(lab)
        yy += 1.7 if key == "ROSMAP_bulk_traits" else 1
    ax3.axvline(0, color="0.4", lw=0.6)
    ax3.set_yticks(yt)
    ax3.set_yticklabels(yl)
    ax3.invert_yaxis()
    ax3.set_xlim(-0.62, 0.42)
    ax3.set_xticks([-0.5, -0.25, 0, 0.25])
    ax3.set_xlabel("association with pathology (rank slope)")
    ax3.set_title("Pathology: bulk CI falls,\nneuronal CI rises", loc="left")
    tf = blended_transform_factory(ax3.transAxes, ax3.transData)
    for (y0, y1), lab in (((yt[0], yt[4]), "bulk"), ((yt[5], yt[-1]), "cell types")):
        ax3.plot([1.03, 1.03], [y0 - 0.3, y1 + 0.3], color="0.45", lw=0.8, transform=tf, clip_on=False)
        ax3.text(1.07, (y0 + y1) / 2, lab, transform=tf, rotation=270, ha="left", va="center", fontsize=7, color="0.35")
    mk = dict(ls="", markersize=5, markeredgewidth=0.8)
    legends = (
        (ax, [Line2D([], [], marker="o", color=CANCER_C, label="tumor", **mk),
              Line2D([], [], marker="o", color=NEURO_C, label="neurodegeneration", **mk)]),
        (ax2, [Line2D([], [], marker="o", mfc=NEURO_C, mec=NEURO_C, label="ROSMAP AD", **mk),
               Line2D([], [], marker="o", mfc="white", mec=NEURO_C, label="ROSMAP MCI", **mk)] +
              ([Line2D([], [], marker="D", mfc=SEAAD_C, mec=SEAAD_C, label="SEA-AD DFC", markersize=4.3, ls="", markeredgewidth=0.8),
                Line2D([], [], marker="D", mfc="white", mec=SEAAD_C, label="SEA-AD MTG", markersize=4.3, ls="", markeredgewidth=0.8)]
               if sea is not None else [])),
        (ax3, [Line2D([], [], marker="o", mfc="white", mec=NEURO_C, label="CERAD", **mk),
               Line2D([], [], marker="s", mfc="white", mec=NEURO_C, label="Braak", **mk),
               Line2D([], [], marker="o", mfc=NEURO_C, mec=NEURO_C, label="q < 0.05", **mk)]))
    for a_, handles in legends:   # legends below the panels, outside the plotting areas
        pos = a_.get_position()
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=((pos.x0 + pos.x1) / 2, 0.015),
                   ncol=2 if len(handles) == 4 else len(handles),
                   handletextpad=0.15, columnspacing=0.7, borderaxespad=0.0, frameon=False)
    for a, letter, dx in ((ax, "a", -0.34), (ax2, "b", -0.62), (ax3, "c", -0.66)):
        a.text(dx, 1.02, letter, transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom")
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def tables(s, tr, sn, sv, st, pr, path):
    L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize",
         r"\caption{Further bulk cohorts (variant V4; Supplementary Note~S3). Columns as in Table~S15.}",
         r"\label{tab:S16}", r"\begin{tabular}{lrrrcr}", r"\toprule",
         r"Cohort & $n$ & sig. & median $\Delta CI$ & 95\% CI & $p$ \\", r"\midrule"]
    lab = {"TCGA_BLCA": "TCGA-BLCA", "GSE33000_AD": "GSE33000 AD (PFC)", "GSE132903_AD": "GSE132903 AD (MTG)",
           "GSE33000_HD": "GSE33000 HD (PFC)", "GSE64810_HD": "GSE64810 HD (PFC)", "GSE68719_PD": "GSE68719 PD (PFC)"}
    S = s.set_index("key")
    for k, nm in lab.items():
        if k in S.index:
            r = S.loc[k]
            L.append(f"{nm} & {int(r.n_disease)}/{int(r.n_control)} & {int(r.n_sig_bh)}/{int(r.n_pathways)} & "
                     f"{fnum(r.median_dCI)} & [{fnum(r.median_dCI_ci_lo)}, {fnum(r.median_dCI_ci_hi)}] & {fp(r.p_wilcoxon_dCI)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    L += [r"\begin{table*}[!htbp]", r"\centering", r"\scriptsize", r"\caption{Cell-type-resolved shifts (Supplementary Note~S3).}",
          r"\label{tab:S17}", r"\setlength{\tabcolsep}{3pt}\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrrcrcccr}", r"\toprule",
          r"Class & Contrast & $n$ & sig. & median $\Delta CI$ & 95\% CI & $p$ & median coef. & positive & FDR$<$0.05 & $\Delta$nuclei ($p$) \\",
          r"\midrule"]
    for c in CLASSES + ["vascular"]:
        for con in ("AD", "MCI"):
            k = f"snRNA_{c}_{con}"
            if k not in S.index:
                continue
            r = S.loc[k]
            dn, dp = sn.get(c, {}).get(f"lognuc_{con}_minus_NCI_median"), sn.get(c, {}).get(f"lognuc_{con}_vs_NCI_p")
            L.append(f"{LONG[c] if con == 'AD' else ''} & {con} & {int(r.n_disease)}/{int(r.n_control)} & {int(r.n_sig_bh)} & "
                     f"{fnum(r.median_dCI)} & [{fnum(r.median_dCI_ci_lo)}, {fnum(r.median_dCI_ci_hi)}] & {fp(r.p_wilcoxon_dCI)} & "
                     f"{fnum(r.adj_median_beta, 2)} / {fnum(r.adj_median_beta_adj, 2)} & {int(r.adj_n_positive)} / {int(r.adj_n_positive_adj)} & "
                     f"{int(r.adj_n_sig)} / {int(r.adj_n_sig_adj)} & {fnum(dn)} ({fp(dp)}) \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    T = tr[tr.score == "CS"]
    traits = [("cerad_severity", "CERAD"), ("braak", "Braak"), ("dx_stage", "Diagnosis"), ("cdr", "CDR"),
              ("plaque_mean", "Plaques"), ("vonsattel_grade", "Vonsattel")]
    cohorts = [("MSBB_FP_traits", "MSBB FP"), ("MSBB_IFG_traits", "MSBB IFG"), ("MSBB_PHG_traits", "MSBB PHG"),
               ("MSBB_STG_traits", "MSBB STG"), ("ROSMAP_bulk_traits", "ROSMAP DLPFC (bulk)"), ("GSE64810_trait", "GSE64810 (bulk)")] + \
        [(f"snRNA_{c}_traits", LONG[c]) for c in CLASSES + ["vascular"]]

    def cell(key, t, adj):
        r = T[(T.Cohort == key) & (T.trait == t) & (T.adjustment == adj)]
        if not len(r):
            return "--"
        q = r.iloc[0].q
        return f"{fnum(r.iloc[0].estimate, 2)} ({'$<$0.001' if q < 0.001 else f'{q:.3f}' if q < 0.1 else f'{q:.2f}'})"
    L += [r"\begin{table*}[!htbp]", r"\centering", r"\scriptsize", r"\caption{Dose--response of the canalization score (Supplementary Note~S3).}",
          r"\label{tab:S18}", r"\setlength{\tabcolsep}{3pt}\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llcccccc}", r"\toprule",
          r"Cohort & Adjustment & " + " & ".join(n for _, n in traits) + r" \\", r"\midrule"]
    for key, nm in cohorts:
        pairs = (("none", "none"), ("covariates+composition", "+ composition")) if key == "GSE64810_trait" else \
            (("covariates", "covariates"), ("covariates+composition", "+ composition"))
        for adj, an in pairs:
            L.append(f"{nm if an in ('covariates', 'none') else ''} & {an} & " + " & ".join(cell(key, t, adj) for t, _ in traits) + r" \\")
        if key == "GSE64810_trait":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    g = s[s.set.isin(["discovery", "replication"])]
    L += [r"\begin{table*}[!htbp]", r"\centering", r"\scriptsize", r"\caption{Baselines (Supplementary Note~S3).}", r"\label{tab:S19}",
          r"\setlength{\tabcolsep}{3pt}\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
          r"\multicolumn{7}{l}{\textit{(a) GPR-free baseline}} \\",
          r"Regime ($n$ cohorts) & AUC $CI$ / $GD$ / $ME$ & AUC $GD{+}ME$ / $+CI$ & sig. $CI$ & beyond $GD{+}ME$ & sig. $GD$ / $CI$ only & $\rho(CI,GD)$ \\", r"\midrule"]
    for reg, nm in (("Cancer", "Tumor"), ("Neuro", "Neurodegeneration"), (None, "All")):
        x = g if reg is None else g[g.regime == reg]
        L.append(f"{nm} ({len(x)}) & {x.gpr_auc_CI.median():.3f} / {x.gpr_auc_GD.median():.3f} / {x.gpr_auc_ME.median():.3f} & "
                 f"{x['gpr_auc_GD+ME'].median():.3f} / {x['gpr_auc_GD+ME+CI'].median():.3f} & {int(x.gpr_n_sig_CI.sum())} & "
                 f"{int(x.gpr_n_sig_CI_beyond_GD_ME.sum())} & {int(x.gpr_n_sig_GD.sum())} / {int(x.gpr_n_sig_CI_not_GD.sum())} & "
                 f"{x.gpr_median_rho_CI_GD.median():.2f} \\\\")
    L += [r"\midrule", r"\multicolumn{7}{l}{\textit{(b) Pan-cancer survival}} \\",
          r"Endpoint (patients, events) & Model & $k$ & HR [95\% CI] & $p$ & $I^2$ & projects HR$>$1 \\", r"\midrule"]
    mn = {"CS": "CS", "CS_adj": "CS, adjusted", "GS": "GS", "GS_adj": "GS, adjusted"}
    for ep in ("OS", "PFI"):
        gg = st[st.endpoint == ep]
        for i, m in enumerate(mn):
            r = sv[(sv.endpoint == ep) & (sv.model == m)].iloc[0]
            lab_ = f"{ep} ({int(gg.n.sum()):,}, {int(gg.events.sum()):,})" if i == 0 else ""
            L.append(f"{lab_} & {mn[m]} & {int(r.k)} & {r.HR:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}] & {fp(r.p)} & {r.I2:.2f} & {int(r.n_positive)} \\\\")
    L += [r"\midrule", r"\multicolumn{7}{l}{\textit{(c) Transcript-to-metabolite propagation}} \\",
          r"Cohort & pathways & $\rho(\Delta CI,\Delta DM)$ & null mean $\pm$ SD & $p$ & $\rho(\Delta GD,\Delta DM)$ & \\", r"\midrule"]
    disp = {"prostat": "Prostate", "breast": "Breast", "coad": "COAD", "pdac": "PDAC"}
    for _, r in pr.iterrows():
        L.append(f"{disp.get(r.Cohort, r.Cohort)} & {int(r.n_pathways)} & {fnum(r.rho_dCI_dDM, 2)} & {fnum(r.null_mean, 2)} $\\pm$ {r.null_sd:.2f} & "
                 f"{r.p_null_one_sided:.2f} & {fnum(r.rho_dGD_dDM, 2)} & \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    open(path, "w").write("\n".join(L))


def figure_s12(sea_pw, ros_pw, con, path):
    """Pathway-level dCI in SEA-AD (dementia vs none) against ROSMAP (AD vs NCI), neurons."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 5.6))
    letters = iter("abcd")
    for i, cls in enumerate(("inhibitory", "excitatory")):
        r = ros_pw[ros_pw.Cohort == f"snRNA_{cls}_AD"][["Pathway", "dCI", "sig"]]
        for j, (reg, name) in enumerate((("DFC", "dorsolateral frontal cortex"), ("MTG", "middle temporal gyrus"))):
            ax = axes[i, j]
            a = sea_pw[sea_pw.Cohort == f"SEAAD_{reg}_{cls}_Dementia"][["Pathway", "dCI", "sig"]]
            m = a.merge(r, on="Pathway", suffixes=("_s", "_r"))
            both = m.sig_r.astype(bool)
            ax.scatter(m.dCI_r[~both], m.dCI_s[~both], s=12, facecolor="0.75", edgecolor="0.45", lw=0.4, zorder=2,
                       label="other pathways")
            ax.scatter(m.dCI_r[both], m.dCI_s[both], s=16, facecolor=NEURO_C, edgecolor="white", lw=0.4, zorder=3,
                       label="FDR < 0.05 in ROSMAP")
            ax.axhline(0, color="0.5", lw=0.5, zorder=1)
            ax.axvline(0, color="0.5", lw=0.5, zorder=1)
            c = con[(con.seaad == f"SEAAD_{reg}_{cls}_Dementia") & (con.rosmap == f"snRNA_{cls}_AD")].iloc[0]
            ax.text(0.03, 0.99, f"Spearman ρ = {c.spearman_rho:.2f} ({int(c.n_pathways)} pathways)\n"
                    f"same sign: {int(c.n_same_sign_on_rosmap_sig)} of {int(c.n_rosmap_sig)} ROSMAP FDR",
                    transform=ax.transAxes, va="top", fontsize=6.5)
            ax.set_title(f"{LONG[cls]}, SEA-AD {reg}", loc="left")
            if True:
                ax.set_ylabel(r"$\Delta$CI, SEA-AD (dementia)")
            if True:
                ax.set_xlabel(r"$\Delta$CI, ROSMAP (AD)")
            for setter in (ax.set_xscale, ax.set_yscale):
                setter("symlog", linthresh=1, linscale=2.5)
            ticks = [-1e5, -1e2, -1, -0.5, 0, 0.5, 1, 1e2, 1e5]
            labs = ["$-10^5$", "$-10^2$", "$-1$", "", "0", "", "1", "$10^2$", "$10^5$"]
            ax.set_xticks(ticks)
            ax.set_xticklabels(labs)
            ax.set_yticks(ticks)
            ax.set_yticklabels(labs)
            ax.set_xlim(-1e6, 1e6)
            ax.set_ylim(-1e6, 1e6)
            ax.text(-0.28, 1.04, next(letters), transform=ax.transAxes, fontsize=9, fontweight="bold")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def tables_seaad(sea, st, con, cons, path):
    """Table S20: SEA-AD replication (a) per cell class and contrast, (b) dose-response."""
    L = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{Independent replication of the cell-type analysis in SEA-AD (84 donors; dorsolateral frontal cortex, DFC, "
         r"80 donors, and middle temporal gyrus, MTG, 84 donors). (a)~Module~A per broad cell class: dementia vs no dementia "
         r"(primary), high vs not-AD/low ADNC, and dementia vs no dementia without the donors flagged as severely affected. "
         r"$n$, donors (case/control); median $\Delta CI$ with 95\% bootstrap CI over 95 pathways; FDR, pathways at BH FDR "
         r"$<0.05$; adjusted, median standardized disease effect on rank-normalized $CI$ over pathways with $\geq3$ genes and "
         r"reactions, with log library size, log nucleus number, age, sex and PMI as covariates, and the number of positive "
         r"effects with the sign-test $p$; $\rho$, Spearman correlation of pathway $\Delta CI$ with ROSMAP AD vs NCI in the "
         r"same class. Microglia are not analysed: the SEA-AD taxonomy pools them with other immune cells. "
         r"(b)~Dose--response of the canalization score (rank slope, covariates as in (a); BH over all 288 SEA-AD trait tests).}",
         r"\label{tab:seaad}", r"\small", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{llllrrrrlr}", r"\toprule",
         r"Region & Class & Contrast & $n$ & median $\Delta CI$ [95\% CI] & FDR & adj.\ effect & positive/86 & sign $p$ & $\rho$ \\",
         r"\midrule"]
    names = {"Dementia": "dementia", "ADNC": "high ADNC", "Dementia_noSevere": r"dementia, excl.\ severe"}
    for reg in ("DFC", "MTG"):
        for cls in ("excitatory", "inhibitory", "astrocyte", "oligodendrocyte", "opc", "vascular"):
            for k2, (con_key, lab) in enumerate(names.items()):
                key = f"SEAAD_{reg}_{cls}_{con_key}"
                r = sea[sea.key == key]
                if not len(r):
                    continue
                r = r.iloc[0]
                c = con[(con.seaad == key) & (con.rosmap == f"snRNA_{cls}_AD")]
                rho = fnum(c.spearman_rho.iloc[0], 2) if len(c) else "--"
                L.append(f"{reg if (cls == 'excitatory' and k2 == 0) else ''} & {LONG[cls] if k2 == 0 else ''} & {lab} & "
                         f"{int(r.n_disease)}/{int(r.n_control)} & {fnum(r.median_dCI)} [{fnum(r.median_dCI_ci_lo)}, {fnum(r.median_dCI_ci_hi)}] & "
                         f"{int(r.n_sig_bh)} & {fnum(r.adj_median_beta_adj, 2)} & {int(r.adj_n_positive_adj)} & {fp(r.adj_p_sign_adj)} & {rho} \\\\")
        if reg == "DFC":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", "", r"\vspace{6pt}", r"\resizebox{0.8\textwidth}{!}{%",
          r"\begin{tabular}{lllrrrr}", r"\toprule",
          r"Region & Class & Trait & $n$ & rank slope & $p$ & $q$ \\", r"\midrule"]
    T = st[(st.score == "CS") & (st.adjustment == "covariates")]
    tn = {"adnc": "ADNC", "braak": "Braak stage", "cerad": "CERAD score", "thal": "Thal phase"}
    for reg in ("DFC", "MTG"):
        for cls in ("excitatory", "inhibitory"):
            for k2, t in enumerate(("adnc", "braak", "cerad", "thal")):
                r = T[(T.Cohort == f"SEAAD_{reg}_{cls}_traits") & (T.trait == t)]
                if not len(r):
                    continue
                r = r.iloc[0]
                L.append(f"{reg if (cls == 'excitatory' and k2 == 0) else ''} & {LONG[cls] if k2 == 0 else ''} & {tn[t]} & "
                         f"{int(r.n)} & {fnum(r.estimate)} & {fp(r.p)} & {fp(r.q)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    open(path, "w").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/extension")
    ap.add_argument("--depth", default="results/extension/snrna_depth.json", help="nucleus-number and library-size tests per cell class")
    ap.add_argument("--seaad", default="results/seaad", help="run_seaad.py results (optional)")
    ap.add_argument("--out", default="paper_outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s = pd.read_csv(os.path.join(a.results, "cohort_summary.csv"))
    tr = pd.read_csv(os.path.join(a.results, "trait_associations.csv"))
    sn = json.load(open(a.depth)) if os.path.exists(a.depth) else {}
    sea = None
    if os.path.exists(os.path.join(a.seaad, "seaad_celltype_summary.csv")):
        sea = pd.read_csv(os.path.join(a.seaad, "seaad_celltype_summary.csv"))
        sp = pd.read_csv(os.path.join(a.seaad, "seaad_pathways.csv.gz"))
        con = pd.read_csv(os.path.join(a.seaad, "concordance_with_rosmap.csv"))
        rp = pd.read_csv(os.path.join(a.results, "pathway_shifts_V4.csv.gz"))
        figure_s12(sp, rp, con, os.path.join(a.out, "FigS12.png"))
        tables_seaad(sea, pd.read_csv(os.path.join(a.seaad, "seaad_trait_associations.csv")), con, None,
                     os.path.join(a.out, "supp_tables_seaad.tex"))
    figure4(s, tr, os.path.join(a.out, "Fig4.png"), sea)
    tables(s, tr, sn, pd.read_csv(os.path.join(a.results, "survival_meta.csv")),
           pd.read_csv(os.path.join(a.results, "survival_by_project.csv")),
           pd.read_csv(os.path.join(a.results, "propagation_by_cohort.csv")), os.path.join(a.out, "supp_tables_ext.tex"))
    print("written:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()

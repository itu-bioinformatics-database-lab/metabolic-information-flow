"""Diagnostic figures written with every run."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .utils import COHORT_ORDER, DISPLAY  # noqa: E402

RC = {"Cancer": "#c0392b", "Neuro": "#2471a3"}
LAYERS = ["L=2", "L=4", ">=6"]


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_mi_decay(decay, outdir):
    paths = []
    for gname in sorted(decay["graph"].unique()):
        d0 = decay[decay["graph"] == gname]
        modes = [m for m in ("pooled", "disease", "control") if m in set(d0["mode"])]
        fig, axes = plt.subplots(len(modes), 3, figsize=(13, 3.6 * len(modes)), squeeze=False)
        for i, mode in enumerate(modes):
            d = d0[d0["mode"] == mode]
            for j, (pref, title) in enumerate([("meanMI_", "Raw MI"), ("meanWMI_", "Weighted MI (MI/L$^2$)"),
                                               ("meanExcess_", "Excess MI (observed - permutation null)")]):
                ax = axes[i, j]
                for reg in ("Cancer", "Neuro"):
                    s = d[d["Regime"] == reg]
                    if s.empty:
                        continue
                    vals = np.array([[row.get(pref + l, np.nan) for l in LAYERS] for _, row in s.iterrows()], float)
                    for k in range(vals.shape[0]):
                        ax.plot(range(3), vals[k], color=RC[reg], alpha=0.25, lw=1)
                    ax.plot(range(3), np.nanmean(vals, 0), color=RC[reg], lw=2.5, marker="o", label=f"{reg} (mean of cohorts)")
                    if pref == "meanMI_" and any(f"meanNull_{l}" in s for l in LAYERS):
                        nv = np.array([[row.get("meanNull_" + l, np.nan) for l in LAYERS] for _, row in s.iterrows()], float)
                        ax.plot(range(3), np.nanmean(nv, 0), color=RC[reg], lw=1.5, ls="--", label=f"{reg} null mean")
                if pref == "meanExcess_":
                    ax.axhline(0, color="k", lw=0.8)
                ax.set_xticks(range(3))
                ax.set_xticklabels(["2", "4", "≥6"])
                ax.set_xlabel("Shortest-path distance L")
                ax.set_title(f"{title} — {mode} samples", fontsize=10)
                if j == 0:
                    ax.legend(fontsize=7)
        fig.suptitle(f"Gene–metabolite MI by network distance (graph: {gname})", y=1.01)
        fig.tight_layout()
        paths.append(_save(fig, os.path.join(outdir, f"MI_by_distance_{gname}.png")))
    return paths


def fig_violin(pairs, outdir, mode="pooled", graph="original"):
    d = pairs[(pairs["mode"] == mode) & (pairs["graph"] == graph)]
    if d.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pos = {"L=2": 0, "L=4": 1, ">=6": 2}
    for reg, off in (("Cancer", -0.18), ("Neuro", 0.18)):
        data, ps = [], []
        for lay in LAYERS:
            v = d[(d["Regime"] == reg) & (d["Layer"] == lay)]["Raw_MI"].values
            if len(v) > 1:
                data.append(v)
                ps.append(pos[lay] + off)
        if data:
            vp = ax.violinplot(data, positions=ps, widths=0.32, showmedians=True)
            for b in vp["bodies"]:
                b.set_facecolor(RC[reg])
                b.set_alpha(0.55)
            ax.plot([], [], color=RC[reg], lw=6, alpha=0.55, label=reg)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["2", "4", "≥6"])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Shortest-path distance L")
    ax.set_ylabel("Mutual information (nats)")
    ax.legend()
    ax.set_title(f"MI distribution by distance ({mode} samples)")
    return _save(fig, os.path.join(outdir, f"MI_violin_{mode}.png"))


def fig_supercomm(sc, outdir, definition="sc_null_bh", graph="original"):
    paths = []
    for mode in sorted(sc["mode"].unique()):
        d = sc[(sc["mode"] == mode) & (sc["graph"] == graph) & (sc["definition"] == definition)]
        if d.empty:
            continue
        piv = d.pivot_table(index="Layer", columns="Cohort", values="fraction")
        cols = [c for c in COHORT_ORDER if c in piv.columns]
        piv = piv.reindex(columns=cols).reindex([l for l in ("L=4", ">=6") if l in piv.index])
        cnt = d.pivot_table(index="Layer", columns="Cohort", values="count").reindex(columns=cols).reindex(piv.index)
        fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 2, 2.8))
        im = ax.imshow(piv.values, cmap="Reds", aspect="auto", vmin=0)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v, c = piv.values[i, j], cnt.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{100*v:.1f}%\n(n={int(c)})", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([DISPLAY.get(c, c) for c in cols], rotation=45, ha="right")
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels(piv.index)
        plt.colorbar(im, ax=ax, label="fraction of eligible pairs")
        ax.set_title(f"Long-range pairs [{definition}] — {mode} samples", fontsize=10)
        paths.append(_save(fig, os.path.join(outdir, f"longrange_pairs_{definition}_{mode}.png")))
    return paths


def fig_state_space(v0, sigmask, outdir):
    d = v0[sigmask]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, sym in zip(axes, (False, True)):
        for reg in ("Cancer", "Neuro"):
            s = d[d["Regime"] == reg]
            ax.scatter(s["dCR"], s["dCI"], s=18, alpha=0.7, color=RC[reg], label=f"{reg} (n={len(s)})")
        ax.axhline(0, color="k", lw=0.6)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel(r"$\Delta CR$ (disease $-$ control)")
        ax.set_ylabel(r"$\Delta CI$ (disease $-$ control)")
        if sym:
            ax.set_xscale("symlog", linthresh=0.01)
            ax.set_yscale("symlog", linthresh=0.01)
        ax.legend(fontsize=8)
    fig.suptitle("State space of significant pathway shifts (V0)")
    return _save(fig, os.path.join(outdir, "state_space.png"))


def fig_validation(summary, outdir):
    d = summary[(summary["samples"] == "all")]
    if d.empty:
        return None
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labs = sorted(d["ras"].unique())
    cohorts = [c for c in COHORT_ORDER if c in set(d["Cohort"])]
    w = 0.8 / (2 * len(labs))
    for k, lab in enumerate(labs):
        s = d[d["ras"] == lab].set_index("Cohort").reindex(cohorts)
        x = np.arange(len(cohorts)) + (2 * k) * w
        ax.bar(x, s["median_abs_rho"], w, label=f"observed |rho| ({lab})")
        ax.bar(x + w, s["null_median_abs_rho"], w, label=f"random-reaction null ({lab})", alpha=0.6)
    ax.set_xticks(np.arange(len(cohorts)) + 0.4 - w / 2)
    ax.set_xticklabels([DISPLAY.get(c, c) for c in cohorts], rotation=30)
    ax.set_ylabel("median |Spearman rho|")
    ax.legend(fontsize=7)
    ax.set_title("Inferred reaction activity vs measured metabolite abundance")
    return _save(fig, os.path.join(outdir, "validation.png"))


def fig_burden(burden, outdir):
    d = burden[burden["scope"] == "all_pathways"]
    if d.empty:
        return None
    d = d.set_index("Cohort").reindex([c for c in COHORT_ORDER if c in set(d["Cohort"])]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar([DISPLAY.get(c, c) for c in d["Cohort"]], d["Burden"], color=[RC[r] for r in d["Regime"]])
    ax.set_ylabel("Global burden B (mean z-shift)")
    plt.xticks(rotation=30)
    return _save(fig, os.path.join(outdir, "global_shift_burden.png"))

"""Functional test: are cell lines more dependent on a gene when the other routes of its reaction are weak?

For gene g and the reaction in which g carries the largest mean share, backup(line) = log2(1 + capacity of the other
routes). Model: gene effect ~ backup + own expression + lineage. A positive coefficient means that backup protects.
Null: the other routes replaced by expression-matched genes outside the network."""

import re

import numpy as np
import pandas as pd

from . import stats as S


def _symbol(c):
    return re.split(r"[ (]", str(c))[0].upper()


def load(expr_csv, effect_csv, model_csv, sym=lambda g: g):
    e = pd.read_csv(expr_csv, low_memory=False)
    if "ModelID" in e.columns:
        if "IsDefaultEntryForModel" in e.columns:
            e = e[e["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
        e = e.drop_duplicates("ModelID").set_index("ModelID")
    else:
        e = e.set_index(e.columns[0])
    e = e[[c for c in e.columns if re.search(r"\(\d+\)$", str(c))]].astype("float32")
    f = pd.read_csv(effect_csv, low_memory=False)
    f = f.set_index(f.columns[0])
    f = f[[c for c in f.columns if re.search(r"\(\d+\)$", str(c))]].astype("float32")
    m = pd.read_csv(model_csv, low_memory=False).set_index("ModelID")
    for x in (e, f):
        x.columns = [sym(_symbol(c)) or _symbol(c) for c in x.columns]
    e, f = e.loc[:, ~e.columns.duplicated()], f.loc[:, ~f.columns.duplicated()]
    ids = sorted(set(e.index) & set(f.index) & set(m.index))
    lin = next(c for c in m.columns if re.search(r"OncotreeLineage|lineage", c, re.I))
    return e.loc[ids], f.loc[ids], m.loc[ids, lin].astype(str).fillna("unknown")


def analyze(E, F, lineage, net, band, cfg, seed):
    rng = np.random.default_rng(seed)
    E = E.loc[:, E.notna().all()]
    genes = list(E.columns)
    M = E.values.T.astype(float)
    Lm = S.to_linear(M)
    pos = {g: i for i, g in enumerate(genes)}
    mean = Lm.mean(1)
    rules = [r for r in net.rules(set(genes)) if r["tree"][0] == "or" and len(r["genes"]) <= cfg["max_rule_genes"]]
    met = set().union(*[set(r["genes"]) for r in net.rules(set(genes))])
    pool = np.array([i for i, g in enumerate(genes) if g not in met and M[i].std() > 0.05])

    def ev(n, val):
        if n[0] == "g":
            return val(n[1])
        k = [ev(c, val) for c in n[1]]
        return np.sum(k, axis=0) if n[0] == "or" else np.min(k, axis=0)

    from .rules import _leafset

    best = {}
    for r in rules:
        kids = r["tree"][1]
        act = [float(ev(c, lambda g: mean[pos[g]])) for c in kids]
        tot = sum(act)
        for j, c in enumerate(kids):
            others = [k for i, k in enumerate(kids) if i != j]
            og = set().union(*[_leafset(k) for k in others])
            for g in _leafset(c):
                if g in og or g not in F.columns or (band.get(g) and any(band.get(g) == band.get(x) for x in og)):
                    continue
                share = act[j] / tot if tot > 0 else 0
                if g not in best or share > best[g][0]:
                    best[g] = (share, r, others, sorted(og))
    lin = pd.get_dummies(lineage).astype(float)
    lin = lin.loc[:, lin.sum() >= 10].values
    rows, used = [], []
    for g, (share, r, others, og) in sorted(best.items()):
        y = F[g].values.astype(float)
        a = np.isfinite(y)
        if a.sum() < 200 or np.std(y[a]) < cfg["min_effect_sd"] or M[pos[g]].mean() < 1:
            continue
        used.append((g, share, r, others, og, y, a))
    allp = sorted(set().union(*[set(u[4]) for u in used])) if used else []
    pi = {x: k for k, x in enumerate(allp)}
    maps = S.pseudo_maps(M.mean(1), M.std(1), np.array([pos[x] for x in allp]), pool, None, cfg["n_maps_depmap"], rng) if used else []
    null_t = np.full((len(used), len(maps)), np.nan)
    for k, (g, share, r, others, og, y, a) in enumerate(used):
        x = M[pos[g]][a]
        C = np.column_stack([np.ones(a.sum()), x, x**2, lin[a]])
        Q, R = np.linalg.qr(C)
        Q = Q[:, np.abs(np.diag(R)) > 1e-8 * np.abs(R).max()]
        yr = y[a] - Q @ (Q.T @ y[a])
        dof = a.sum() - Q.shape[1] - 1

        def fit(val):
            b = np.log2(1 + np.sum([ev(c, val) for c in others], axis=0))[a]
            if b.std() < 1e-6:
                return np.nan, np.nan, np.nan
            br = b - Q @ (Q.T @ b)
            s = br @ br
            if s < 1e-9:
                return np.nan, np.nan, np.nan
            c = br @ yr / s
            res = yr - c * br
            return c, c / np.sqrt(res @ res / dof / s), c * b.std()

        c, t, eff = fit(lambda q: Lm[pos[q]])
        for m in range(len(maps)):
            null_t[k, m] = fit(lambda q, m=m: Lm[maps[m][pi[q]]])[1]
        rows.append(
            {
                "gene": g,
                "rule": r["rule"],
                "subsystem": r["subsystem"],
                "partners": ";".join(og),
                "n_partners": len(og),
                "mean_share": share,
                "n_lines": int(a.sum()),
                "mean_effect": float(np.mean(y[a])),
                "sd_effect": float(np.std(y[a])),
                "frac_dependent": float(np.mean(y[a] < -0.5)),
                "coef": c,
                "effect_per_sd": eff,
                "t": t,
                "dof": dof,
            }
        )
    T = pd.DataFrame(rows)
    if not len(T):
        return T, {"n_genes": 0}
    from scipy.stats import t as tdist

    T["p_protective"] = tdist.sf(T.t, T.dof)
    nm, ns = np.nanmean(null_t, 1), np.nanstd(null_t, 1)
    T["t_null_mean"], T["t_null_sd"] = nm, ns
    from scipy.stats import norm

    T["p_calibrated"] = norm.sf((T.t - nm) / np.maximum(ns, 1.0))  # never narrower than the nominal null
    T["q_calibrated"] = S.bh_adjust(T.p_calibrated.values)
    med = np.nanmedian(null_t, axis=0)
    sel = (T.frac_dependent > 0.02) & (T.frac_dependent < 0.98)
    ms = np.nanmedian(null_t[sel.values], axis=0) if sel.any() else [np.nan]
    return T, {
        "n_genes": len(T),
        "n_lines": int(len(E)),
        "median_t": float(np.nanmedian(T.t)),
        "median_t_pseudo": float(np.median(med)),
        "p_pseudo": S.two_sided_rank(float(np.nanmedian(T.t)), med),
        "n_selective": int(sel.sum()),
        "median_t_selective": float(np.nanmedian(T.t[sel])) if sel.any() else np.nan,
        "p_pseudo_selective": S.two_sided_rank(float(np.nanmedian(T.t[sel])), ms) if sel.any() else np.nan,
        "n_fdr": int((T.q_calibrated < 0.05).sum()),
        "frac_t_above_2": float((T.t > 2).mean()),
        "frac_pseudo_t_above_2": float(np.nanmean(null_t > 2)),
    }

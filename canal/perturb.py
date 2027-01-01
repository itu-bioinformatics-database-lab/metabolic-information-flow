"""Causal test: when one isozyme is knocked down (genome-scale CRISPRi, Replogle et al. 2022), do its partners rise?

For a target A and a partner gene B, B's change is ranked among B's changes over all other perturbations, so the null
(uniform percentiles) needs no model of B's noise. Controls: the same targets with expression-matched genes that are
not partners. Pairs whose genes lie in the same cytogenetic band are left out (CRISPRi can spread to neighbours)."""

import re

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

from .rules import Compiled


def read_bulk(path):
    import anndata

    a = anndata.read_h5ad(path)
    X = np.asarray(a.X.toarray() if hasattr(a.X, "toarray") else a.X, float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    sc = next((c for c in a.var.columns if re.fullmatch(r"gene_name|gene_symbol|symbol", c, re.I)), None)
    genes = a.var[sc].astype(str).str.upper().values if sc else a.var_names.astype(str).str.upper().values
    parts = [str(i).split("_") for i in a.obs_names]
    target = np.array([p[1].upper() if len(p) > 1 else p[0].upper() for p in parts])
    ctrl = np.array(["non-targeting" in str(i).lower() for i in a.obs_names])
    nc = next((c for c in a.obs.columns if re.search(r"num_cells_filtered|num_cells|n_cells", c, re.I)), None)
    cells = pd.to_numeric(a.obs[nc], errors="coerce").values if nc else np.full(len(a), np.nan)
    if X.min() < 0:
        raise ValueError("negative values: this is a z-normalized file, the raw bulk file is needed")
    return X, genes, target, ctrl, cells


def analyze(path, name, net, band, cfg, seed, sym=lambda g: g):
    rng = np.random.default_rng(seed)
    X, genes, target, ctrl, cells = read_bulk(path)
    genes = np.array([sym(g) or g for g in genes])
    target = np.array([sym(g) or g for g in target])
    lib = X.sum(1)
    keep = (lib > 0) & (np.isnan(cells) | (cells >= cfg["min_cells_perturb"]) | ctrl)
    X, target, ctrl, lib = X[keep], target[keep], ctrl[keep], lib[keep]
    L = X / lib[:, None] * 1e4  # capacity per 10,000 transcripts
    df = pd.DataFrame(L.T, index=genes).groupby(level=0).sum()
    genes, L = list(df.index), df.values
    base = np.median(L[:, ctrl], axis=1) if ctrl.sum() >= 5 else np.median(L, axis=1)
    expr = base >= cfg["min_expr_perturb"]
    pos = {g: i for i, g in enumerate(genes)}
    eps = 0.02
    D = np.log2((L + eps) / (base[:, None] + eps))
    rk = np.argsort(np.argsort(D, axis=1), axis=1) / (D.shape[1] - 1)  # percentile of each perturbation, per gene
    info = {
        "dataset": name,
        "n_perturbations": int((~ctrl).sum()),
        "n_control_profiles": int(ctrl.sum()),
        "n_genes_expressed": int(expr.sum()),
    }
    measured = {g for g in genes if expr[pos[g]]}
    rules = [r for r in net.rules(measured) if r["kind"] in ("isozymes", "isozymes_of_complexes", "complex")]
    metabolic = sorted(set().union(*[set(r["genes"]) for r in net.rules(measured)]))
    others = np.array([pos[g] for g in measured if g not in set(metabolic)])
    le = np.log2(base + eps)
    where = {}
    for j, t in enumerate(target):
        if not ctrl[j]:
            where.setdefault(t, []).append(j)
    partners = {}
    for r in rules:
        kd = "isozyme" if r["kind"].startswith("isozymes") else "subunit"
        if r["kind"] == "isozymes_of_complexes":
            continue
        for a in r["genes"]:
            for b in r["genes"]:
                if a != b and len(r["genes"]) <= cfg["max_rule_genes"]:
                    partners.setdefault((a, b), set()).add(kd)
    rows = []
    for (a, b), kinds in sorted(partners.items()):
        if a not in where or (band.get(a) and band.get(a) == band.get(b)):
            continue
        for j in where[a]:
            kd = D[pos[a], j]
            if kd > np.log2(cfg["max_residual"]):
                continue
            cand = others[np.argsort(np.abs(le[others] - le[pos[b]]))[:50]]
            rows.append(
                {
                    "dataset": name,
                    "target": a,
                    "partner": b,
                    "relation": "isozyme" if "isozyme" in kinds else "subunit",
                    "knockdown_log2fc": kd,
                    "partner_log2fc": D[pos[b], j],
                    "partner_percentile": rk[pos[b], j],
                    "matched_percentile": float(np.mean(rk[cand, j])),
                    "partner_over_target": float(base[pos[b]] / max(base[pos[a]], eps)),
                }
            )
    P = pd.DataFrame(rows)
    out = []
    if len(P):
        P["z"] = norm.ppf(np.clip(P.partner_percentile, 1e-4, 1 - 1e-4))
        P["p_up"] = 1 - P.partner_percentile
        for rel, g in P.groupby("relation"):
            t = g.groupby("target").agg(x=("partner_percentile", "mean"), m=("matched_percentile", "mean"))
            diff = t.x - t.m
            flips = np.array([np.mean(diff.values * rng.choice([-1, 1], len(diff))) for _ in range(5000)])
            out.append(
                {
                    **info,
                    "relation": rel,
                    "n_pairs": len(g),
                    "n_targets": len(t),
                    "mean_percentile": float(t.x.mean()),
                    "matched_percentile": float(t.m.mean()),
                    "difference": float(diff.mean()),
                    "p_signflip": float((np.sum(np.abs(flips) >= abs(diff.mean())) + 1) / 5001),
                    "p_wilcoxon": float(wilcoxon(diff).pvalue) if len(diff) > 5 else np.nan,
                    "frac_partner_top5pct": float((g.partner_percentile > 0.95).mean()),
                    "frac_partner_bottom5pct": float((g.partner_percentile < 0.05).mean()),
                }
            )
    # reaction level: capacity kept beyond what the unchanged partners would give
    ir = [r for r in rules if r["kind"].startswith("isozymes") and len(r["genes"]) <= cfg["max_rule_genes"]]
    rr = []
    if ir:
        rg = sorted(set().union(*[set(r["genes"]) for r in ir]))
        comp = Compiled(ir, rg)
        gi = np.array([pos[g] for g in rg])
        A0 = comp.activity(base[gi][:, None])[:, 0]
        byg = {}
        for i, r in enumerate(ir):
            for g in r["genes"]:
                byg.setdefault(g, []).append(i)
        for a, js in where.items():
            if a not in byg:
                continue
            for j in js:
                if D[pos[a], j] > np.log2(cfg["max_residual"]):
                    continue
                act = comp.activity(L[gi, j][:, None])[:, 0]
                pas = base[gi].copy()
                pas[comp.gidx[a]] = L[pos[a], j]
                pas = comp.activity(pas[:, None])[:, 0]
                for i in byg[a]:
                    if any(band.get(a) and band.get(a) == band.get(g) for g in ir[i]["genes"] if g != a):
                        continue
                    rr.append(
                        {
                            "dataset": name,
                            "target": a,
                            "rule": ir[i]["rule"],
                            "subsystem": ir[i]["subsystem"],
                            "n_genes": len(ir[i]["genes"]),
                            "observed": np.log2((act[i] + eps) / (A0[i] + eps)),
                            "passive": np.log2((pas[i] + eps) / (A0[i] + eps)),
                        }
                    )
    Q = pd.DataFrame(rr)
    if len(Q):
        Q["compensation"] = Q.observed - Q.passive
    return P, Q, out, info

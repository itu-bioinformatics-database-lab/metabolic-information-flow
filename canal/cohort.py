"""One case-control cohort (bulk or pseudobulk): coordination, route entropy, budget, audit, nulls."""

import numpy as np
import pandas as pd

from . import audit as AU
from . import stats as S
from .calibrate import testable
from .rules import Compiled

GROUPS = {"isozyme": ("isozymes", "isozymes_of_complexes"), "complex": ("complex", "complex_with_isozymes")}


def as_log2(X):
    """(log2(x + 1) matrix, note) or (None, reason). X: samples x genes."""
    v = X.values[np.isfinite(X.values)]
    if v.size == 0:
        return None, "empty"
    lo, hi = float(np.min(v)), float(np.percentile(v, 99.9))
    if lo < -0.5:
        return None, f"negative values (min {lo:.2f}): log-ratio data, capacities undefined"
    if hi > 50:
        return np.log2(X.clip(lower=0) + 1), "linear scale, log2(x+1) applied"
    if hi < 3:
        return None, f"values too small (p99.9 {hi:.2f}) for log2 abundances"
    return X.clip(lower=0), "log2 scale"


def setup(net, genes, pool_exclude, Xa, d):
    """Compiled multi-gene rules, all-gene matrix rows, matched pool."""
    measured = set(genes)
    rules = [r for r in net.rules(measured) if r["kind"] != "single"]
    rg = sorted(set().union(*[set(r["genes"]) for r in rules])) if rules else []
    comp = Compiled(rules, rg)
    pos = {g: i for i, g in enumerate(genes)}
    ridx = np.array([pos[g] for g in rg], int)
    pool = np.array([i for i, g in enumerate(genes) if g not in pool_exclude and Xa[i].std() > 1e-6], int)
    return comp, ridx, pool


def analyze(spec, Xsym, healthy, nets, cfg, seed, Zdf=None, zname="covariates", loglib=None, full=True):
    rng = np.random.default_rng(seed)
    X, note = as_log2(Xsym)
    base = {k: spec.get(k) for k in ("key", "regime", "study", "tissue", "set", "block")}
    d = (~np.asarray(healthy, bool)).astype(float)
    base.update({"n_disease": int(d.sum()), "n_control": int((1 - d).sum()), "scale": note})
    if X is None:
        return {"summary": [{**base, "status": "skipped: " + note}], "rules": None, "audit": None}
    X = X.loc[:, X.notna().all()]
    X = X.loc[:, X.std() > 0]
    genes = list(X.columns)
    M = X.values.T.astype(float)
    if loglib is not None:  # pseudobulk log2 CPM: back to counts, thin to a common depth
        lib = 10 ** np.asarray(loglib, float)
        target = np.percentile(lib, 10)
        C, l2 = S.thin(S.to_linear(M) * lib[None, :] / 1e6, lib, target, rng)
        M = np.log2(C / l2[None, :] * 1e6 + 1)
        base["thinned_to"] = float(target)
    Z = S.clean_covariates(None if Zdf is None else Zdf.values)
    exclude = set()
    for net in nets:
        for r in net.rules(set(genes)):
            exclude |= set(r["genes"])
    sums, tabs, aud_rows = [], [], []
    for net in nets:
        comp, ridx, pool = setup(net, genes, exclude, M, d)
        if len(comp.rules) < 10 or len(pool) < 50:
            sums.append({**base, "network": net.name, "status": f"too few rules ({len(comp.rules)}) or pool genes ({len(pool)})"})
            continue
        X0 = M[ridx]
        ok = testable(comp, X0, d, cfg.get("min_activity", 1.0))
        kinds = np.array([r["kind"] for r in comp.rules])
        gmask = {g: ok & np.isin(kinds, k) for g, k in GROUPS.items()}
        maps = S.pseudo_maps(M.mean(1), M.std(1), ridx, pool, None, cfg["n_maps"], rng)
        i1, i0 = np.where(d == 1)[0], np.where(d == 0)[0]
        tab = pd.DataFrame(
            {
                "key": spec["key"],
                "network": net.name,
                "rule": [r["rule"] for r in comp.rules],
                "kind": kinds,
                "subsystem": [r["subsystem"] for r in comp.rules],
                "n_genes": [len(r["genes"]) for r in comp.rules],
                "n_rxns": [len(r["rxns"]) for r in comp.rules],
                "testable": ok,
            }
        )
        for adj, z in (("raw", None), ("adj", Z)):
            if adj == "adj" and z is None:
                continue
            Ma = S.remove_covariates(M, d, z)
            Xr = Ma[ridx]
            k = S.coordination_test(comp, Xr, d, rng, cfg["n_perm"], ok)
            V = comp.values(S.to_linear(X0))
            H, T, top = comp.route_entropy(V)
            okh = ok[comp.or_rules] & np.isfinite(H).all(1) & (np.nanstd(H, axis=1) > 1e-9)
            h = S.group_test(np.nan_to_num(H), d, z, rng, cfg["n_perm"], okh)
            cap = S.group_test(np.log2(V[comp.root] + 1), d, z, rng, 0, ok)
            for c, v in (
                ("dK", k["dK"]),
                ("zK", k["z"]),
                ("pK", k["p"]),
                ("qK", k["q"]),
                ("dCap", cap["beta"]),
                ("tCap", cap["t"]),
                ("qCap", cap["q"]),
            ):
                tab[f"{adj}_{c}"] = v
            for c, v in (("dH", h["beta"]), ("tH", h["t"]), ("pH", h["p"]), ("qH", h["q"])):
                x = np.full(len(comp.rules), np.nan)
                x[comp.or_rules[okh]] = v[okh]
                tab[f"{adj}_{c}"] = x
            if adj == "raw":
                for c, v in (
                    ("H_control", H[:, d == 0].mean(1)),
                    ("topshare_control", top[:, d == 0].mean(1)),
                    ("topshare_disease", top[:, d == 1].mean(1)),
                ):
                    x = np.full(len(comp.rules), np.nan)
                    x[comp.or_rules] = v
                    tab[c] = x
            pk = {g: [] for g in gmask}
            ph = []
            for m in maps:
                x = S._coord_stat(comp, Ma[m], i1, i0)
                for g, mk in gmask.items():
                    pk[g].append(np.median(x[mk]) if mk.any() else np.nan)
                Hp = comp.route_entropy(comp.values(S.to_linear(M[m])))[0]
                ph.append(np.nanmedian(S.group_test(np.nan_to_num(Hp), d, z, rng, 0)["beta"][okh]))
            obs = S._coord_stat(comp, Xr, i1, i0)
            s = {
                **base,
                "network": net.name,
                "adjustment": adj,
                "covariates": None if z is None else zname,
                "status": "ok",
                "n_rules_tested": int(ok.sum()),
                "coord_median": k["median"],
                "coord_p_label": k["p_median"],
                "coord_n_fdr": int(np.nansum(k["q"] < 0.05)),
                "coord_n_fdr_down": int(np.nansum((k["q"] < 0.05) & (k["dK"] < 0))),
                "route_median_dH": h["median_beta"],
                "route_median_t": h["median_t"],
                "route_p_label": h.get("p_median"),
                "route_n_fdr": int(np.nansum(h["q"] < 0.05)),
                "route_n_fdr_down": int(np.nansum((h["q"] < 0.05) & (h["beta"] < 0))),
                "route_pseudo_median": float(np.nanmedian(ph)),
                "route_p_pseudo": S.two_sided_rank(h["median_beta"], ph),
            }
            for g, mk in gmask.items():
                o = float(np.median(obs[mk])) if mk.any() else np.nan
                s.update(
                    {
                        f"coord_{g}_n": int(mk.sum()),
                        f"coord_{g}_median": o,
                        f"coord_{g}_pseudo": float(np.nanmedian(pk[g])) if mk.any() else np.nan,
                        f"coord_{g}_p_pseudo": S.two_sided_rank(o, pk[g]),
                    }
                )
            # does coordination itself differ from matched pseudo-reactions? (level, each group)
            for lab, idx in (("control", i0), ("disease", i1)):
                lv = S.terms(S.budget(comp, Xr[:, idx], rng, cfg["n_dec"]))["coordination"]
                tab[f"{adj}_K_{lab}"] = lv
                nl = {g: [] for g in gmask}
                for m in maps[: cfg["n_maps_level"]]:
                    x = S.terms(S.budget(comp, Ma[m][:, idx], rng, 6))["coordination"]
                    for g, mk in gmask.items():
                        nl[g].append(np.median(x[mk]) if mk.any() else np.nan)
                for g, mk in gmask.items():
                    o = float(np.median(lv[mk])) if mk.any() else np.nan
                    s.update(
                        {
                            f"K_{lab}_{g}": o,
                            f"K_{lab}_{g}_pseudo": float(np.nanmedian(nl[g])) if mk.any() else np.nan,
                            f"K_{lab}_{g}_p_pseudo": S.two_sided_rank(o, nl[g]),
                        }
                    )
            if full and (adj == "adj" or Z is None):
                b = S.budget_shift(comp, Xr, d, rng, cfg["n_dec"], cfg["n_boot"])
                for t in ("total", "source", "redundancy", "coordination"):
                    tab[f"budget_{t}"], tab[f"budget_{t}_se"] = b["obs"][t], b["se"][t]
                    for g, mk in gmask.items():
                        if mk.any():
                            bm = [np.median(x[mk]) for x in b["boot"][t]]
                            s[f"budget_{t}_{g}"] = float(np.median(b["obs"][t][mk]))
                            s[f"budget_{t}_{g}_lo"], s[f"budget_{t}_{g}_hi"] = (
                                (float(x) for x in np.percentile(bm, [2.5, 97.5])) if bm else (np.nan, np.nan)
                            )
            sums.append(s)
        tabs.append(tab)
        if full and net is nets[0]:
            A = AU.Audit(net, [genes[i] for i in ridx_all(net, genes)])
            if len(A.path) >= 5:
                gi = ridx_all(net, genes)
                mp = S.pseudo_maps(M.mean(1), M.std(1), gi, pool, None, cfg["n_maps"], rng)
                res, sh = A.run(M[gi], d, rng, cfg["n_perm"], M, mp)
                for v, r in res.items():
                    aud_rows.append({**base, "variant": v, "n_pathways": len(A.path), "zero_fraction": A.zero_fraction, **r})
    return {"summary": sums, "rules": pd.concat(tabs, ignore_index=True) if tabs else None, "audit": aud_rows}


def ridx_all(net, genes):
    g = set()
    for r in net.rules(set(genes)):
        g |= set(r["genes"])
    return np.array([i for i, x in enumerate(genes) if x in g], int)


def trait_score(spec, Xsym, traits, covars, nets, cfg, seed):
    """Dose-response of the mean rank-normalized route entropy with each trait (rank regression), and the same for
    matched pseudo-reactions."""
    from scipy.stats import rankdata

    rng = np.random.default_rng(seed)
    X, note = as_log2(Xsym)
    if X is None:
        return []
    X = X.loc[:, X.notna().all()]
    X = X.loc[:, X.std() > 0]
    genes, M = list(X.columns), X.values.T.astype(float)
    if "loglib" in traits:
        lib = 10 ** traits["loglib"].values.astype(float)
        C, l2 = S.thin(S.to_linear(M) * lib[None, :] / 1e6, lib, np.percentile(lib, 10), rng)
        M = np.log2(C / l2[None, :] * 1e6 + 1)
    ex = set()
    for net in nets:
        for r in net.rules(set(genes)):
            ex |= set(r["genes"])
    comp, ridx, pool = setup(nets[0], genes, ex, M, None)
    if len(comp.rules) < 10 or len(pool) < 50:
        return []
    ok = testable(comp, M[ridx], np.r_[np.ones(M.shape[1] // 2), np.zeros(M.shape[1] - M.shape[1] // 2)])[comp.or_rules]

    def score(Q):
        H = comp.route_entropy(comp.values(S.to_linear(Q)))[0][ok]
        H = H[np.isfinite(H).all(1) & (H.std(1) > 1e-9)]
        return S.int_rows(H).mean(0)

    sc = score(M[ridx])
    ps = [score(M[m]) for m in S.pseudo_maps(M.mean(1), M.std(1), ridx, pool, None, cfg["n_maps"], rng)]
    out = []
    for t in [c for c in traits.columns if c.startswith("trait_")]:
        y = traits[t].values.astype(float)
        a = np.isfinite(y)
        if a.sum() < 30 or len(np.unique(y[a])) < 2:
            continue
        Z = S.clean_covariates(traits.loc[a, [c for c in covars if c in traits]].values) if covars else None
        x = rankdata(y[a]) / a.sum()
        f = lambda v: tuple(q[0] for q in S.ols_group((rankdata(v[a]) / a.sum())[None, :], x, Z)[:3])  # noqa: E731
        b, tt, p = f(sc)
        nb = [f(v)[0] for v in ps]
        out.append(
            {
                "key": spec["key"],
                "study": spec.get("study"),
                "tissue": spec.get("tissue"),
                "trait": t,
                "n": int(a.sum()),
                "slope": b,
                "t": tt,
                "p": p,
                "pseudo_slope": float(np.median(nb)),
                "p_pseudo": S.two_sided_rank(b, nb),
            }
        )
    return out

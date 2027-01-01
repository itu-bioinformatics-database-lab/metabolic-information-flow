#!/usr/bin/env python
"""Main analyses of the article: variability between individuals, isozyme replication and network distance.

prep     hidden factors per cohort (canal/prep.py) and the benchmark with planted effects
gain     input variability, CI and gain per reaction, pathway and cohort, with bounds, bootstrap and matched genes
switch   agreement of route-entropy effects between cohorts, against matched non-metabolic genes
pairs    co-expression of isozyme pairs against matched pairs, by gene family and at the protein level
network  gene-metabolite dependence by network distance over all mapped pairs, with node permutation and rewiring
tests    comparison of tumors and neurodegeneration over independent study units

python run_variability.py --config reactions.json --stage prep|gain|switch|pairs|network|tests|all
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

import run_reactions as RC  # noqa: E402
import run_extension as RE  # noqa: E402
from canal import audit as AU  # noqa: E402
from canal import cohort as CO  # noqa: E402
from canal import prep as PR  # noqa: E402
from canal import rules as R  # noqa: E402
from canal import stats as S  # noqa: E402
from canal.calibrate import testable  # noqa: E402
from infoflow import module_b as MB  # noqa: E402
from infoflow.cohorts import load_all  # noqa: E402
from infoflow.mapping import MetaboliteResolver, load_original_cache  # noqa: E402
from infoflow.prepare import prepare_cohort  # noqa: E402
from infoflow.recon import CURRENCY_BASE_IDS, build_graph, metab_base  # noqa: E402
from infoflow.utils import LOG, bh_adjust, setup_logging, write_json  # noqa: E402

G = RC.G
STAGES = ("prep", "gain", "switch", "pairs", "network", "tests")
DEF = {
    "bench_reps": 12,
    "bench_perm": 400,
    "bench_audit": True,
    "cond_perm": 1000,
    "g_maps": 100,
    "g_boot": 300,
    "g_perm": 500,
    "g_dec": 10,
    "sw_maps": 200,
    "sw_maps_tumor": 60,
    "pair_draws": 200,
    "qap": 1000,
    "n_rewired": 60,
    "swaps": 10,
    "mi_perm": 20,
}
out = RC.out


# ------------------------------------------------------------------ entries, loaded once
def entries(cfg):
    if "E2" in G:
        return G["E2"]
    e, r = RC.ext_cfg(cfg)
    p, inv = cfg.get("extension_inventory"), {}
    if p and os.path.exists(p):
        inv = json.load(open(p))
        af = inv.get("ampad_files") or {}
        if not all(os.path.exists(x) for v in af.values() if v for x in ([v] if isinstance(v, str) else v if isinstance(v, list) else [])):
            inv = {}
    bulk, info, derr, _, _ = RE.casecontrol_entries(e, r, G["orig"], G["resolver"], inv)
    cell, _ = RC.snrna_all(cfg)
    ents = bulk + [x for x in cell if x["kind"] == "cc"]
    for x in ents:
        x.pop("T", None)
    write_json({"n_bulk": len(bulk), "n_cell": len(ents) - len(bulk), "loading_errors": derr}, out(cfg, "00_run", "entries.json"))
    G["E2"] = ents
    return ents


def is_protein(e):
    return "prot" in e["spec"]["key"].lower()


def matrix(e, rng, adjust=True, need_log2=True):
    """genes x samples (log2, covariate effects removed), genes, disease, covariates; None when capacities are undefined."""
    X = e["Xsym"]
    if need_log2:
        X, _ = CO.as_log2(X)
        if X is None:
            return None
    X = X.loc[:, X.notna().all()]
    X = X.loc[:, X.std() > 0]
    M = X.values.T.astype(float)
    adj = e.get("adjust")
    if adj is not None and "loglib" in adj:
        lib = 10 ** adj["loglib"].values.astype(float)
        C, l2 = S.thin(S.to_linear(M) * lib[None, :] / 1e6, lib, np.percentile(lib, 10), rng)
        M = np.log2(C / l2[None, :] * 1e6 + 1)
        adj = adj.drop(columns=["loglib"])
    if adj is None and adjust and not is_protein(e):
        adj = RC.composition(e)
    d = (~np.asarray(e["healthy"], bool)).astype(float)
    Z = S.clean_covariates(adj.values) if adj is not None and adjust else None
    k = M.std(1) > 1e-9
    return M[k], [g for g, q in zip(X.columns, k) if q], d, Z


def conditioned(M, genes, d, Z, seed):
    """Conditioned matrix and covariates (known ones plus the removed factors, so that tests count the lost degrees of freedom)."""
    A, W, rep = PR.condition(S.remove_covariates(M, d, Z), d, genes, metabolic(genes), seed)
    ZW = W if W.shape[1] else None
    if Z is not None:
        ZW = Z if ZW is None else np.column_stack([Z, ZW])
    return A, ZW, W, rep


def metabolic(genes):
    s = set()
    for n in G["nets"]:
        for r in n.rules(set(genes)):
            s |= set(r["genes"])
    return s


def pmap(f, n, threads):
    with mp.get_context("fork").Pool(min(threads, max(1, n))) as pool:
        return pool.map(f, range(n), chunksize=1)


# ------------------------------------------------------------------ prep
def _plant(M, ridx, comp, ok, d, rng, frac=0.15):
    """Real samples, artificial groups. In group 1: (a) one isozyme takes capacity from the others while the total stays, or
    (b) the isozymes of a rule get a shared fluctuation, means and variances unchanged. Rules used share no gene."""
    M = M.copy()
    cand = [i for i in np.where(ok)[0] if comp.rules[i]["kind"] == "isozymes" and 2 <= len(comp.rules[i]["genes"]) <= 6]
    used, sw, co, g1 = set(), [], [], d == 1
    goal = max(3, int(frac * len(cand)))
    for i in rng.permutation(cand):
        g = ridx[[comp.gidx[x] for x in comp.rules[i]["genes"]]]
        if used & set(g):
            continue
        L = S.to_linear(M[g])
        m = L.mean(1)
        if len(sw) < goal:
            t = int(np.argmin(np.abs(m / m.sum() - 0.35)))
            f = 2**0.6
            if (m.sum() - f * m[t]) < 0.3 * (m.sum() - m[t]):
                f = 2**-0.6
            c = (m.sum() - f * m[t]) / (m.sum() - m[t])
            if not 0.3 < c < 3 or m[t] < 0.05 * m.sum():
                continue
            fac = np.full(len(g), c)
            fac[t] = f
            M[np.ix_(g, g1)] = np.log2(L[:, g1] * fac[:, None] + 1)
            sw.append(i)
        elif len(co) < goal:
            u = rng.normal(size=g1.sum())
            u = (u - u.mean()) / u.std()
            Y = M[np.ix_(g, g1)]
            mu, sd = Y.mean(1, keepdims=True), Y.std(1, keepdims=True)
            M[np.ix_(g, g1)] = np.maximum(mu + sd * (0.7 * (Y - mu) / np.maximum(sd, 1e-9) + np.sqrt(1 - 0.49) * u), 0)
            co.append(i)
        else:
            break
        used |= set(g)
    return M, sw, co, used


def _score(p, q, truth, null):
    from scipy.stats import rankdata as rk

    hit = q < 0.05
    t, z = np.isin(np.arange(len(p)), truth), null
    f = np.isfinite(p)
    t, z = t & f, z & f
    if t.sum() < 2 or z.sum() < 5:
        return {}
    r = rk(-np.r_[p[t], p[z]])
    return {
        "power": float(hit[t].mean()),
        "fdr": float((hit & z).sum() / max((hit & (t | z)).sum(), 1)),
        "auroc": float((r[: t.sum()].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * z.sum())),
        "false_positive_rate": float((p[z] < 0.05).mean()),
    }


def _views(M, genes, d, Z, seed):
    A = S.remove_covariates(M, d, Z)
    B, ZW, W, rp = conditioned(M, genes, d, Z, seed)
    v = {"known covariates only": (A, Z), "conditioned": (B, ZW)}
    k = rp["k"]
    if k:  # plain PCA: same number of components, all genes, labels ignored
        E = A - A.mean(1, keepdims=True)
        X = E / np.maximum(E.std(1, keepdims=True), 1e-9)
        _, V = np.linalg.eigh(X.T @ X)
        V = V[:, ::-1][:, :k]
        ZP = V * np.sqrt(len(d))
        v["plain PCA"] = (A - (E @ V) @ V.T, ZP if Z is None else np.column_stack([Z, ZP]))
    return v, rp


def _tests(comp, X, Z, d, ok, rng, perm):
    V = comp.values(S.to_linear(X))
    H = comp.route_entropy(V)[0]
    good = ok[comp.or_rules] & np.isfinite(H).all(1) & (np.nanstd(H, axis=1) > 1e-9)
    h = S.group_test(np.nan_to_num(H), d, Z, rng, 0, good)
    p, q, t = (np.full(len(comp.rules), np.nan) for _ in range(3))
    p[comp.or_rules[good]], q[comp.or_rules[good]], t[comp.or_rules[good]] = h["p"][good], h["q"][good], h["t"][good]
    c = S.group_test(np.log2(V[comp.root] + 1), d, Z, rng, 0, ok)
    k = S.coordination_test(comp, X, d, rng, perm, ok)
    return {"route entropy": (p, q, t), "mean activity": (c["p"], c["q"], c["t"]), "coordination": (k["p"], k["q"], k["z"])}


def _prep(a):
    i, rep_ = a
    e, cfg = G["job"][i], G["cfg"]
    k = e["spec"]["key"]
    try:
        rng = np.random.default_rng([cfg["seed"], i, rep_ + 1])
        m = matrix(e, np.random.default_rng([cfg["seed"], i]))
        if m is None:
            return None
        M, genes, d, Z = m
        net, ex = G["nets"][0], metabolic(genes)
        comp, ridx, _ = CO.setup(net, genes, ex, M, d)
        if len(comp.rules) < 20:
            return None
        base = {"key": k, "regime": e["spec"]["regime"], "study": e["spec"].get("study")}
        if rep_ < 0:  # the cohort itself, before and after
            v, rp = _views(M, genes, d, Z, cfg["seed"])
            ok = testable(comp, M[ridx], d)
            sm, tb = {**base, "n": len(d), **{q: x for q, x in rp.items() if q != "curve"}, "curve": json.dumps(rp.get("curve", {}))}, []
            for n, (A, Zv) in v.items():
                r = _tests(comp, A[ridx], Zv, d, ok, rng, cfg["cond_perm"])
                for t, (p, q, st) in r.items():
                    sm[f"n_fdr | {t} | {n}"] = int(np.nansum(q[ok] < 0.05))
                if n != "plain PCA":
                    tb.append(
                        pd.DataFrame(
                            {
                                "key": k,
                                "variant": n,
                                "rule": [x["rule"] for x in comp.rules],
                                "ok": ok,
                                "tH": r["route entropy"][2],
                                "pH": r["route entropy"][0],
                                "qH": r["route entropy"][1],
                                "zK": r["coordination"][2],
                                "pK": r["coordination"][0],
                                "qK": r["coordination"][1],
                                "tCap": r["mean activity"][2],
                                "qCap": r["mean activity"][1],
                            }
                        )[ok]
                    )
            return "cohort", sm, pd.concat(tb)
        g = 0 if (d == 0).sum() >= (d == 1).sum() else 1  # one real group, split at random
        ix = np.where(d == g)[0]
        if len(ix) < 40:
            return None
        f = np.zeros(len(ix))
        f[rng.permutation(len(ix))[: len(ix) // 2]] = 1
        X0 = M[:, ix]
        keep = X0.std(1) > 1e-6
        if not keep[ridx].all():
            return None
        ok = testable(comp, X0[ridx], f)
        Zx = S.clean_covariates(Z[ix]) if Z is not None else None
        rows = []
        for planted in (True, False):
            X, sw, co, used = _plant(X0, ridx, comp, ok, f, rng) if planted else (X0, [], [], set())
            free = ok & np.array([not ({int(ridx[comp.gidx[x]]) for x in r["genes"]} & used) for r in comp.rules])
            v, rp = _views(X, genes, f, Zx, cfg["seed"])
            for n, (A, Zv) in v.items():
                r = _tests(comp, A[ridx], Zv, f, ok, rng, cfg["bench_perm"])
                for t, (p, q, _) in r.items():
                    if planted:
                        truth = co if t == "coordination" else sw
                        rows.append(
                            {
                                **base,
                                "rep": rep_,
                                "n": len(ix),
                                "k": rp["k"],
                                "data": n,
                                "test": t,
                                "planted": len(truth),
                                **_score(p, q, truth, free),
                            }
                        )
                    else:
                        rows.append(
                            {
                                **base,
                                "rep": rep_,
                                "n": len(ix),
                                "k": rp["k"],
                                "data": n,
                                "test": t,
                                "planted": 0,
                                "false_positive_rate": float(np.nanmean(p[ok] < 0.05)),
                                "any_fdr_hit": float(np.nanmin(q[ok]) < 0.05),
                            }
                        )
            if planted and cfg["bench_audit"] and sw:  # the within-sample index can only rank pathways
                gi = CO.ridx_all(net, genes)
                au = AU.Audit(net, [genes[j] for j in gi])
                hitp = {comp.rules[j]["subsystem"] for j in sw}
                truth = np.array([j for j, q in enumerate(au.path) if q in hitp])
                if 2 <= len(truth) <= len(au.path) - 5:
                    p = S.group_test(au.per_sample(S.remove_covariates(X, f, Zx)[gi])["P0"], f, None, rng, 0)["p"]
                    rows.append(
                        {
                            **base,
                            "rep": rep_,
                            "n": len(ix),
                            "data": "known covariates only",
                            "test": "within-sample index (pathways)",
                            "planted": len(truth),
                            **_score(p, S.bh_adjust(p), truth, ~np.isin(np.arange(len(p)), truth)),
                        }
                    )
                    for n in ("known covariates only", "conditioned"):
                        pr = _tests(comp, v[n][0][ridx], v[n][1], f, ok, rng, 5)["route entropy"][0]
                        sub = np.array([r["subsystem"] for r in comp.rules], dtype=object)
                        pp = np.array(
                            [
                                (
                                    min(1.0, np.nanmin(pr[sub == q]) * np.isfinite(pr[sub == q]).sum())
                                    if np.isfinite(pr[sub == q]).any()
                                    else np.nan
                                )
                                for q in au.path
                            ]
                        )
                        qq = np.where(np.isfinite(pp), 1.0, np.nan)
                        qq[np.isfinite(pp)] = S.bh_adjust(pp[np.isfinite(pp)])
                        rows.append(
                            {
                                **base,
                                "rep": rep_,
                                "n": len(ix),
                                "data": n,
                                "test": "route entropy (pathways)",
                                "planted": len(truth),
                                **_score(pp, qq, truth, ~np.isin(np.arange(len(pp)), truth)),
                            }
                        )
        return "bench", rows
    except Exception:  # noqa: BLE001
        LOG.error("%s: %s", k, traceback.format_exc())
        return "error", {"key": k, "rep": rep_, "error": traceback.format_exc()[-500:]}


def stage_prep(cfg):
    G["job"], G["cfg"] = [e for e in entries(cfg) if not is_protein(e) and not re.search(r"noSevere|_ADNC$", e["spec"]["key"])], cfg
    jobs = [(i, r) for i in range(len(G["job"])) for r in range(-1, cfg["bench_reps"])]
    with mp.get_context("fork").Pool(cfg["threads"]) as pool:
        res = [r for r in pool.imap_unordered(_prep, jobs, chunksize=1) if r is not None]
    write_json([r[1] for r in res if r[0] == "error"], out(cfg, "13_prep", "errors.json"))
    c = [r for r in res if r[0] == "cohort"]
    pd.DataFrame([r[1] for r in c]).sort_values("key").to_csv(out(cfg, "13_prep", "cohorts.csv"), index=False)
    pd.concat([r[2] for r in c]).to_csv(out(cfg, "13_prep", "rules.csv.gz"), index=False, float_format="%.4g")
    B = pd.DataFrame([x for r in res if r[0] == "bench" for x in r[1]])
    B.to_csv(out(cfg, "13_prep", "benchmark.csv.gz"), index=False, float_format="%.4g")
    if len(B):
        k = ["test", "data", B.planted.gt(0).rename("with_planted_effects")]
        B.groupby(k)[[c for c in ("power", "fdr", "auroc", "false_positive_rate", "any_fdr_hit") if c in B]].mean().round(4).to_csv(
            out(cfg, "13_prep", "benchmark_summary.csv")
        )


# ------------------------------------------------------------------ gain
def _v(comp, X, robust=False):
    """Variance across individuals of the genes (capacity-weighted, per rule) and of the reactions."""
    r = S.rho(comp, X)
    if robust:
        f = lambda A: (1.4826 * np.median(np.abs(A - np.median(A, 1, keepdims=True)), 1)) ** 2  # noqa: E731
    else:
        f = lambda A: A.var(1, ddof=1)  # noqa: E731
    return comp.leaf_variance(comp.values(S.to_linear(X)).mean(1), f(X)), f(r)


def _lg(a):
    return np.log2(np.maximum(a, 1e-4))


def _shift(comp, X, i1, i0, robust=False):
    g1, r1 = _v(comp, X[:, i1], robust)
    g0, r0 = _v(comp, X[:, i0], robust)
    return _lg(g1) - _lg(g0), _lg(r1) - _lg(r0), g1, r1, g0, r0


def _path(sub, ok, vg, vr):
    b = {}
    for p in np.unique(sub[ok]):
        k = ok & (sub == p)
        if p and k.sum() >= 2:
            b[p] = 1 - vr[k].mean() / max(vg[k].mean(), 1e-9)
    return pd.Series(b)


def _gain(i):
    e, cfg = G["job"][i], G["cfg"]
    k = e["spec"]["key"]
    rng = np.random.default_rng([cfg["seed"], sum(ord(c) * (j + 1) for j, c in enumerate(k))])
    try:
        m = matrix(e, rng)
        if m is None:
            return None
        M, genes, d, Z = m
        i1, i0 = np.where(d == 1)[0], np.where(d == 0)[0]
        A0 = S.remove_covariates(M, d, Z)
        A1 = conditioned(M, genes, d, Z, cfg["seed"])[0]
        rows, ptab, rtab = [], [], []
        ex = metabolic(genes)
        for net, variant, A in [(net, v, a) for net in G["nets"] for v, a in (("adjusted", A0), ("conditioned", A1))]:
            comp, ridx, pool = CO.setup(net, genes, ex, M, d)
            if len(comp.rules) < 10 or len(pool) < 50:
                continue
            iso = np.array([r["kind"].startswith("isozymes") for r in comp.rules])
            ok = testable(comp, M[ridx], d) & iso
            sub = np.array([r["subsystem"] for r in comp.rules], dtype=object)
            X = A[ridx]
            ds, dt, g1, r1, g0, r0 = _shift(comp, X, i1, i0)
            ok &= (g0 > 1e-3) & (g1 > 1e-3)
            if ok.sum() < 10:
                continue
            med = lambda v: float(np.median(v[ok]))  # noqa: E731
            row = {
                **{q: e["spec"].get(q) for q in ("key", "regime", "study", "tissue", "block")},
                "network": net.name,
                "variant": variant,
                "n_disease": len(i1),
                "n_control": len(i0),
                "n_rules": int(ok.sum()),
                "adjusted": Z is not None,
                "source": med(ds),
                "total": med(dt),
                "gain": med(dt - ds),
                "CI_control": med(1 - r0 / g0),
                "CI_disease": med(1 - r1 / g1),
                "r_source_total": float(np.corrcoef(ds[ok], dt[ok])[0, 1]),
            }
            for lab, ix, g, r in (("control", i0, g0, r0), ("disease", i1, g1, r1)):
                b = S.budget(comp, X[:, ix], rng, cfg["g_dec"])
                row[f"CI_passive_{lab}"] = med(1 - b["Vdec"] / g)
            q = _shift(comp, X, i1, i0, True)
            row.update({"source_robust": med(q[0]), "total_robust": med(q[1]), "gain_robust": med(q[1] - q[0])})
            # individuals resampled
            bs, pb = [], []
            p1, p0 = _path(sub, ok, g1, r1), _path(sub, ok, g0, r0)
            for _ in range(cfg["g_boot"]):
                a1, a0 = rng.choice(i1, len(i1)), rng.choice(i0, len(i0))
                x = _shift(comp, X, a1, a0)
                bs.append(
                    (med(x[0]), med(x[1]), med(x[1] - x[0]), med(1 - x[5] / np.maximum(x[4], 1e-9)), med(1 - x[3] / np.maximum(x[2], 1e-9)))
                )
                pb.append((_path(sub, ok, x[2], x[3]) - _path(sub, ok, x[4], x[5])).reindex(p1.index).values)
            for j, n in enumerate(("source", "total", "gain", "CI_control", "CI_disease")):
                row[n + "_lo"], row[n + "_hi"] = (float(v) for v in np.percentile([b[j] for b in bs], [2.5, 97.5]))
            # labels permuted after centring each group: is the variance itself different?
            Y = X.copy()
            for ix in (i1, i0):
                Y[:, ix] += X.mean(1, keepdims=True) - X[:, ix].mean(1, keepdims=True)
            o = _shift(comp, Y, i1, i0)
            o = (med(o[0]), med(o[1]), med(o[1] - o[0]))
            c = np.zeros(3)
            for _ in range(cfg["g_perm"]):
                p = rng.permutation(len(d))
                x = _shift(comp, Y, p[: len(i1)], p[len(i1) :])
                c += np.abs((med(x[0]), med(x[1]), med(x[1] - x[0]))) >= np.abs(o)
            row["p_source"], row["p_total"], row["p_gain"] = ((c + 1) / (cfg["g_perm"] + 1)).tolist()
            # matched non-metabolic genes, matched on the CONTROL group so that the disease effect is not matched away
            ps = []
            for mp_ in S.pseudo_maps(A[:, i0].mean(1), A[:, i0].std(1), ridx, pool, None, cfg["g_maps"], rng):
                x = _shift(comp, A[mp_], i1, i0)
                ps.append((med(x[0]), med(x[1]), med(x[1] - x[0]), med(1 - x[5] / np.maximum(x[4], 1e-9))))
            for j, n in enumerate(("source", "total", "gain", "CI_control")):
                v = [q[j] for q in ps]
                row[n + "_pseudo"], row[n + "_p_pseudo"] = float(np.median(v)), S.two_sided_rank(row[n], v)
            # patients with both tissues
            cid = e["spec"].get("case_ids")
            if cid is not None and len(cid) == len(d):
                both = set(cid[i1]) & set(cid[i0])
                if len(both) >= 15:
                    a1 = np.array([next(j for j in i1 if cid[j] == c) for c in sorted(both)])
                    a0 = np.array([next(j for j in i0 if cid[j] == c) for c in sorted(both)])
                    x = _shift(comp, X, a1, a0)
                    row.update(
                        {"n_pairs": len(both), "source_paired": med(x[0]), "total_paired": med(x[1]), "gain_paired": med(x[1] - x[0])}
                    )
            rows.append(row)
            se = np.nanstd(np.array(pb, float), axis=0, ddof=1)
            sh = (p1 - p0).values
            t = pd.DataFrame(
                {
                    "key": k,
                    "network": net.name,
                    "variant": variant,
                    "pathway": p1.index,
                    "CI_control": p0.values,
                    "CI_disease": p1.values,
                    "dCI": sh,
                    "se": se,
                }
            )
            t["dsource"] = [float(np.median(ds[ok & (sub == p)])) for p in t.pathway]
            t["n_rules"] = [int((ok & (sub == p)).sum()) for p in t.pathway]
            t["p"] = 2 * norm.sf(np.abs(t.dCI / t.se.clip(lower=1e-9)))
            t["q"] = bh_adjust(t.p.values)
            ptab.append(t)
            rtab.append(
                pd.DataFrame(
                    {
                        "key": k,
                        "network": net.name,
                        "variant": variant,
                        "rule": [r["rule"] for r in comp.rules],
                        "ok": ok,
                        "VG_control": g0,
                        "VG_disease": g1,
                        "VR_control": r0,
                        "VR_disease": r1,
                    }
                )[ok]
            )
        LOG.info("gain %s", k)
        return rows, ptab, rtab
    except Exception:  # noqa: BLE001
        LOG.error("%s: %s", k, traceback.format_exc())
        return {"key": k, "error": traceback.format_exc()[-500:]}


def stage_gain(cfg):
    G["job"], G["cfg"] = sorted([e for e in entries(cfg) if not is_protein(e)], key=lambda e: -len(e["Xsym"])), cfg
    res = [r for r in pmap(_gain, len(G["job"]), cfg["threads"]) if r is not None]
    err = [r for r in res if isinstance(r, dict)]
    res = [r for r in res if not isinstance(r, dict)]
    write_json(err, out(cfg, "08_gain", "errors.json"))
    pd.DataFrame([x for r in res for x in r[0]]).to_csv(out(cfg, "08_gain", "cohorts.csv"), index=False)
    pd.concat([x for r in res for x in r[1]]).to_csv(out(cfg, "08_gain", "pathways.csv.gz"), index=False, float_format="%.5g")
    pd.concat([x for r in res for x in r[2]]).to_csv(out(cfg, "08_gain", "rules.csv.gz"), index=False, float_format="%.5g")


# ------------------------------------------------------------------ switch
def _switch(i):
    e, genes, comp, maps = G["job"][i]
    rng = np.random.default_rng([G["cfg"]["seed"], i, 7])
    M, g, d, Z = matrix(e, rng)
    if G["variant"] == "conditioned":
        M, Z = conditioned(M, g, d, Z, G["cfg"]["seed"])[:2]
    # thinning is random, so a rarely detected gene can be all zero here although it was present when `genes` was made
    pos = {x: j for j, x in enumerate(g)}
    M = np.array([M[pos[x]] if x in pos else np.zeros(M.shape[1]) for x in genes])

    def t(ix):
        H = comp.route_entropy(comp.values(S.to_linear(M[ix])))[0]
        H = np.where(np.isfinite(H), H, np.nan)
        bad = ~np.isfinite(H).all(1) | (np.nanstd(H, axis=1) < 1e-9)
        v = S.ols_group(np.nan_to_num(H), d, Z)[1]
        v[bad] = np.nan
        return v

    ridx = np.array([genes.index(x) for x in comp.genes])
    ok = testable(comp, M[ridx], d)[comp.or_rules]
    T = np.column_stack([t(ridx)] + [t(m) for m in maps]).astype(np.float32)
    return T, ok


def stage_switch(cfg):
    ents = {e["spec"]["key"]: e for e in entries(cfg) if not is_protein(e)}
    fam = {}
    for c in ("excitatory", "inhibitory", "astrocyte", "oligodendrocyte", "opc"):
        fam["AD_" + c] = [k for k in (f"snRNA_{c}_AD", f"SEAAD_DFC_{c}_Dementia", f"SEAAD_MTG_{c}_Dementia") if k in ents]
    fam["TCGA"] = [k for k in ents if k.startswith("TCGA_")]
    fam["TCGA_vs_AD_neurons"] = fam["TCGA"] + [k for k in ("snRNA_excitatory_AD", "snRNA_inhibitory_AD") if k in ents]
    rows, per = [], []
    net = G["nets"][0]
    for f, ks in fam.items():
        if len(ks) < 2:
            continue
        rng = np.random.default_rng([cfg["seed"], len(f)])
        ms = [matrix(ents[k], np.random.default_rng(1), adjust=False) for k in ks]
        genes = sorted(set.intersection(*[{g for g, z in zip(m[1], (m[0] > 0).mean(1)) if z >= 0.2} for m in ms]))
        mean = np.mean([pd.Series(rankdata(m[0].mean(1)) / len(m[1]), index=m[1]).reindex(genes).values for m in ms], 0)
        sd = np.mean([pd.Series(rankdata(m[0].std(1)) / len(m[1]), index=m[1]).reindex(genes).values for m in ms], 0)
        ex = metabolic(genes)
        rules = [r for r in net.rules(set(genes)) if r["kind"] != "single"]
        rg = sorted(set().union(*[set(r["genes"]) for r in rules]))
        comp = R.Compiled(rules, rg)
        gi = {g: j for j, g in enumerate(genes)}
        pool = np.array([j for j, g in enumerate(genes) if g not in ex])
        if len(pool) < 50 or len(comp.or_rules) < 20:
            continue
        nm = cfg["sw_maps_tumor"] if "TCGA" in f else cfg["sw_maps"]
        maps = S.pseudo_maps(mean, sd, np.array([gi[g] for g in rg]), pool, None, nm, rng)
        for G["variant"] in ("adjusted", "conditioned"):
            G["job"], G["cfg"] = [(ents[k], genes, comp, maps) for k in ks], cfg
            res = pmap(_switch, len(ks), min(cfg["threads"], 24))
            names = [comp.rules[j]["rule"] for j in comp.or_rules]
            for k, (T, ok) in zip(ks, res):
                per.append(
                    pd.DataFrame(
                        {
                            "family": f,
                            "variant": G["variant"],
                            "key": k,
                            "rule": names,
                            "ok": ok,
                            "t": T[:, 0],
                            "frac_pseudo_more_extreme": np.mean(np.abs(T[:, 1:]) >= np.abs(T[:, [0]]), 1),
                        }
                    )
                )
            for a in range(len(ks)):
                for b in range(a + 1, len(ks)):
                    (Ta, oa), (Tb, ob) = res[a], res[b]
                    o = oa & ob

                    def rho(j, o=o, Ta=Ta, Tb=Tb):
                        x, y = Ta[o, j], Tb[o, j]
                        q = np.isfinite(x) & np.isfinite(y)
                        s = q & (np.abs(x) > 2.5)
                        return (
                            spearmanr(x[q], y[q])[0] if q.sum() > 10 else np.nan,
                            (np.sign(x[s]) == np.sign(y[s])).mean() if s.sum() >= 5 else np.nan,
                            int(s.sum()),
                        )

                    r0, z0, n0 = rho(0)
                    nl = np.array([rho(j)[:2] for j in range(1, Ta.shape[1])], float)
                    fin = nl[np.isfinite(nl[:, 1]), 1]
                    rows.append(
                        {
                            "family": f,
                            "variant": G["variant"],
                            "a": ks[a],
                            "b": ks[b],
                            "n_rules": int(o.sum()),
                            "rho": r0,
                            "rho_pseudo": float(np.nanmedian(nl[:, 0])),
                            "rho_pseudo_lo": float(np.nanpercentile(nl[:, 0], 2.5)),
                            "rho_pseudo_hi": float(np.nanpercentile(nl[:, 0], 97.5)),
                            "p_pseudo": S.two_sided_rank(r0, nl[:, 0]),
                            "n_strong_in_a": n0,
                            "same_sign": z0,
                            "same_sign_pseudo": float(np.median(fin)) if len(fin) else np.nan,
                            "p_same_sign": S.two_sided_rank(z0, fin) if len(fin) else np.nan,
                        }
                    )
        LOG.info("switch %s", f)
    pd.DataFrame(rows).to_csv(out(cfg, "09_switch", "between_cohorts.csv"), index=False)
    pd.concat(per).to_csv(out(cfg, "09_switch", "rules.csv.gz"), index=False, float_format="%.4g")


# ------------------------------------------------------------------ pairs
def same_family(a, b):
    """Close paralogues by symbol. Their reads can be confused in RNA-seq, which alone makes them co-vary; pairs from
    different families cannot show that artefact."""
    for pat in (r"^(SLC\d+)", r"^(ABC[A-G])", r"^(CYP\d+)", r"^(UGT\d+)", r"^(ALDH)", r"^(ATP\d+[A-Z])"):
        x, y = re.match(pat, a), re.match(pat, b)
        if x or y:
            return bool(x and y and x.group(1) == y.group(1))
    return len(os.path.commonprefix([a, b])) >= 3


def _pairs(i):
    e, cfg = G["job"][i], G["cfg"]
    k = e["spec"]["key"]
    try:
        rng = np.random.default_rng([cfg["seed"], i, 3])
        M, genes, d, Z = matrix(e, rng, need_log2=False)
        A = S.remove_covariates(M, d, Z)
        pos = {g: j for j, g in enumerate(genes)}
        net = G["nets"][0]
        rules = net.rules(set(genes))
        iso, cpx, sub = set(), set(), {}
        for r in rules:
            for g in r["genes"]:
                sub.setdefault(g, set()).add(r["subsystem"])
            if r["kind"] in ("isozymes", "complex") and len(r["genes"]) <= 15:
                (iso if r["kind"] == "isozymes" else cpx).update((a, b) for a in r["genes"] for b in r["genes"] if a < b)
        cpx -= iso
        every = set()
        for r in rules:  # any two genes that share a rule are kept out of the control pairs
            if len(r["genes"]) <= 200:
                every.update((a, b) for a in r["genes"] for b in r["genes"] if a < b)
        met = sorted(sub)
        non = [g for g in genes if g not in metabolic(genes)]
        if len(iso) < 10 or len(non) < 50:
            return {"key": k, "error": f"{len(iso)} isozyme pairs, {len(non)} other genes"}
        rows = []
        f = np.column_stack([rankdata(M.mean(1)) / len(M), rankdata(M.std(1)) / len(M)])
        from scipy.spatial import cKDTree

        nn = {}
        for lab, pl in (("other", non), ("metabolic", met)):
            ix = np.array([pos[g] for g in pl])
            _, q = cKDTree(f[ix]).query(f, k=min(30, len(ix)))
            nn[lab] = ix[q]
        idx = lambda s: np.array([(pos[a], pos[b]) for a, b in sorted(s)]).reshape(-1, 2)  # noqa: E731
        sets = {
            "isozymes": idx(iso),
            "isozymes_same_family": idx({p for p in iso if same_family(*p)}),
            "isozymes_other_family": idx({p for p in iso if not same_family(*p)}),
            "subunits": idx(cpx),
        }
        same = [
            (a, b)
            for a, b in {tuple(sorted(rng.choice(met, 2, replace=False))) for _ in range(60000)}
            if (a, b) not in every and sub[a] & sub[b]
        ]
        ban = {(pos[a], pos[b]) for a, b in every} | {(pos[b], pos[a]) for a, b in every}
        for lab, g in (("control", 0), ("disease", 1)):
            X = A[:, d == g]
            U = np.apply_along_axis(rankdata, 1, X)
            U = U - U.mean(1, keepdims=True)
            U /= np.maximum(np.sqrt((U**2).sum(1, keepdims=True)), 1e-12)
            cor = lambda P: (U[P[:, 0]] * U[P[:, 1]]).sum(1)  # noqa: E731
            for n, P in sets.items():
                if len(P) < 10:
                    continue
                r = float(np.mean(cor(P)))
                row = {
                    "key": k,
                    "regime": e["spec"]["regime"],
                    "layer": "protein" if is_protein(e) else "RNA",
                    "group": lab,
                    "n_samples": int((d == g).sum()),
                    "pairs": n,
                    "n_pairs": len(P),
                    "mean_r": r,
                    "mean_r_same_pathway": float(np.mean(cor(idx(same)))) if len(same) > 20 else np.nan,
                }
                for c in ("other", "metabolic"):
                    v = []
                    for _ in range(cfg["pair_draws"]):
                        Q = np.column_stack([nn[c][P[:, j], rng.integers(0, nn[c].shape[1], len(P))] for j in (0, 1)])
                        keep = Q[:, 0] != Q[:, 1]
                        if c == "metabolic":
                            keep &= np.array([tuple(x) not in ban for x in Q])
                        v.append(np.mean(cor(Q[keep])))
                    row[f"mean_r_{c}"], row[f"p_{c}"] = float(np.mean(v)), S.two_sided_rank(r, v)
                rows.append(row)
        return rows
    except Exception:  # noqa: BLE001
        LOG.error("%s: %s", k, traceback.format_exc())
        return {"key": k, "error": traceback.format_exc()[-500:]}


def stage_pairs(cfg):
    G["job"], G["cfg"] = [e for e in entries(cfg) if not re.search(r"noSevere|_ADNC$", e["spec"]["key"])], cfg
    res = pmap(_pairs, len(G["job"]), cfg["threads"])
    write_json([r for r in res if isinstance(r, dict)], out(cfg, "10_pairs", "errors.json"))
    pd.DataFrame([x for r in res if isinstance(r, list) for x in r]).to_csv(out(cfg, "10_pairs", "isozyme_pairs.csv"), index=False)


# ------------------------------------------------------------------ network
def _bfs(gene):
    import networkx as nx

    out_ = {}
    for name, g in G["graphs"].items():
        d = nx.single_source_shortest_path_length(g, "G:" + gene) if "G:" + gene in g else {}
        out_[name] = [d.get("M:" + m, 99) for m in G["mets"]]
    return out_


def _rewire(i):
    cfg, recon = G["cfg"], G["recon"]
    d = MB.rewired_distances(recon, {g: G["mets"] for g in G["genes"]}, cfg["swaps"], cfg["seed"] + i)
    return np.array([[d.get((g, m), 99) for m in G["mets"]] for g in G["genes"]], np.int8)


def _rank01(A):
    U = np.apply_along_axis(rankdata, 0, A)
    U = U - U.mean(0)
    return U / np.maximum(np.sqrt((U**2).sum(0)), 1e-12)


def _drop_pcs(A, k):
    Z = (A - A.mean(0)) / np.maximum(A.std(0), 1e-12)
    u, s, v = np.linalg.svd(Z, full_matrices=False)
    k = min(k, max(0, len(A) // 10))
    return Z - (u[:, :k] * s[:k]) @ v[:k]


def _mi(T, M, bins, perms, rng):
    """Plug-in MI of all gene-metabolite pairs on quantile bins, and its mean when samples are permuted."""

    def hot(A):
        c = np.minimum((np.apply_along_axis(rankdata, 0, A) - 0.5) / len(A) * bins, bins - 1e-9).astype(int)
        return [(c == b).astype(np.float32) for b in range(bins)]

    a, b, n = hot(T), hot(M), len(T)

    def mi(b):
        s = 0
        for x in a:
            px = x.mean(0)[:, None]
            for y in b:
                j = (x.T @ y) / n
                e = px * y.mean(0)[None, :]
                s = s + np.where(j > 0, j * np.log(np.maximum(j, 1e-12) / np.maximum(e, 1e-12)), 0)
        return s

    obs, nl = mi(b), 0
    for _ in range(perms):
        p = rng.permutation(n)
        nl = nl + mi([y[p] for y in b])
    return obs, nl / max(perms, 1)


LAYERS = ((2, 2, "L=2"), (4, 4, "L=4"), (6, 6, "L=6"), (8, 98, "L>=8"))


def _profile(V, D):
    ok = np.isfinite(V) & (D < 99)
    r = {}
    for a, b, n in LAYERS:
        k = ok & (D >= a) & (D <= b)
        r[n] = float(V[k].mean()) if k.sum() >= 20 else np.nan
        r["n_" + n] = int(k.sum())
    k = ok & (D > 2)
    r["local"] = r["L=2"] - float(V[k].mean()) if k.any() else np.nan
    x, y = np.minimum(D[ok], 10).astype(float), V[ok]
    r["slope"] = float(np.cov(x, y)[0, 1] / x.var()) if len(x) > 50 and x.var() > 0 else np.nan
    return r


def _qap(V, D, bg, bm, n, rng):
    """Node permutation: genes and metabolites change places inside bins of equal degree; the data matrix stays as it is, so
    dependence among pairs that share a gene or a metabolite is kept."""
    res = []
    gi, mi = np.arange(D.shape[0]), np.arange(D.shape[1])
    for _ in range(n):
        g, m = gi.copy(), mi.copy()
        for b in np.unique(bg):
            k = np.where(bg == b)[0]
            g[k] = rng.permutation(k)
        for b in np.unique(bm):
            k = np.where(bm == b)[0]
            m[k] = rng.permutation(k)
        p = _profile(V, D[np.ix_(g, m)])
        res.append((p["local"], p["slope"]))
    return np.array(res)


def _test(a):
    lab, V, gi, mi, seed = a
    cfg = G["cfg"]
    rng = np.random.default_rng([cfg["seed"], seed])
    rows = []
    for gname, D0 in G["D"].items():
        D = D0[np.ix_(gi, mi)]
        r = {**lab, "graph": gname, **_profile(V, D)}
        q = _qap(V, D, G["bg"][gi], G["bm"][mi], cfg["qap"], rng)
        for j, n in enumerate(("local", "slope")):
            v = q[:, j][np.isfinite(q[:, j])]
            r[f"{n}_null"], r[f"{n}_null_sd"] = float(np.mean(v)), float(np.std(v))
            r[f"p_{n}"] = float((np.sum(v >= r[n]) if n == "local" else np.sum(v <= r[n])) + 1) / (len(v) + 1)
        if gname == "original" and len(G["RW"]):
            w = [_profile(V, d[np.ix_(gi, mi)]) for d in G["RW"]]
            r["local_rewired"] = float(np.nanmean([x["local"] for x in w]))
            r["slope_rewired"] = float(np.nanmean([x["slope"] for x in w]))
            r["p_slope_rewired"] = float((np.sum([x["slope"] <= r["slope"] for x in w]) + 1) / (len(w) + 1))
        rows.append(r)
    return rows


def _signed(Z, gi, mi, seed):
    """Producing against consuming enzymes of the same metabolite, irreversible reactions only."""
    cfg, Sg = G["cfg"], G["Sg"][np.ix_(gi, mi)]
    rng = np.random.default_rng([cfg["seed"], seed, 5])
    f = lambda s: (np.nanmean(Z[s > 0]), np.nanmean(Z[s < 0]))  # noqa: E731
    if (Sg > 0).sum() < 20 or (Sg < 0).sum() < 20:
        return {}
    a, b = f(Sg)
    bg, nl = G["bg"][gi], []
    for _ in range(cfg["qap"]):
        g = np.arange(len(gi))
        for q in np.unique(bg):
            k = np.where(bg == q)[0]
            g[k] = rng.permutation(k)
        x, y = f(Sg[g])
        nl.append(x - y)
    return {
        "n_producing": int((Sg > 0).sum()),
        "n_consuming": int((Sg < 0).sum()),
        "mean_z_producing": float(a),
        "mean_z_consuming": float(b),
        "difference": float(a - b),
        "p_difference": S.two_sided_rank(a - b, nl),
    }


def stage_network(cfg):
    co, recon = G["orig"], G["recon"]
    jl = lambda p: json.load(open(p, encoding="utf-8")) if p and os.path.exists(p) else {}  # noqa: E731
    _, mc, _ = (
        load_original_cache(co.get("original_mapping_cache_candidates", []))
        if co.get("use_original_mapping_cache", True)
        else ({}, {}, None)
    )
    mres = MetaboliteResolver(recon, jl(co.get("refmet_cache_path")), jl(co.get("synonym_mapping_path")), mc)
    cohorts, err = load_all(co)
    preps = {k: prepare_cohort(c, recon, G["resolver"], mres, co) for k, c in cohorts.items()}
    genes = sorted(set().union(*[set(p.Tid.columns) for p in preps.values()]))
    mets = sorted(set().union(*[set(p.M.columns) for p in preps.values()]))
    G.update(genes=genes, mets=mets, cfg=cfg, graphs={"original": build_graph(recon), "no_currency": build_graph(recon, True)})
    with mp.get_context("fork").Pool(cfg["threads"]) as pool:
        bf = pool.map(_bfs, genes, chunksize=8)
        G["D"] = {n: np.array([b[n] for b in bf], np.int8) for n in G["graphs"]}
        G["RW"] = pool.map(_rewire, range(cfg["n_rewired"]), chunksize=1)
    cur = np.array([metab_base(m) in CURRENCY_BASE_IDS for m in mets])
    G["D"]["no_currency"][:, cur] = 99
    gr = G["graphs"]["original"]
    deg = lambda p, xs: np.array([gr.degree(p + x) if p + x in gr else 0 for x in xs])  # noqa: E731
    bins = lambda v: np.digitize(v, np.unique(np.percentile(v, [20, 40, 60, 80])))  # noqa: E731
    G["bg"], G["bm"] = bins(deg("G:", genes)), bins(deg("M:", mets))
    gp, mp_ = {g: i for i, g in enumerate(genes)}, {m: i for i, m in enumerate(mets)}
    P, Q = np.zeros((len(genes), len(mets)), np.int16), np.zeros((len(genes), len(mets)), np.int16)
    lb = {str(r["id"]): (r.get("lower_bound", 0) or 0, r.get("upper_bound", 0) or 0) for r in recon.reactions}
    for rid in recon.rxn_ids:
        lo, hi = lb[rid]
        if lo < 0 < hi:
            continue
        s = -1 if hi <= 0 and lo < 0 else 1
        for m, c in recon.rxn_mets[rid].items():
            if m in mp_:
                for g in recon.rxn_genes[rid]:
                    if g in gp:
                        (P if c * s > 0 else Q)[gp[g], mp_[m]] += 1
    G["Sg"] = np.where((P > 0) & (Q == 0), 1, np.where((Q > 0) & (P == 0), -1, 0))
    bulk = {e["spec"]["key"]: e for e in entries(cfg) if e["spec"].get("set") == "discovery"}
    jobs, sg, Zs, cov, ks_ = [], [], {}, [], []
    rng = np.random.default_rng(cfg["seed"])
    for k, p in sorted(preps.items()):
        M = p.M.loc[:, p.M.std() > 0]
        if np.nanmin(M.values) >= 0 and np.nanpercentile(M.values, 99) > 30:
            M = np.log2(M + 1)
        T = p.Tid.loc[:, p.Tid.std() > 0]
        for mode in ("disease", "control", "pooled"):
            mask = MB.mode_mask(p, mode)
            if mask.sum() < 15:
                continue
            Tv, Mv = T.values[mask].astype(float), M.values[mask].astype(float)
            a, b = Tv.std(0) > 1e-9, Mv.std(0) > 1e-9
            gi, mi = np.array([gp[g] for g in T.columns[a]]), np.array([mp_[m] for m in M.columns[b]])
            Tv, Mv = Tv[:, a], Mv[:, b]
            n = int(mask.sum())
            T0, M0 = Tv, Mv
            Xs = np.log2(bulk[k]["Xsym"].clip(lower=0) + 1) if k in bulk and p.linear_scale else (bulk[k]["Xsym"] if k in bulk else None)
            W = np.zeros((n, 0))
            if Xs is not None and len(Xs) == len(mask):
                Xs = Xs.loc[:, Xs.notna().all()]
                Xs = Xs.values[mask].astype(float).T, list(Xs.columns)
                g01 = (~p.healthy[mask]).astype(float)
                _, W, rp = PR.condition(Xs[0], g01, Xs[1], metabolic(Xs[1]), cfg["seed"])
                ks_.append({"cohort": k, "mode": mode, **{q: rp.get(q) for q in ("k", "held_out_before", "held_out_after")}})
            for v in ("raw", "pc", "conditioned"):
                if v == "pc":
                    Tv, Mv = _drop_pcs(T0, 5), _drop_pcs(M0, 3)
                if v == "conditioned":
                    Wq = np.linalg.qr(np.column_stack([np.ones(n), W]))[0]
                    cen = lambda q: q - Wq @ (Wq.T @ q)  # noqa: E731
                    Tv, Mv = cen(T0), cen((M0 - M0.mean(0)) / np.maximum(M0.std(0), 1e-12))
                r = np.clip(_rank01(Tv).T @ _rank01(Mv), -0.999, 0.999)
                Z = np.arctanh(r) * np.sqrt((n - 3) / 1.06)
                lab = {
                    "cohort": k,
                    "regime": p.regime,
                    "mode": mode,
                    "variant": v,
                    "n_samples": n,
                    "n_genes": len(gi),
                    "n_metabolites": len(mi),
                }
                Zs[(k, mode, v)] = (Z, gi, mi)
                jobs.append(({**lab, "statistic": "abs_z"}, np.abs(Z), gi, mi, len(jobs)))
                sg.append((lab, Z, gi, mi))
                if v == "raw":
                    ob, nl = _mi(Tv, Mv, co["mi_quantile_bins"], cfg["mi_perm"], rng)
                    jobs.append(({**lab, "statistic": "excess_MI"}, ob - nl, gi, mi, len(jobs)))
        cov.append({"cohort": k, "n_genes": T.shape[1], "n_metabolites": M.shape[1]})
    fam = {
        "tumors": [k for k in preps if preps[k].regime == "Cancer"],
        "tumors_one_ccRCC": [k for k in preps if preps[k].regime == "Cancer" and k != "ccRCC4"],
        "neurodegeneration": [k for k in ("AD1", "AD2") if k in preps],
    }
    tops = []
    for f, ks in fam.items():
        for mode in ("disease", "control", "pooled"):
            for v in ("raw", "pc", "conditioned"):
                S1, N = np.zeros((len(genes), len(mets))), np.zeros((len(genes), len(mets)))
                pos_ = np.zeros_like(S1)
                for k in ks:
                    if (k, mode, v) in Zs:
                        Z, gi, mi = Zs[(k, mode, v)]
                        S1[np.ix_(gi, mi)] += Z
                        pos_[np.ix_(gi, mi)] += Z > 0
                        N[np.ix_(gi, mi)] += 1
                need = 2 if f == "neurodegeneration" else 3
                k = N >= need
                if k.sum() < 1000:
                    continue
                meta = np.where(k, S1 / np.sqrt(np.maximum(N, 1)), np.nan)
                gi, mi = np.where(k.any(1))[0], np.where(k.any(0))[0]
                meta = meta[np.ix_(gi, mi)]
                agree = np.where(k, np.maximum(pos_, N - pos_) / np.maximum(N, 1), np.nan)[np.ix_(gi, mi)]
                lab = {
                    "cohort": "META_" + f,
                    "regime": f,
                    "mode": mode,
                    "variant": v,
                    "n_samples": len(ks),
                    "n_genes": len(gi),
                    "n_metabolites": len(mi),
                }
                jobs.append(({**lab, "statistic": "abs_meta_z"}, np.abs(meta), gi, mi, len(jobs)))
                jobs.append(({**lab, "statistic": "sign_agreement"}, agree, gi, mi, len(jobs)))
                sg.append((lab, meta, gi, mi))
                D = G["D"]["no_currency"][np.ix_(gi, mi)]
                a, b = np.where((D == 2) & np.isfinite(meta))
                pv = 2 * norm.sf(np.abs(meta[a, b]))
                if len(pv) >= 5:
                    t = pd.DataFrame(
                        {
                            "family": f,
                            "mode": mode,
                            "variant": v,
                            "gene": [recon.gene_symbol.get(genes[gi[x]], genes[gi[x]]) for x in a],
                            "metabolite": [mets[mi[x]] for x in b],
                            "name": [str(getattr(recon, "met_name", {}).get(mets[mi[x]], "")) for x in b],
                            "role": G["Sg"][gi[a], mi[b]],
                            "meta_z": meta[a, b],
                            "agreement": agree[a, b],
                            "p": pv,
                        }
                    )
                    t["q"] = bh_adjust(t.p.values)
                    tops.append(t.sort_values("p").head(400))
    with mp.get_context("fork").Pool(min(cfg["threads"], 48)) as pool:
        res = pool.map(_test, jobs, chunksize=1)
    pd.DataFrame([x for r in res for x in r]).to_csv(out(cfg, "11_network", "distance_profiles.csv"), index=False)
    pd.DataFrame([{**l, **_signed(Z, gi, mi, j)} for j, (l, Z, gi, mi) in enumerate(sg)]).to_csv(
        out(cfg, "11_network", "producing_vs_consuming.csv"), index=False
    )
    if tops:
        pd.concat(tops).to_csv(out(cfg, "11_network", "direct_pairs_meta.csv.gz"), index=False, float_format="%.4g")
    pd.DataFrame(cov).to_csv(out(cfg, "11_network", "coverage.csv"), index=False)
    pd.DataFrame(ks_).to_csv(out(cfg, "11_network", "hidden_factors.csv"), index=False)
    write_json(
        {
            "load_errors": err,
            "n_genes": len(genes),
            "n_metabolites": len(mets),
            "direct_pairs": {n: int((D == 2).sum()) for n, D in G["D"].items()},
            "n_rewired": len(G["RW"]),
        },
        out(cfg, "11_network", "info.json"),
    )


# ------------------------------------------------------------------ regime-level tests
def stage_tests(cfg):
    T = pd.read_csv(os.path.join(cfg["results_dir"], "08_gain", "cohorts.csv"))
    T = T[~T.key.str.contains("snRNA|SEAAD|FreshMicro|MCSA")]
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for (net, var), t in T.groupby(["network", "variant"]):
        for v in ("source", "total", "gain", "source_robust", "total_robust", "gain_robust", "CI_control"):
            u = t.groupby(["regime", "block"])[v].mean().reset_index()
            a, b = u[u.regime == "Cancer"][v].values, u[u.regime != "Cancer"][v].values
            if len(a) < 2 or len(b) < 2:
                continue
            x = np.r_[a, b]
            o = a.mean() - b.mean()
            nl = []
            for _ in range(20000):
                p = rng.permutation(x)
                nl.append(p[: len(a)].mean() - p[len(a) :].mean())
            rows.append(
                {
                    "network": net,
                    "variant": var,
                    "quantity": v,
                    "n_units_tumor": len(a),
                    "n_units_neuro": len(b),
                    "median_tumor": float(np.median(a)),
                    "median_neuro": float(np.median(b)),
                    "positive_tumor": int((a > 0).sum()),
                    "positive_neuro": int((b > 0).sum()),
                    "cliffs_delta": float(np.sign(np.subtract.outer(a, b)).mean()),
                    "p_permutation": float((np.sum(np.abs(nl) >= abs(o)) + 1) / 20001),
                }
            )
    pd.DataFrame(rows).to_csv(out(cfg, "12_tests", "regime_tests.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=STAGES + ("all",))
    a = ap.parse_args()
    cfg = {**RC.DEFAULTS, **DEF, **json.load(open(a.config))}
    for d in (cfg["results_dir"], cfg["data_dir"], cfg["state_dir"]):
        os.makedirs(d, exist_ok=True)
    setup_logging(out(cfg, "00_run", "variability.log"))
    sp = out(cfg, "00_run", "status_variability.json")
    st = json.load(open(sp)) if os.path.exists(sp) else {}
    RC.init(cfg)
    rc = 0
    for s in STAGES if a.stage == "all" else (a.stage,):
        mark = os.path.join(cfg["state_dir"], s + ".done")
        if os.path.exists(mark) and s != "tests":
            LOG.info("stage %s: already done", s)
            continue
        t0 = time.time()
        LOG.info("==== stage %s", s)
        try:
            globals()["stage_" + s](cfg)
            open(mark, "w").write(time.strftime("%F %T"))
            st[s] = {"status": "ok", "minutes": round((time.time() - t0) / 60, 1)}
        except Exception:  # noqa: BLE001
            LOG.error("stage %s failed:\n%s", s, traceback.format_exc())
            st[s] = {"status": "failed", "error": traceback.format_exc()[-1500:]}
            rc = 1
        write_json(st, sp)
        RC.package(cfg)
    LOG.info("status: %s", {k: v["status"] for k, v in st.items()})
    return rc


if __name__ == "__main__":
    sys.exit(main())

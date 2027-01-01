#!/usr/bin/env python
"""Run every analysis of the study and package the results.

Usage:  python run_pipeline.py --config /path/config.json [--threads 128]
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from infoflow import __version__  # noqa: E402
from infoflow import figures as F  # noqa: E402
from infoflow import module_a as A  # noqa: E402
from infoflow import module_b as B  # noqa: E402
from infoflow import regime as RG  # noqa: E402
from infoflow import validation as V  # noqa: E402
from infoflow.cohorts import load_all  # noqa: E402
from infoflow.mapping import GeneResolver, MetaboliteResolver, load_original_cache  # noqa: E402
from infoflow.prepare import coverage_row, prepare_cohort  # noqa: E402
from infoflow.recon import CURRENCY_BASE_IDS, Recon, build_graph, compute_ras, distances_from_gene  # noqa: E402
from infoflow.report import environment_info, md_table, sha256, zip_results  # noqa: E402
from infoflow.utils import COHORT_ORDER, LOG, load_config, setup_logging, timed, write_csv, write_json  # noqa: E402

STATE = {}
ERRORS = {}


def seed_for(*parts):
    h = 0
    for p in parts:
        for ch in str(p):
            h = (h * 131 + ord(ch)) % (2**31 - 1)
    return (STATE["cfg"]["seed"] + h) % (2**31 - 1)


def stage(name):
    def deco(fn):
        def wrapper(*a, **k):
            with timed(name):
                try:
                    return fn(*a, **k)
                except Exception as e:  # noqa: BLE001
                    LOG.error("Stage %s failed: %s\n%s", name, e, traceback.format_exc())
                    ERRORS[name] = traceback.format_exc()
                    return None

        return wrapper

    return deco


# ---------------------------------------------------------------------------
# Workers (fork: they read STATE)
# ---------------------------------------------------------------------------
def w_variant(args):
    key, variant = args
    prep = STATE["preps"][key]
    rng = np.random.default_rng(seed_for("variant", key, variant))
    df, stats, pws = A.run_variant(prep, variant, STATE["cfg"], rng, with_perm=True)
    per_sample = None
    if variant == "V0_original" and not df.empty:
        recs = []
        for k, (pw, _, _, _) in enumerate(pws):
            for i, sid in enumerate(prep.Tid.index):
                recs.append(
                    (
                        key,
                        pw,
                        sid,
                        bool(prep.healthy[i]),
                        stats["HT"][i, k],
                        stats["HR"][i, k],
                        stats["CR"][i, k],
                        stats["varT"][i, k],
                        stats["varR"][i, k],
                        stats["CI"][i, k],
                    )
                )
        per_sample = pd.DataFrame(recs, columns=["Cohort", "Pathway", "Sample", "Control", "H_T", "H_R", "CR", "var_T", "var_R", "CI"])
    return key, variant, df, per_sample


def w_geneperm(args):
    key, chunk, n = args
    prep = STATE["preps"][key]
    df = A.gene_label_permutation(prep, STATE["cfg"], seed_for("geneperm", key, chunk), n)
    df["perm"] = df["perm"] + chunk * 10000
    df["Cohort"] = key
    return df


def w_validation(key):
    prep = STATE["preps"][key]
    cfg = STATE["cfg"]
    v0 = STATE["v0"]
    out = {"conc": [], "null": {}, "pw": [], "pwsum": [], "cmp": None, "cmp_detail": None}
    n = prep.Tid.shape[0]
    ras0 = compute_ras(prep.recon, n, prep.leaves_original(), "original", "minsum")
    ras3 = compute_ras(prep.recon, n, prep.leaves_gene(), "gene_level", "minsum")
    for lab, ras in (("V0_original", ras0), ("V3_gene_level", ras3)):
        for samples in ("all", "disease"):
            df, nul = V.concordance(prep, ras, lab, 200, seed_for("conc", key, lab, samples), samples)
            out["conc"].append(df)
            out["null"][(key, lab, samples)] = nul
        d, s = V.pathway_level_concordance(prep, ras, lab)
        out["pw"].append(d)
        out["pwsum"].append(s)
    t = v0[v0["Cohort"] == key]
    if not t.empty:
        out["cmp"], out["cmp_detail"] = V.method_comparison(prep, t, ras0, cfg["alpha"])
        out["cmp_detail"]["Cohort"] = key
    return key, out


def w_pairs(args):
    key, mode, gname = args
    prep = STATE["preps"][key]
    cfg = STATE["cfg"]
    G = STATE["graphs"][gname]
    df, tg, tm = B.compute_pairs(prep, mode, gname, G, gname == "no_currency", cfg, seed_for("mi", key, mode, gname))
    dec = None
    if not df.empty:
        rng = np.random.default_rng(seed_for("boot", key, mode, gname))
        dec = B.decay_summary(df, min(cfg["n_bootstrap"], 1000), rng)
    return key, mode, gname, df, dec, tg, tm


def w_rewire(i):
    cfg = STATE["cfg"]
    return B.rewired_distances(STATE["recon"], STATE["rewire_needed"], cfg["rewire_swaps_per_edge"], seed_for("rewire", i))


def w_resample(args):
    key, kind, reps, n_target, m_target = args
    prep = STATE["preps"][key]
    cfg = STATE["cfg"]
    G = STATE["graphs"]["original"]
    recon = prep.recon
    mode = "pooled" if kind == "samples_pooled" else "disease"
    feats = STATE["features"].get((key, mode, "original"))
    if feats is None:
        return []
    genes, mets = feats
    all_m = list(prep.M.columns)
    dist_cache = {g: distances_from_gene(G, recon, g, all_m, False) for g in genes}
    rng = np.random.default_rng(seed_for("resample", key, kind))
    base_idx = np.where(B.mode_mask(prep, mode))[0]
    rows = []
    for r in range(reps):
        if kind == "samples_disease":
            if len(base_idx) < n_target:
                break
            idx = np.sort(rng.choice(base_idx, n_target, replace=False))
            df, _, _ = B.compute_pairs(
                prep,
                mode,
                "original",
                G,
                False,
                cfg,
                int(rng.integers(1 << 30)),
                n_perm=cfg["n_perm_mi_resampling"],
                sample_idx=idx,
                genes=genes,
                mets=mets,
                dist_cache=dist_cache,
            )
            target = n_target
        elif kind == "samples_pooled":
            if len(base_idx) < n_target:
                break
            h = prep.healthy
            n_c = int(round(n_target * h.mean()))
            n_c = min(max(n_c, 2), int(h.sum()))
            n_d = min(n_target - n_c, int((~h).sum()))
            idx = np.sort(np.concatenate([rng.choice(np.where(h)[0], n_c, replace=False), rng.choice(np.where(~h)[0], n_d, replace=False)]))
            df, _, _ = B.compute_pairs(
                prep,
                mode,
                "original",
                G,
                False,
                cfg,
                int(rng.integers(1 << 30)),
                n_perm=cfg["n_perm_mi_resampling"],
                sample_idx=idx,
                genes=genes,
                mets=mets,
                dist_cache=dist_cache,
            )
            target = n_target
        else:  # coverage_disease
            if len(all_m) < m_target:
                break
            sub = list(rng.choice(all_m, m_target, replace=False))
            df, _, _ = B.compute_pairs(
                prep,
                mode,
                "original",
                G,
                False,
                cfg,
                int(rng.integers(1 << 30)),
                n_perm=cfg["n_perm_mi_resampling"],
                met_subset=sub,
                genes=genes,
                dist_cache=dist_cache,
            )
            target = m_target
        if df.empty:
            continue
        s = B.resample_summary(df, r, kind, target)
        s.update({"Cohort": key, "Regime": prep.regime})
        rows.append(s)
    return rows


WORKERS = {
    "variant": w_variant,
    "geneperm": w_geneperm,
    "validation": w_validation,
    "pairs": w_pairs,
    "rewire": w_rewire,
    "resample": w_resample,
}


def run_safe(payload):
    name, args = payload
    try:
        return WORKERS[name](args)
    except Exception:  # noqa: BLE001
        return ("__ERROR__", name, repr(args)[:300], traceback.format_exc())


def pmap(name, tasks):
    """Run tasks in a fresh fork pool (so workers see the current STATE).
    Failed tasks are logged and recorded, not fatal."""
    ctx = mp.get_context("fork")
    n = max(1, min(STATE["cfg"]["threads"], len(tasks)))
    out = []
    with ctx.Pool(processes=n) as pool:
        for r in pool.imap_unordered(run_safe, [(name, t) for t in tasks]):
            if isinstance(r, tuple) and len(r) == 4 and r[0] == "__ERROR__":
                LOG.error("Task %s %s failed:\n%s", r[1], r[2], r[3])
                ERRORS[f"task_{r[1]}_{r[2][:60]}"] = r[3]
                continue
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
@stage("load_and_map")
def stage_load(cfg, out):
    recon = Recon(cfg["recon_path"])
    STATE["recon"] = recon
    tcache, mcache, cpath = ({}, {}, None)
    if cfg.get("use_original_mapping_cache", True):
        tcache, mcache, cpath = load_original_cache(cfg.get("original_mapping_cache_candidates", []))
    syn = {}
    if cfg.get("synonym_mapping_path") and os.path.exists(cfg["synonym_mapping_path"]):
        with open(cfg["synonym_mapping_path"], encoding="utf-8") as f:
            syn = json.load(f)
    refmet = {}
    if cfg.get("refmet_cache_path") and os.path.exists(cfg["refmet_cache_path"]):
        with open(cfg["refmet_cache_path"], encoding="utf-8") as f:
            refmet = json.load(f)
    gres = GeneResolver(recon, cfg.get("hgnc_path"), cfg.get("uniprot_idmapping_path"), tcache)
    mres = MetaboliteResolver(recon, refmet, syn, mcache)
    cohorts, errors = load_all(cfg)
    for k, e in errors.items():
        ERRORS[f"load_{k}"] = e
    preps, cov, grec, mrec, csum = {}, [], [], [], []
    for key in COHORT_ORDER:
        if key not in cohorts:
            continue
        c = cohorts[key]
        p = prepare_cohort(c, recon, gres, mres, cfg)
        preps[key] = p
        cov.append(coverage_row(p, recon))
        grec.append(p.gene_records)
        mrec.append(p.met_records)
        csum.append(
            {
                "Cohort": key,
                "Regime": c.regime,
                "source": c.source,
                "n_disease": c.n_sick,
                "n_control": c.n_ctrl,
                **{k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in c.notes.items()},
            }
        )
    STATE["preps"] = preps
    d = os.path.join(out, "01_cohorts")
    cov_df = pd.DataFrame(cov)
    write_csv(cov_df, os.path.join(d, "coverage.csv"))
    write_csv(pd.DataFrame(csum), os.path.join(d, "cohort_summary.csv"))
    pd.concat(grec).to_csv(os.path.join(d, "mapping_genes.csv.gz"), index=False)
    write_csv(pd.concat(mrec), os.path.join(d, "mapping_metabolites.csv"))
    write_json(
        {k: c.notes.get("label_resolution") for k, c in cohorts.items() if c.regime == "Neuro"},
        os.path.join(d, "neuro_label_resolution.json"),
    )
    write_json(
        {"original_mapping_cache_used": cpath, "synonym_file_used": bool(syn), "refmet_names_cached": len(refmet)},
        os.path.join(d, "mapping_resources.json"),
    )
    STATE["coverage"] = cov_df
    STATE["cohort_summary"] = pd.DataFrame(csum)
    return preps


@stage("module_A_variants")
def stage_module_a(cfg, out):
    tasks = [(k, v) for k in STATE["preps"] for v in A.VARIANTS]
    tables, per_sample = {}, []
    for key, variant, df, ps in pmap("variant", tasks):
        tables.setdefault(variant, []).append(df)
        if ps is not None:
            per_sample.append(ps)
        LOG.info("Module A done: %s %s (%d pathways)", key, variant, len(df))
    tables = {v: pd.concat(t, ignore_index=True) for v, t in tables.items()}
    d = os.path.join(out, "02_moduleA")
    allv = pd.concat(tables.values(), ignore_index=True)
    allv.to_csv(os.path.join(d, "pathway_tables_all_variants.csv.gz"), index=False)
    write_csv(tables["V0_original"], os.path.join(d, "V0_original_pathway_table.csv"))
    if per_sample:
        pd.concat(per_sample).to_csv(os.path.join(d, "V0_per_sample_CR_CI.csv.gz"), index=False)
    rob = RG.robustness_summary(tables, sig_def="either_welch", alpha=cfg["alpha"])
    write_csv(rob, os.path.join(d, "robustness_variants.csv"))
    STATE["tables"] = tables
    STATE["v0"] = tables["V0_original"]
    return tables


@stage("module_A_gene_label_permutation")
def stage_geneperm(cfg, out):
    n = cfg["n_perm_gene_labels"]
    if n <= 0:
        return None
    chunk = 10
    tasks = [(k, c, min(chunk, n - c * chunk)) for k in STATE["preps"] for c in range(int(np.ceil(n / chunk)))]
    res = pd.concat(pmap("geneperm", tasks), ignore_index=True)
    v0 = STATE["v0"]
    rows = []
    for (c, pw), g in res.groupby(["Cohort", "Pathway"]):
        o = v0[(v0["Cohort"] == c) & (v0["Pathway"] == pw)]
        if o.empty:
            continue
        o = o.iloc[0]
        rows.append(
            {
                "Cohort": c,
                "Regime": o["Regime"],
                "Pathway": pw,
                "dCR_obs": o["dCR"],
                "dCI_obs": o["dCI"],
                "perm_median_abs_dCR": g["dCR"].abs().median(),
                "perm_median_abs_dCI": g["dCI"].abs().median(),
                "p_geneperm_dCR": (np.sum(g["dCR"].abs() >= abs(o["dCR"])) + 1) / (len(g) + 1),
                "p_geneperm_dCI": (np.sum(g["dCI"].abs() >= abs(o["dCI"])) + 1) / (len(g) + 1),
                "n_perm": len(g),
            }
        )
    df = pd.DataFrame(rows)
    d = os.path.join(out, "02_moduleA")
    write_csv(df, os.path.join(d, "gene_label_permutation_by_pathway.csv"))
    sig = RG.SIG_DEFS["either_welch"](v0, cfg["alpha"]).fillna(False)
    sigset = set(map(tuple, v0.loc[sig, ["Cohort", "Pathway"]].values))
    df["significant_V0"] = [(c, p) in sigset for c, p in zip(df["Cohort"], df["Pathway"])]
    summ = []
    for scope, s in (("significant_V0", df[df["significant_V0"]]), ("all", df)):
        for reg in ("Cancer", "Neuro"):
            x = s[s["Regime"] == reg]
            if x.empty:
                continue
            summ.append(
                {
                    "scope": scope,
                    "Regime": reg,
                    "n": len(x),
                    "median_abs_dCR_obs": x["dCR_obs"].abs().median(),
                    "median_abs_dCR_geneperm": x["perm_median_abs_dCR"].median(),
                    "median_abs_dCI_obs": x["dCI_obs"].abs().median(),
                    "median_abs_dCI_geneperm": x["perm_median_abs_dCI"].median(),
                    "frac_p_geneperm_dCR_lt_0.05": (x["p_geneperm_dCR"] < 0.05).mean(),
                    "frac_p_geneperm_dCI_lt_0.05": (x["p_geneperm_dCI"] < 0.05).mean(),
                }
            )
    write_csv(pd.DataFrame(summ), os.path.join(d, "gene_label_permutation_summary.csv"))
    STATE["geneperm_summary"] = pd.DataFrame(summ)
    return df


@stage("regime_statistics")
def stage_regime(cfg, out):
    d = os.path.join(out, "03_regime")
    rng = np.random.default_rng(seed_for("regime"))
    res = {}
    for vname in ("V0_original", "V3_gene_level_gpr"):
        t = STATE["tables"].get(vname)
        if t is None or t.empty:
            continue
        r = RG.regime_tables(t, cfg, rng)
        for k, df in r.items():
            write_csv(df, os.path.join(d, f"{vname}__{k}.csv"))
        res[vname] = r
    v0 = STATE["v0"]
    bd = RG.burden_and_drivers(v0, cfg)
    write_csv(bd["burden"], os.path.join(d, "V0_original__burden.csv"))
    for k, v in bd.items():
        if k.startswith("drivers_") or k.startswith("shift_table_"):
            write_csv(v, os.path.join(d, f"V0_original__{k}.csv"))
    write_json({k: v for k, v in bd.items() if k.startswith("burden_perm")}, os.path.join(d, "V0_original__burden_permutation.json"))
    pen = RG.penetrance(v0, cfg)
    write_csv(pen, os.path.join(d, "V0_original__penetrance.csv"))
    pca = RG.pca_tables(v0, cfg=cfg)
    for k, v in pca.items():
        write_csv(v, os.path.join(d, f"V0_original__{k}.csv"))
    res["burden"] = bd
    res["penetrance"] = pen
    STATE["regime"] = res
    return res


@stage("validation_and_method_comparison")
def stage_validation(cfg, out):
    d = os.path.join(out, "05_validation")
    conc, nulls, pw, pws, cmp_, cmpd = [], {}, [], [], [], []
    for key, o in pmap("validation", list(STATE["preps"])):
        conc += o["conc"]
        nulls.update(o["null"])
        pw += o["pw"]
        pws += o["pwsum"]
        if o["cmp"] is not None:
            cmp_.append(o["cmp"])
            cmpd.append(o["cmp_detail"])
    conc = pd.concat(conc, ignore_index=True)
    conc.to_csv(os.path.join(d, "concordance_per_metabolite.csv.gz"), index=False)
    cs = V.concordance_summary(conc, nulls)
    write_csv(cs, os.path.join(d, "concordance_summary.csv"))
    write_csv(pd.concat(pw, ignore_index=True), os.path.join(d, "pathway_level_shifts.csv"))
    write_csv(pd.DataFrame(pws), os.path.join(d, "pathway_level_concordance_summary.csv"))
    if cmp_:
        write_csv(pd.concat(cmp_, ignore_index=True), os.path.join(d, "method_comparison.csv"))
        pd.concat(cmpd, ignore_index=True).to_csv(os.path.join(d, "method_comparison_detail.csv.gz"), index=False)
    STATE["validation"] = {
        "summary": cs,
        "pathway": pd.DataFrame(pws),
        "comparison": pd.concat(cmp_, ignore_index=True) if cmp_ else pd.DataFrame(),
    }


@stage("module_B_mutual_information")
def stage_module_b(cfg, out):
    d = os.path.join(out, "04_moduleB")
    tasks = []
    for key, p in STATE["preps"].items():
        for gname in ("original", "no_currency"):
            for mode in ("pooled", "disease", "control"):
                if mode == "control" and (int(p.healthy.sum()) < cfg["min_group_n_for_mi"] or gname != "original"):
                    continue
                if mode == "disease" and int((~p.healthy).sum()) < cfg["min_group_n_for_mi"]:
                    continue
                tasks.append((key, mode, gname))
    pairs, decs, feats = [], [], {}
    for key, mode, gname, df, dec, tg, tm in pmap("pairs", tasks):
        if not df.empty:
            pairs.append(df)
            decs.append(dec)
        feats[(key, mode, gname)] = (tg, tm)
        LOG.info("MI done: %s %s %s (%d pairs)", key, mode, gname, len(df))
    STATE["features"] = feats
    pairs = pd.concat(pairs, ignore_index=True)
    dec = pd.concat(decs, ignore_index=True)
    pairs.to_csv(os.path.join(d, "MI_pairs_all.csv.gz"), index=False)
    write_csv(dec, os.path.join(d, "decay_summary_by_cohort.csv"))
    sc, flagged = B.longrange_pairs(pairs)
    write_csv(sc, os.path.join(d, "longrange_pairs_counts_fractions.csv"))
    hub_rows, hub_tables = [], {}
    for (mode, gname), fl in flagged.items():
        for col in [c for c in fl.columns if c.startswith("sc_")]:
            h = B.hubs(fl, col)
            if h.empty:
                continue
            h.insert(0, "definition", col)
            h.insert(0, "graph", gname)
            h.insert(0, "mode", mode)
            hub_tables[(mode, gname, col)] = h
            hub_rows.append(h)
    if hub_rows:
        write_csv(pd.concat(hub_rows, ignore_index=True), os.path.join(d, "hub_genes_all_definitions.csv"))
    # tumor-vs-normal effect size of hub genes (composition check)
    hub_syms = set()
    for h in hub_tables.values():
        hub_syms |= set(h.loc[h["is_hub"], "Gene_symbol"])
    de = []
    for key, p in STATE["preps"].items():
        if p.regime != "Cancer":
            continue
        T = p.Tsym
        if p.linear_scale:
            T = np.log2(T.clip(lower=0) + 1)
        for s in sorted(hub_syms & set(T.columns)):
            x = T[s].values
            a, b = x[~p.healthy], x[p.healthy]
            sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / max(len(a) + len(b) - 2, 1))
            de.append(
                {
                    "Cohort": key,
                    "Gene": s,
                    "mean_tumor": a.mean(),
                    "mean_normal": b.mean(),
                    "cohens_d_tumor_minus_normal": (a.mean() - b.mean()) / sd if sd > 0 else np.nan,
                }
            )
    write_csv(pd.DataFrame(de), os.path.join(d, "hub_genes_tumor_vs_normal_effect.csv"))
    write_csv(pd.DataFrame({"currency_base_id": CURRENCY_BASE_IDS}), os.path.join(d, "currency_metabolites.csv"))
    # regime comparison of decay slopes
    comp = []
    for (mode, gname), g in dec.groupby(["mode", "graph"]):
        for metric in ("slope_MI", "slope_excess", "beta_power"):
            if metric not in g:
                continue
            cv = g.set_index("Cohort")[metric].dropna().to_dict()
            neuro = [c for c in cv if c in ("AD1", "AD2", "MCI")]
            if neuro and len(cv) > len(neuro):
                obs, p1, p2, narr = RG.cohort_permutation_p(cv, neuro)
                comp.append(
                    {
                        "mode": mode,
                        "graph": gname,
                        "metric": metric,
                        "cancer_mean": np.mean([v for k, v in cv.items() if k not in neuro]),
                        "neuro_mean": np.mean([cv[k] for k in neuro]),
                        "diff": obs,
                        "p_perm_one_sided": p1,
                        "p_perm_two_sided": p2,
                        "n_arrangements": narr,
                    }
                )
    write_csv(pd.DataFrame(comp), os.path.join(d, "decay_regime_comparison.csv"))
    STATE["pairs"], STATE["decay"], STATE["sc"], STATE["hubs"] = pairs, dec, sc, hub_tables
    STATE["decay_cmp"] = pd.DataFrame(comp)
    STATE["hub_de"] = pd.DataFrame(de)


@stage("module_B_rewired_networks")
def stage_rewire(cfg, out):
    n = cfg["n_rewired_networks"]
    if n <= 0:
        return None
    pairs = STATE["pairs"]
    sub = pairs[(pairs["graph"] == "original") & (pairs["mode"].isin(["pooled", "disease"]))]
    needed = {}
    for g, m in zip(sub["Gene"], sub["Metabolite"]):
        needed.setdefault(g, set()).add(m)
    needed = {g: sorted(m) for g, m in needed.items()}
    STATE["rewire_needed"] = needed
    rew = pmap("rewire", list(range(n)))
    res = B.rewired_comparison(sub, rew)
    write_csv(res, os.path.join(out, "04_moduleB", "rewired_network_null.csv"))
    STATE["rewired"] = res
    return res


@stage("module_B_matched_resampling")
def stage_resample(cfg, out):
    preps = STATE["preps"]
    n_dis = [int((~p.healthy).sum()) for p in preps.values()]
    n_all = [len(p.healthy) for p in preps.values()]
    m_all = [p.M.shape[1] for p in preps.values()]
    nt_d = max(10, int(np.floor(0.9 * min(n_dis))))
    nt_p = max(10, int(np.floor(0.9 * min(n_all))))
    mt = int(min(m_all))
    reps = cfg["n_resamples"]
    tasks = []
    for key in preps:
        tasks.append((key, "samples_disease", reps, nt_d, mt))
        tasks.append((key, "samples_pooled", reps, nt_p, mt))
        tasks.append((key, "coverage_disease", reps, nt_d, mt))
    rows = []
    for r in pmap("resample", tasks):
        rows += r
    df = pd.DataFrame(rows)
    d = os.path.join(out, "04_moduleB")
    df.to_csv(os.path.join(d, "matched_resampling_replicates.csv.gz"), index=False)
    num = [c for c in df.columns if c not in ("rep", "kind", "target", "Cohort", "Regime")]
    summ = df.groupby(["kind", "target", "Cohort", "Regime"])[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    write_csv(summ, os.path.join(d, "matched_resampling_summary.csv"))
    write_json(
        {"n_target_disease": nt_d, "n_target_pooled": nt_p, "metabolite_target": mt}, os.path.join(d, "matched_resampling_targets.json")
    )
    STATE["resampling"] = summ
    return summ


@stage("figures")
def stage_figures(cfg, out):
    d = os.path.join(out, "06_figures")
    if "decay" in STATE:
        F.fig_mi_decay(STATE["decay"], d)
    if "pairs" in STATE:
        for mode in ("pooled", "disease"):
            F.fig_violin(STATE["pairs"], d, mode=mode)
    if "sc" in STATE:
        for df_ in ("sc_null_bh", "sc_pooled_layer95"):
            F.fig_supercomm(STATE["sc"], d, definition=df_)
    if "v0" in STATE:
        v0 = STATE["v0"]
        F.fig_state_space(v0, RG.SIG_DEFS["either_welch"](v0, cfg["alpha"]).fillna(False), d)
    if "validation" in STATE:
        F.fig_validation(STATE["validation"]["summary"], d)
    if "regime" in STATE:
        F.fig_burden(STATE["regime"]["burden"]["burden"], d)


@stage("summary_report")
def stage_summary(cfg, out, t0):
    L = []
    w = L.append
    w("# Results summary\n")
    w(
        f"Pipeline version {__version__}; run finished {time.strftime('%Y-%m-%d %H:%M:%S')}; "
        f"wall time {(time.time()-t0)/60:.1f} min; threads {cfg['threads']}.\n"
    )
    if ERRORS:
        w("## Stage errors\n")
        for k, v in ERRORS.items():
            w(f"- **{k}**: `{v.strip().splitlines()[-1]}` (full traceback in 00_run/errors.json)")
        w("")
    w("## 1. Cohorts, pairing, labels, coverage \n")
    if "coverage" in STATE:
        w(md_table(STATE["coverage"]))
    if "cohort_summary" in STATE:
        cs = STATE["cohort_summary"]
        keep = [
            c
            for c in (
                "Cohort",
                "source",
                "n_disease",
                "n_control",
                "label_disagreements",
                "rows_transcriptome",
                "rows_metabolome",
                "paired_ids_total",
                "paired_label_counts",
                "T_duplicate_ids",
                "T_dropped_missing",
                "M_dropped_missing",
                "M_imputed",
            )
            if c in cs
        ]
        w(md_table(cs[keep]))
    if "tables" in STATE:
        v0 = STATE["v0"]
        w("## 2. Module A, reference variant V0\n")
        w(f"Pathway-cohort pairs tested: {len(v0)}.\n")
        r = STATE.get("regime", {}).get("V0_original", {})
        if r:
            sc = r["significance_counts"]
            w("### Significant pathway counts per definition\n")
            w(md_table(sc))
            w("### Quadrants\n")
            w(md_table(r["quadrants"]))
            w("### Fisher Q1 enrichment\n")
            w(md_table(r["fisher_q1"]))
            w("### One-sample tests against the healthy reference\n")
            w(md_table(r["one_sample"]))
            w("### Direct between-regime comparison\n")
            w(md_table(r["between_regime"]))
        w("### Robustness variants: sign preservation of significant V0 shifts\n")
        rob = os.path.join(out, "02_moduleA", "robustness_variants.csv")
        if os.path.exists(rob):
            w(md_table(pd.read_csv(rob)))
        if "geneperm_summary" in STATE:
            w("### Gene-label permutation (mapping-architecture control)\n")
            w(md_table(STATE["geneperm_summary"]))
        r3 = STATE.get("regime", {}).get("V3_gene_level_gpr", {})
        if r3:
            w("### V3 (gene-level GPR) significance counts\n")
            w(md_table(r3["significance_counts"]))
    if "regime" in STATE:
        bd = STATE["regime"]["burden"]
        w("## 3. Burden, drivers, penetrance\n")
        b = bd["burden"].copy()
        w(md_table(b))
        w("Permutation test of burden separation (exact; AD1+MCI kept together):\n")
        w("```\n" + json.dumps({k: v for k, v in bd.items() if k.startswith("burden_perm")}, indent=1, default=str) + "\n```\n")
        dr = bd.get("drivers_all_pathways")
        if dr is not None:
            w("Top drivers (all pathways, mean M per regime):\n")
            w(md_table(dr.groupby("Regime").head(10)))
        pen = STATE["regime"]["penetrance"]
        w("Penetrance:\n")
        w(md_table(pen.head(25)))
    if "decay" in STATE:
        w("## 4. Module B: mutual information by distance\n")
        dec = STATE["decay"]
        cols = [
            c
            for c in dec.columns
            if c.startswith(
                (
                    "Cohort",
                    "mode",
                    "graph",
                    "n_samples",
                    "n_L",
                    "n_>=",
                    "meanMI_",
                    "meanNull_",
                    "meanExcess_",
                    "slope_MI",
                    "slope_excess",
                    "beta_power",
                )
            )
        ]
        w(md_table(dec[cols].sort_values(["graph", "mode", "Cohort"]), max_rows=80))
        reg = (
            dec.groupby(["graph", "mode", "Regime"])[[c for c in dec.columns if c.startswith(("meanMI_", "meanNull_", "meanExcess_"))]]
            .mean()
            .reset_index()
        )
        w("Regime means of cohort means:\n")
        w(md_table(reg))
        if "decay_cmp" in STATE:
            w("Regime comparison of decay parameters (exact cohort permutation):\n")
            w(md_table(STATE["decay_cmp"]))
    if "rewired" in STATE:
        w("### Degree-preserving rewired networks\n")
        w(md_table(STATE["rewired"]))
    if "resampling" in STATE:
        w("### Matched resampling (sample size / metabolite coverage)\n")
        rs = STATE["resampling"]
        cols = [
            c for c in rs.columns if c.startswith(("kind", "target", "Cohort", "meanMI_", "meanExcess_", "frac_longrange", "slope_MI_mean"))
        ]
        w(md_table(rs[cols], max_rows=80))
    if "sc" in STATE:
        sc = STATE["sc"]
        w("### Long-range gene-metabolite pairs (L >= 4)\n")
        w(md_table(sc[sc["graph"] == "original"].sort_values(["mode", "definition", "Cohort", "Layer"]), max_rows=150))
    if "hubs" in STATE:
        w("### Hub genes\n")
        for (mode, gname, col), h in STATE["hubs"].items():
            if gname != "original":
                continue
            hh = h[h["is_hub"]]
            w(f"- {mode} / {col}: " + ", ".join(f"{a}({b})" for a, b in zip(hh["Gene_symbol"], hh["degree"])))
        w("")
    if "hub_de" in STATE and not STATE["hub_de"].empty:
        w("Tumor-vs-normal effect size (Cohen's d) of hub genes:\n")
        w(md_table(STATE["hub_de"].pivot_table(index="Gene", columns="Cohort", values="cohens_d_tumor_minus_normal").reset_index()))
    if "validation" in STATE:
        w("## 5. Reactionome vs measured metabolome and method comparison\n")
        w(md_table(STATE["validation"]["summary"]))
        w(md_table(STATE["validation"]["pathway"]))
        w(md_table(STATE["validation"]["comparison"].drop(columns=["unique_pathways"], errors="ignore")))
    with open(os.path.join(out, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def preflight(config_path):
    cfg = load_config(config_path)
    STATE["cfg"] = cfg
    out = os.path.join(os.path.dirname(cfg["results_dir"]), "preflight")
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "01_cohorts"), exist_ok=True)
    setup_logging(os.path.join(out, "preflight.log"))
    stage_load(cfg, out)
    lines = ["", "=" * 78, "PREFLIGHT REPORT", "=" * 78]
    cov = STATE.get("coverage")
    if cov is not None:
        cols = [
            "Cohort",
            "n_disease",
            "n_control",
            "mapped_genes",
            "pct_of_recon_gene_entries",
            "mapped_metabolites",
            "pct_metabolites_mapped",
            "transcriptome_linear_scale",
        ]
        lines.append(cov[cols].to_string(index=False))
    lab = os.path.join(out, "01_cohorts", "neuro_label_resolution.json")
    if os.path.exists(lab):
        with open(lab) as f:
            lr = json.load(f)
        for k, v in lr.items():
            if v:
                lines.append(f"{k}: label column = {v.get('chosen_column')} ({v.get('rule')}); counts = {v.get('counts')}")
    missing = [k for k in COHORT_ORDER if k not in STATE.get("preps", {})]
    lines.append("")
    if cov is not None:
        low = cov[cov["pct_of_recon_symbols"] < 30]
        for _, r in low.iterrows():
            lines.append(
                f"!! LOW GENE MAPPING in {r['Cohort']}: {r['mapped_genes']} Recon3D genes "
                f"({r['pct_of_recon_symbols']}%). Check that resources/HUMAN_9606_idmapping_selected.tab.gz "
                f"and hgnc_complete_set.txt were downloaded (fetch_resources.py)."
            )
        if len(low):
            missing = missing + [f"{c}(low mapping)" for c in low["Cohort"]]
    if missing:
        lines.append(f"!! COHORTS NOT LOADED: {missing}")
        for k, e in ERRORS.items():
            lines.append(f"   {k}: {e.strip().splitlines()[-1]}")
        lines.append("!! These cohorts will be missing from the results; the zip contains this report (00_run/preflight_*.txt).")
    else:
        lines.append("All 9 cohorts loaded, paired, labelled and mapped.")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(out, "preflight_report.txt"), "w") as f:
        f.write(txt)
    return 0 if not missing else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--preflight", action="store_true", help="only load, pair, label and map the cohorts; print a report and exit")
    args = ap.parse_args()
    if args.preflight:
        return preflight(args.config)
    t0 = time.time()
    cfg = load_config(args.config)
    if args.threads:
        cfg["threads"] = args.threads
    out = cfg["results_dir"]
    if os.path.exists(out):
        shutil.rmtree(out)
    for sub in ("00_run", "01_cohorts", "02_moduleA", "03_regime", "04_moduleB", "05_validation", "06_figures"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    setup_logging(os.path.join(out, "00_run", "pipeline.log"))
    LOG.info("infoflow %s; config %s; threads %d", __version__, args.config, cfg["threads"])
    STATE["cfg"] = cfg
    write_json(cfg, os.path.join(out, "00_run", "config_used.json"))
    write_json(environment_info(), os.path.join(out, "00_run", "environment.json"))
    manifest = {}
    for k in ("recon_path", "hgnc_path", "uniprot_idmapping_path", "refmet_cache_path", "synonym_mapping_path"):
        p = cfg.get(k)
        if p and os.path.exists(p):
            manifest[k] = {"path": p, "bytes": os.path.getsize(p), "sha256": sha256(p)}
    for root in (cfg["trans_dir"], cfg["metab_dir"]):
        for fn in sorted(os.listdir(root)):
            if fn.endswith(".csv"):
                p = os.path.join(root, fn)
                manifest[p] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    for study in ("ROSMAP", "MayoRNASeq"):
        for fn in (
            "transcriptomics_processed.csv",
            "metabolomics_processed.csv",
            "transcriptomics_metadata.csv",
            "metabolomics_metadata.csv",
        ):
            p = os.path.join(cfg["processed_root"], study, fn)
            if os.path.exists(p):
                manifest[p] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    write_json(manifest, os.path.join(out, "00_run", "input_manifest.json"))

    stage_load(cfg, out)
    if not STATE.get("preps"):
        LOG.error("No cohort could be loaded; packaging logs only.")
    else:
        with timed("build_graphs"):
            STATE["graphs"] = {"original": build_graph(STATE["recon"], False), "no_currency": build_graph(STATE["recon"], True)}
        stage_module_a(cfg, out)
        if "v0" in STATE:
            stage_geneperm(cfg, out)
            stage_regime(cfg, out)
            stage_validation(cfg, out)
        stage_module_b(cfg, out)
        if "pairs" in STATE:
            stage_rewire(cfg, out)
            stage_resample(cfg, out)
        stage_figures(cfg, out)
    stage_summary(cfg, out, t0)
    write_json(ERRORS, os.path.join(out, "00_run", "errors.json"))
    zip_path = cfg["zip_path"]
    n, skipped = zip_results(out, zip_path)
    LOG.info("Packaged %d files into %s (skipped large: %s)", n, zip_path, skipped)
    LOG.info("DONE in %.1f min; stage errors: %d", (time.time() - t0) / 60, len(ERRORS))
    # the zip is written after the log line above; re-add the final log
    import zipfile

    with zipfile.ZipFile(zip_path, "a") as z:
        z.write(os.path.join(out, "00_run", "pipeline.log"), os.path.join(os.path.basename(out), "00_run", "pipeline_final.log"))
    return 0 if not ERRORS else 2


if __name__ == "__main__":
    sys.exit(main())

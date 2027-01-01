#!/usr/bin/env python
"""Replication and composition analyses for Module A.

Usage:  python run_replication.py --config replication_config.json [--stage fetch|analyze|all] [--threads N]

fetch   : TCGA (GDC, open access), ESTIMATE gene sets (CRAN), and AMP-AD files
          (located on disk; missing ones fetched from Synapse when a token is set)
analyze : Module A (variant V4) in every cohort, composition adjustment, mapping
          decomposition test, effect-size calibration, regime-level tests, figures
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
import traceback
import warnings
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from infoflow import replication as RP  # noqa: E402
from infoflow import sources as S  # noqa: E402
from infoflow.cohorts import (
    Cohort,
    _numeric,
    _read_indexed,
    clean_missing,
    load_all,
    merge_clinical,  # noqa: E402
    read_metadata,
    resolve_neuro_labels,
)
from infoflow.mapping import GeneResolver, MetaboliteResolver, load_original_cache  # noqa: E402
from infoflow.prepare import prepare_cohort  # noqa: E402
from infoflow.recon import Recon  # noqa: E402
from infoflow.utils import LOG, load_config, setup_logging, write_json  # noqa: E402

STATE = {}
DISPLAY = {
    "breast": "Breast",
    "ccRCC3": "ccRCC3",
    "ccRCC4": "ccRCC4",
    "coad": "COAD",
    "pdac": "PDAC",
    "prostat": "Prostate",
    "AD1": "AD1",
    "AD2": "AD2",
    "MCI": "MCI",
}
DISC_BLOCK = {"AD1": "ROSMAP_paired", "MCI": "ROSMAP_paired", "AD2": "Mayo_paired"}


def rep_defaults(cfg):
    d = {
        "min_normals": 20,
        "max_tumors": 150,
        "min_group": 15,
        "seed": 20261210,
        "n_bootstrap": 2000,
        "n_perm_sample_labels": 10000,
        "threads": 32,
        "ampad_roots": [],
        "synapse_token_file": "",
        "tcga_projects": [],
        "ampad_fallback_roots": [],
        "ampad_harmonized_studies": ["MSBB"],
    }
    for k, v in d.items():
        cfg.setdefault(k, v)
    return cfg


def token(cfg):
    t = os.environ.get("SYNAPSE_AUTH_TOKEN", "").strip()
    for p in [cfg.get("synapse_token_file", ""), os.path.expanduser("~/.synapse_token")]:
        if not t and p and os.path.exists(p):
            t = open(p).read().strip()
    return t


# --------------------------------------------------------------------------- fetch
def stage_fetch(cfg):
    inv = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}
    sess = S._session()
    os.makedirs(cfg["tcga_dir"], exist_ok=True)
    try:
        if cfg["tcga_projects"]:
            projects = {p: None for p in cfg["tcga_projects"]}
            allc = {}
        else:
            projects, allc = S.tcga_projects_with_normals(sess, cfg["min_normals"])
        inv["tcga_normal_counts_all_projects"] = allc
        inv["tcga_projects"] = list(projects)
        LOG.info("TCGA projects with >= %d normals: %s", cfg["min_normals"], projects)
        for p in projects:
            try:
                S.fetch_tcga_project(sess, p, cfg["tcga_dir"], cfg["max_tumors"], cfg["seed"])
            except Exception as e:  # noqa: BLE001
                LOG.error("TCGA %s failed: %s", p, e)
                inv.setdefault("tcga_errors", {})[p] = repr(e)
    except Exception as e:  # noqa: BLE001
        LOG.error("TCGA listing failed: %s", e)
        inv["tcga_errors"] = {"listing": repr(e)}
    try:
        sets = S.fetch_estimate_gene_sets(cfg["estimate_json"])
        inv["estimate"] = {"stromal": len(sets["stromal"]), "immune": len(sets["immune"]), "source": sets.get("source")}
    except Exception as e:  # noqa: BLE001
        LOG.error("ESTIMATE gene sets: %s", e)
        inv["estimate"] = {"error": repr(e)}
    roots = cfg["ampad_roots"] + [cfg["ampad_download_dir"]]
    found = S.locate_ampad(roots)
    want = [f"{st.lower()}_counts" for st in cfg["ampad_harmonized_studies"]]
    if any(not found.get(r) for r in want) and cfg.get("ampad_fallback_roots"):
        LOG.info("Searching wider folders for AMP-AD files: %s", cfg["ampad_fallback_roots"])
        extra = S.locate_ampad(cfg["ampad_fallback_roots"], max_depth=5)
        for k, v in extra.items():
            if not found[k]:
                found[k] = v
    per_study = {
        "ROSMAP": ["rosmap_counts", "rosmap_clinical", "rosmap_biospecimen"],
        "Mayo": ["mayo_counts", "mayo_biospecimen", "mayo_individual"],
        "MSBB": ["msbb_counts", "msbb_individual", "msbb_biospecimen"],
    }
    needed = [r for st in cfg["ampad_harmonized_studies"] for r in per_study.get(st, [])]
    missing = [r for r in needed if not found[r]]
    if "mayo_individual" in missing and found["mayo_covariates"]:
        missing.remove("mayo_individual")
    tok = token(cfg)
    if missing and tok:
        LOG.info("AMP-AD files missing on disk, trying Synapse: %s", missing)
        try:
            S.synapse_fetch(missing, cfg["ampad_download_dir"], tok)
        except Exception as e:  # noqa: BLE001
            LOG.error("Synapse fetch failed: %s", e)
        new = S.locate_ampad([cfg["ampad_download_dir"]])
        for k, v in new.items():
            if not found[k]:
                found[k] = v
    elif missing:
        LOG.warning("AMP-AD files missing and no Synapse token: %s", missing)
    inv["ampad_files"] = found
    write_json(inv, os.path.join(cfg["results_dir"], "00_run", "data_inventory.json"))
    return inv


# --------------------------------------------------------------------------- cohorts
def ampad_cohorts(cfg, found, resolver, paired_ids):
    specs, info = [], []
    studies = [
        ("ROSMAP", "rosmap_counts", ["rosmap_biospecimen"]),
        ("Mayo", "mayo_counts", ["mayo_biospecimen"]),
        ("MSBB", "msbb_counts", ["msbb_biospecimen"]),
    ]
    for study, ckey, bkeys in studies:
        if study not in cfg["ampad_harmonized_studies"]:
            continue
        if not found.get(ckey):
            info.append({"study": study, "status": "no count files"})
            continue
        try:
            counts = S.read_counts(found[ckey])
            spec = S.specimen_table(sum([found.get(k, []) for k in bkeys], []))
            link = S.link_specimens(counts.columns, spec)
            frac = len(link) / max(counts.shape[1], 1)
            LOG.info("%s: %d/%d count columns linked to specimens", study, len(link), counts.shape[1])
            if frac < 0.3:
                info.append({"study": study, "status": f"only {frac:.0%} of specimens linked"})
                continue
            counts = counts[list(link)]
            counts.columns = [link[c] for c in counts.columns]
            X = S.log_cpm(counts).astype("float32")
            meta = spec.reindex(X.index)
            if study == "ROSMAP":
                dx = S.diagnosis_rosmap(found.get("rosmap_clinical", []))
                excl = {i for i in paired_ids.get("ROSMAP", set())}
                ind = meta.individualID
            elif study == "Mayo":
                dx, src = S.diagnosis_mayo(found.get("mayo_individual", []), found.get("mayo_covariates", []))
                dx.index = [re.sub(r"\D", "", str(i)) for i in dx.index]
                ind = meta.individualID.map(lambda v: re.sub(r"\D", "", str(v)))
                excl = paired_ids.get("Mayo", set())
            else:
                dx = S.diagnosis_msbb(found.get("msbb_individual", []))
                ind = meta.individualID
                excl = set()
            meta = meta.assign(ind=ind.values, dx=ind.map(dx).values)
            n_excl = int(meta.ind.isin(excl).sum())
            meta = meta[~meta.ind.isin(excl)]
            Xsym = RP.to_symbols(X, resolver)
            for tissue, g in meta.groupby("tissue"):
                g = g.drop_duplicates("ind")
                for contrast in (("AD", "control"), ("MCI", "control")):
                    sub = g[g.dx.isin(contrast)]
                    nd, nc = int((sub.dx == contrast[0]).sum()), int((sub.dx == "control").sum())
                    row = {
                        "study": study,
                        "tissue": tissue,
                        "contrast": contrast[0],
                        "n_disease": nd,
                        "n_control": nc,
                        "linked_fraction": round(frac, 3),
                        "excluded_paired_specimens": n_excl,
                    }
                    if nd < cfg["min_group"] or nc < cfg["min_group"]:
                        row["status"] = "too few samples"
                        info.append(row)
                        continue
                    key = f"{study}_{tissue}_{contrast[0]}"
                    healthy = (sub.dx == "control").values
                    T = X.loc[sub.index]
                    T.columns = [str(c) for c in T.columns]
                    specs.append(
                        (
                            {
                                "key": key,
                                "regime": "Neuro",
                                "study": study,
                                "tissue": tissue,
                                "set": "replication",
                                "block": f"{study}_rep",
                            },
                            T,
                            Xsym.loc[sub.index],
                            healthy,
                            None,
                        )
                    )
                    row["status"] = "used"
                    info.append(row)
            del X, counts
        except Exception as e:  # noqa: BLE001
            LOG.error("%s cohorts failed: %s", study, traceback.format_exc())
            info.append({"study": study, "status": f"error: {e!r}"})
    return specs, info


PROCESSED_STUDIES = {
    # study folder: (tissue, set, block)
    "ROSMAP": ("DLPFC", "replication", "ROSMAP_rep"),
    "MayoRNASeq": ("TCX", "replication", "Mayo_rep"),
    "FreshMicro": ("microglia", "extension", "FreshMicro"),
    "MCSA": ("blood", "extension", "MCSA"),
    "ACOM": ("organoid", "extension", "ACOM"),
    "Banner": ("brain", "extension", "Banner"),
}
LAYERS = {"transcriptomics": "tx", "proteomics": "prot"}


def processed_cohorts(cfg, cfg_orig, resolver, paired):
    """Neurodegeneration cohorts from processed_by_cohort that are not part of the
    discovery set: individuals of ROSMAP and MayoRNAseq without a paired metabolome
    (bulk brain transcriptomes; set 'replication'), and purified microglia, blood,
    organoid and proteome layers (set 'extension')."""
    root = cfg_orig["processed_root"]
    specs, info = [], []
    for study, (tissue, set_, block) in PROCESSED_STUDIES.items():
        folder = os.path.join(root, study)
        if not os.path.isdir(folder):
            info.append({"study": study, "status": "folder not found"})
            continue
        meta = read_metadata(folder)
        clin = (cfg_orig.get("neuro_clinical_files") or {}).get(study, [])
        clin = [clin] if isinstance(clin, str) else clin
        for layer, short in LAYERS.items():
            path = os.path.join(folder, f"{layer}_processed.csv")
            if not os.path.exists(path):
                continue
            row0 = {"study": study, "layer": layer, "tissue": tissue}
            try:
                T = _numeric(_read_indexed(path))
                T = T.groupby(level=0).mean() if T.index.duplicated().any() else T
                m = merge_clinical(meta, clin, list(T.index), study) if clin else meta
                labels, rep = resolve_neuro_labels(m, study, cfg_orig)
                if labels is None:
                    info.append({**row0, "status": "diagnosis labels not resolved"})
                    continue
                excl = paired.get(f"{study}_exact", set())
                ids = [i for i in T.index if i not in excl]
                lab = labels.reindex(ids)
                row0.update({"label_column": rep.get("chosen_column"), "excluded_discovery_samples": len(T) - len(ids)})
                for contrast in ("AD", "MCI"):
                    keep = [i for i in ids if lab.get(i) in ("control", contrast)]
                    h = np.array([lab[i] == "control" for i in keep], bool)
                    row = {**row0, "contrast": contrast, "n_disease": int((~h).sum()), "n_control": int(h.sum())}
                    if (~h).sum() < cfg["min_group"] or h.sum() < cfg["min_group"]:
                        row["status"] = "too few samples"
                        info.append(row)
                        continue
                    Tk, _, _ = clean_missing(T.loc[keep], cfg_orig["max_missing_fraction"], "median")
                    key = f"{study}_{short}_{contrast}"
                    spec = {
                        "key": key,
                        "regime": "Neuro",
                        "study": study,
                        "tissue": f"{tissue} ({short})",
                        "set": set_ if layer == "transcriptomics" else "extension",
                        "block": block,
                    }
                    specs.append((spec, Tk, RP.to_symbols(Tk, resolver), h, None))
                    row["status"] = "used"
                    info.append(row)
            except Exception as e:  # noqa: BLE001
                LOG.error("%s %s failed: %s", study, layer, traceback.format_exc())
                info.append({**row0, "status": f"error: {e!r}"})
    return specs, info


def tcga_cohorts(cfg):
    specs, info = [], []
    for pdir in sorted(d for d in (os.path.join(cfg["tcga_dir"], x) for x in os.listdir(cfg["tcga_dir"])) if os.path.isdir(d)):
        p = os.path.basename(pdir)
        if not os.path.exists(os.path.join(pdir, "expression_log2tpm.csv.gz")):
            info.append({"study": "TCGA", "tissue": p, "status": "not downloaded"})
            continue
        X, smp = S.load_tcga_project(pdir)
        healthy = smp.healthy.astype(bool).values
        nd, nc = int((~healthy).sum()), int(healthy.sum())
        row = {"study": "TCGA", "tissue": p, "contrast": "tumor", "n_disease": nd, "n_control": nc}
        if nd < cfg["min_group"] or nc < cfg["min_group"]:
            row["status"] = "too few samples"
            info.append(row)
            continue
        key = p.replace("TCGA-", "TCGA_")
        specs.append(
            (
                {
                    "key": key,
                    "regime": "Cancer",
                    "study": "TCGA",
                    "tissue": p,
                    "set": "replication",
                    "block": key,
                    "case_ids": smp.case_id.values,
                },
                X,
                X,
                healthy,
                smp.case_id.values,
            )
        )
        row["status"] = "used"
        info.append(row)
    return specs, info


def discovery_cohorts(cfg_orig, resolver):
    """The nine discovery cohorts. Also returns the identifiers of their neuro samples,
    which are excluded from every replication cohort of the same study (AD2 = MayoRNAseq)."""
    cohorts, errors = load_all(cfg_orig)
    specs, paired = [], {"ROSMAP": set(), "Mayo": set(), "ROSMAP_exact": set(), "MayoRNASeq_exact": set()}
    for k, c in cohorts.items():
        if k in ("AD1", "MCI"):
            paired["ROSMAP"] |= set(map(str, c.T.index))
            paired["ROSMAP_exact"] |= set(map(str, c.T.index))
        if k == "AD2":
            paired["Mayo"] |= {re.sub(r"\D", "", str(i)) for i in c.T.index}
            paired["MayoRNASeq_exact"] |= set(map(str, c.T.index))
        Xsym = RP.to_symbols(c.T, resolver)
        specs.append(
            (
                {
                    "key": k,
                    "regime": c.regime,
                    "study": "atlas" if c.regime == "Cancer" else k,
                    "tissue": DISPLAY[k],
                    "set": "discovery",
                    "block": DISC_BLOCK.get(k, k),
                },
                c.T,
                Xsym,
                c.healthy,
                None,
            )
        )
    return specs, paired, errors


# --------------------------------------------------------------------------- analysis
def _prep(spec, T, healthy):
    c = Cohort(spec["key"], spec["regime"], T, pd.DataFrame(index=T.index), healthy, spec["set"], {})
    return prepare_cohort(c, STATE["recon"], STATE["resolver"], STATE["mres"], STATE["cfg"])


def _work(i):
    spec, T, Xsym, healthy, _ = STATE["specs"][i]
    try:
        prep = _prep(spec, T, healthy)
        return RP.analyze_cohort(spec, prep, Xsym, STATE["sets"], STATE["cfg"], STATE["cfg"]["seed"] + i)
    except Exception:  # noqa: BLE001
        return {"error": traceback.format_exc(), "key": spec["key"]}


def stage_analyze(cfg, inv):
    out = cfg["results_dir"]
    cfg_orig = load_config(cfg["orig_config"])
    for k, v in cfg_orig.items():
        if k not in ("results_dir", "zip_path", "threads", "seed"):
            cfg.setdefault(k, v)
    STATE["cfg"] = cfg
    LOG.info("Loading Recon3D and identifier resources")
    STATE["recon"] = Recon(cfg_orig["recon_path"])
    tcache = {}
    if cfg_orig.get("use_original_mapping_cache", True):
        tcache, _, _ = load_original_cache(cfg_orig.get("original_mapping_cache_candidates", []))
    resolver = GeneResolver(STATE["recon"], cfg_orig.get("hgnc_path"), cfg_orig.get("uniprot_idmapping_path"), tcache)
    STATE["resolver"] = resolver
    STATE["mres"] = MetaboliteResolver(STATE["recon"])
    STATE["sets"] = json.load(open(cfg["estimate_json"])) if os.path.exists(cfg["estimate_json"]) else None
    if STATE["sets"] is None:
        LOG.warning("ESTIMATE gene sets missing: tumour composition analyses skipped")
    d_specs, paired, derr = discovery_cohorts(cfg_orig, resolver)
    t_specs, t_info = tcga_cohorts(cfg)
    found = inv.get("ampad_files") or S.locate_ampad(cfg["ampad_roots"] + [cfg["ampad_download_dir"]])
    p_specs, p_info = processed_cohorts(cfg, cfg_orig, resolver, paired)
    a_specs, a_info = ampad_cohorts(cfg, found, resolver, paired)
    STATE["specs"] = d_specs + t_specs + p_specs + a_specs
    info = pd.DataFrame(t_info + p_info + a_info)
    info.to_csv(os.path.join(out, "01_cohorts", "replication_cohort_construction.csv"), index=False)
    LOG.info(
        "Cohorts: %d discovery, %d TCGA, %d processed_by_cohort, %d AMP-AD harmonized",
        len(d_specs),
        len(t_specs),
        len(p_specs),
        len(a_specs),
    )
    n = len(STATE["specs"])
    ctx = mp.get_context("fork")
    with ctx.Pool(min(cfg["threads"], n)) as pool:
        res = pool.map(_work, range(n), chunksize=1)
    errs = {r["key"]: r["error"] for r in res if r and "error" in r}
    for k, e in errs.items():
        LOG.error("cohort %s failed:\n%s", k, e)
    good = [r for r in res if r and "error" not in r]
    summ = pd.DataFrame([r["summary"] for r in good])
    summ.to_csv(os.path.join(out, "02_cohorts", "cohort_summary.csv"), index=False)
    for name in ("pathways", "mapping", "composition", "composition_scores"):
        parts = [r[name].assign(Cohort=r["summary"]["key"]) if "Cohort" not in r[name] else r[name] for r in good if name in r]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(os.path.join(out, "02_cohorts", f"{name}.csv.gz"), index=False, compression="gzip")
    tests = RP.regime_tests(summ, cfg["n_bootstrap"], cfg["seed"])
    tests["calibration"] = RP.calibration(summ, cfg["n_bootstrap"], cfg["seed"])
    mp_all = pd.concat([r["mapping"] for r in good], ignore_index=True)
    ok = mp_all.replace([np.inf, -np.inf], np.nan).dropna(subset=["dCI_observed", "dCI_predicted"])
    ok = ok[ok.dCI_predicted != 0]
    from scipy.stats import spearmanr

    tests["mapping_pooled_rho"] = float(spearmanr(ok.dCI_observed, ok.dCI_predicted).correlation)
    tests["mapping_pooled_sign_agreement"] = float(np.mean(np.sign(ok.dCI_observed) == np.sign(ok.dCI_predicted)))
    tests["mapping_n_pairs"] = int(len(ok))
    if "comp_median_effect_adjusted" in summ:
        for reg in ("Cancer", "Neuro"):
            g = summ[summ.regime == reg]
            tests[f"composition_{reg}"] = {
                "n_cohorts": int(g.comp_median_effect_adjusted.notna().sum()),
                "n_adjusted_positive": int((g.comp_median_effect_adjusted > 0).sum()),
                "n_unadjusted_positive": int((g.comp_median_effect_unadjusted > 0).sum()),
                "median_ratio_adjusted_to_unadjusted": float(np.nanmedian(g.comp_median_effect_adjusted / g.comp_median_effect_unadjusted)),
                "median_sign_kept_sig": float(np.nanmedian(g.comp_sign_kept_sig)),
                "median_rho_CI_axis": float(np.nanmedian(g.comp_median_rho_CI_axis)),
            }
            if "median_dCI_high_purity" in g:
                h = g.dropna(subset=["median_dCI_high_purity", "median_dCI_low_purity"])
                tests[f"composition_{reg}"].update(
                    {
                        "n_strata": len(h),
                        "n_high_purity_positive": int((h.median_dCI_high_purity > 0).sum()),
                        "n_high_ge_low": int((h.median_dCI_high_purity >= h.median_dCI_low_purity).sum()),
                    }
                )
    if "paired_n" in summ:
        pr = summ.dropna(subset=["paired_n"])
        tests["paired_tcga"] = {
            "n_projects": len(pr),
            "n_patients": int(pr.paired_n.sum()),
            "n_projects_majority_positive": int((pr.paired_frac_patients_positive > 0.5).sum()),
            "n_projects_sign_p_lt_0.05_positive": int(((pr.paired_p_sign < 0.05) & (pr.paired_frac_patients_positive > 0.5)).sum()),
        }
    write_json(tests, os.path.join(out, "03_tests", "regime_tests.json"))
    write_json({"cohort_errors": errs, "discovery_load_errors": derr}, os.path.join(out, "00_run", "errors.json"))
    figures(summ, os.path.join(out, "04_figures"))
    report(summ, tests, info, out)
    return summ, tests


# --------------------------------------------------------------------------- outputs
def figures(summ, d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(d, exist_ok=True)
    col = {"Cancer": "#B2182B", "Neuro": "#2166AC"}
    s = summ.sort_values(["regime", "set", "median_dCI"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6, 0.22 * len(s) + 1))
    for i, r in s.iterrows():
        c = col[r.regime]
        ax.plot([r.median_dCI_ci_lo, r.median_dCI_ci_hi], [i, i], color=c, lw=1)
        ax.scatter(r.median_dCI, i, color=c if r.set == "discovery" else "white", edgecolor=c, zorder=3, s=22)
    ax.axvline(0, color="0.4", lw=0.7)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s.key, fontsize=7)
    ax.set_xlabel("median dCI over pathways (95% CI)")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "R1_forest_median_dCI.png"), dpi=200)
    plt.close(fig)
    if "comp_median_effect_adjusted" in s:
        fig, ax = plt.subplots(figsize=(4, 4))
        for reg, g in s.groupby("regime"):
            ax.scatter(g.comp_median_effect_unadjusted, g.comp_median_effect_adjusted, color=col[reg], s=18)
        lim = np.nanmax(np.abs(s[["comp_median_effect_unadjusted", "comp_median_effect_adjusted"]].values)) * 1.1
        ax.plot([-lim, lim], [-lim, lim], ls="--", color="0.5", lw=0.7)
        ax.axhline(0, color="0.8", lw=0.5)
        ax.axvline(0, color="0.8", lw=0.5)
        ax.set_xlabel("disease effect on CI, unadjusted")
        ax.set_ylabel("adjusted for stromal and immune scores")
        fig.tight_layout()
        fig.savefig(os.path.join(d, "R2_composition_adjustment.png"), dpi=200)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    for reg, g in s.groupby("regime"):
        ax.scatter(g.separation_index, g.median_dCI, color=col[reg], s=20, label=reg)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("transcriptome separation (median |Cohen's d|)")
    ax.set_ylabel("median dCI")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "R3_calibration.png"), dpi=200)
    plt.close(fig)


def md_table(df):
    if df is None or not len(df):
        return "_none_"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def report(summ, tests, info, out):
    L = ["# Replication and composition analyses\n", time.strftime("%Y-%m-%d %H:%M:%S"), ""]
    L.append("## Cohort construction\n")
    L.append(md_table(info))
    L.append("\n## Per-cohort Module A (variant V4)\n")
    cols = [
        c
        for c in [
            "key",
            "set",
            "regime",
            "n_disease",
            "n_control",
            "n_sig_bh",
            "median_dCI",
            "median_dCI_ci_lo",
            "median_dCI_ci_hi",
            "p_wilcoxon_dCI",
            "separation_index",
            "comp_median_effect_unadjusted",
            "comp_median_effect_adjusted",
            "comp_sign_kept_sig",
            "median_dCI_high_purity",
            "median_dCI_low_purity",
            "mapping_rho",
            "paired_n",
            "paired_frac_patients_positive",
            "paired_p_sign",
        ]
        if c in summ
    ]
    L.append(md_table(summ[cols].round(4)))
    L.append("\n## Tests\n")
    L.append("```\n" + json.dumps(tests, indent=1, default=str) + "\n```")
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(L))


def package(cfg, extra):
    out = cfg["results_dir"]
    z = cfg["zip_path"]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for root, _, files in os.walk(out):
            for fn in files:
                p = os.path.join(root, fn)
                if os.path.getsize(p) < 300e6:
                    f.write(p, os.path.join("replication_results", os.path.relpath(p, out)))
        for p in extra:
            if p and os.path.exists(p):
                f.write(p, os.path.join("replication_results", "00_run", os.path.basename(p)))
    LOG.info("Results archive: %s", z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["fetch", "analyze", "all"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    cfg = rep_defaults(json.load(open(a.config)))
    if a.threads:
        cfg["threads"] = a.threads
    for sub in ("00_run", "01_cohorts", "02_cohorts", "03_tests", "04_figures"):
        os.makedirs(os.path.join(cfg["results_dir"], sub), exist_ok=True)
    setup_logging(os.path.join(cfg["results_dir"], "00_run", f"replication_{a.stage}.log"))
    shutil.copy(a.config, os.path.join(cfg["results_dir"], "00_run", "replication_config.json"))
    inv = {}
    if a.stage in ("fetch", "all"):
        inv = stage_fetch(cfg)
    else:
        p = os.path.join(cfg["results_dir"], "00_run", "data_inventory.json")
        inv = json.load(open(p)) if os.path.exists(p) else {}
    rc = 0
    if a.stage in ("analyze", "all"):
        try:
            stage_analyze(cfg, inv)
        except Exception:  # noqa: BLE001
            LOG.error("analysis failed:\n%s", traceback.format_exc())
            rc = 1
        package(cfg, a.extra)
    return rc


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Independent replication of the cell-type analysis in SEA-AD (Seattle Alzheimer's Disease Brain Cell
Atlas; open-access processed single-nucleus RNA-seq, 84 donors, dorsolateral frontal cortex DFC and
middle temporal gyrus MTG).

The analysis is the one run on the ROSMAP single-nucleus profiles (run_extension.py, E1 and E4), with
the same pseudobulk construction, normalisation, filters and statistics:

  * per donor and broad cell class: summed raw UMI counts (>= min_cells nuclei), log2 CPM
  * case-control shifts (variant V4, Welch tests, BH FDR, bootstrap CI of the median dCI) for
      Dementia      cognitive status: dementia vs no dementia (pre-specified primary contrast,
                    the counterpart of ROSMAP clinical AD vs no cognitive impairment)
      ADNC          high AD neuropathologic change vs not AD / low (intermediate left out)
      Dementia_noSevere  the primary contrast without the donors flagged as severely affected
  * per pathway, shifts with and without adjustment for depth (log library size, log nuclei,
    multiome fraction) and age, sex and PMI
  * dose-response of the canalization score with ADNC, Braak, CERAD, Thal and the continuous
    pseudo-progression score (rank regression, covariates, BH over all tests)
  * concordance of pathway-level dCI with ROSMAP (Spearman; sign agreement on ROSMAP-significant
    pathways)

Usage:  python run_seaad.py --config seaad_config.json [--stage fetch|analyze|all]
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback
import warnings
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_extension as RE  # noqa: E402
from infoflow import replication as RP  # noqa: E402
from infoflow import seaad as SA  # noqa: E402
from infoflow import snrna as SN  # noqa: E402
from infoflow.mapping import GeneResolver, MetaboliteResolver, load_original_cache  # noqa: E402
from infoflow.recon import Recon  # noqa: E402
from infoflow.utils import LOG, bh_adjust, load_config, setup_logging, write_json  # noqa: E402

SUBDIRS = ("00_run", "01_data", "02_celltype", "03_traits", "04_concordance", "08_tests", "09_figures")
HERE = os.path.dirname(os.path.abspath(__file__))
META_URLS = {
    "donor": "https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/68debdfdd1b8e9f8fd64dab0_sea-ad_cohort_donor_metadata_072524.xlsx",
    "cps": "https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/6a457afa3e9ab7e81cabccb1_sea-ad_global_and_local_cps_050126.xlsx",
}


def defaults(cfg):
    d = {
        "source": SA.S3,
        "regions": dict(SA.REGIONS),
        "meta_urls": dict(META_URLS),
        "dl_workers": 12,
        "threads": 64,
        "min_group": 15,
        "min_cells": 50,
        "min_lib": 2e4,
        "seed": 20261212,
        "n_bootstrap": 2000,
        "n_perm_sample_labels": 10000,
        "rosmap_pathways": os.path.join(HERE, "results", "extension", "pathway_shifts_V4.csv.gz"),
        "rosmap_celltype": os.path.join(HERE, "results", "extension", "celltype_summary.csv"),
        "rosmap_traits": os.path.join(HERE, "results", "extension", "trait_associations.csv"),
    }
    for k, v in d.items():
        cfg.setdefault(k, v)
    cfg.setdefault("pb_dir", os.path.join(cfg["data_dir"], "pb"))
    cfg.setdefault("meta_dir", os.path.join(cfg["data_dir"], "meta"))
    cfg.setdefault("dl_dir", os.path.join(cfg["data_dir"], "download"))
    return cfg


# --------------------------------------------------------------------------- fetch
def _fetch_one(a):
    region, donor, key, size, cfg = a
    out = os.path.join(cfg["pb_dir"], region, (donor or "all_donors") + ".npz")
    row = {"region": region, "key": key, "bytes": size}
    if os.path.exists(out):
        return {**row, "status": "cached"}
    t0 = time.time()
    remote = str(cfg["source"]).startswith("http")
    dest = os.path.join(cfg["dl_dir"], region, os.path.basename(key))
    try:
        path = SA.download(cfg["source"], key, size, dest)
        t1 = time.time()
        res = SA.aggregate(path, donor)
        SA.save_aggregate(res, out)
        info = res["info"]
        return {
            **row,
            "status": "ok",
            "download_s": round(t1 - t0, 1),
            "aggregate_s": round(time.time() - t1, 1),
            "n_nuclei": info["n_nuclei"],
            "n_kept": info["n_kept"],
            "counts": info["counts"],
            "layout": info["layout"],
            "n_groups": int(len(res["groups"])),
            "n_genes": info["n_genes"],
        }
    except Exception as e:  # noqa: BLE001
        LOG.error("%s: %s", key, traceback.format_exc())
        return {**row, "status": f"error: {e!r}"}
    finally:
        if remote and os.path.exists(dest):
            os.remove(dest)


def fetch_meta(cfg):
    import requests

    os.makedirs(cfg["meta_dir"], exist_ok=True)
    out = {}
    for name, url in cfg["meta_urls"].items():
        dest = os.path.join(cfg["meta_dir"], f"{name}.xlsx")
        try:
            if not str(url).startswith("http"):
                shutil.copy(url, dest)
            else:
                r = requests.get(url, timeout=120)
                r.raise_for_status()
                open(dest, "wb").write(r.content)
            out[name] = {"status": "ok", "bytes": os.path.getsize(dest), "url": url}
        except Exception as e:  # noqa: BLE001
            out[name] = {"status": f"error: {e!r}", "url": url}
    return out


def stage_fetch(cfg):
    inv = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": cfg["source"], "regions": {}}
    jobs = []
    for region, prefix in cfg["regions"].items():
        try:
            objs = SA.list_objects(cfg["source"], prefix)
            sel = SA.select_objects(objs, prefix)
        except Exception as e:  # noqa: BLE001
            LOG.error("listing %s: %s", prefix, traceback.format_exc())
            inv["regions"][region] = {"status": f"listing error: {e!r}"}
            continue
        inv["regions"][region] = {
            "prefix": prefix,
            "n_objects_listed": len(objs),
            "mode": sel["mode"],
            "release": sel.get("release"),
            "n_files": len(sel["items"]),
            "total_GB": round(sum(s for _, _, s in sel["items"]) / 1e9, 2),
        }
        LOG.info("SEA-AD %s: %s", region, inv["regions"][region])
        jobs += [(region, d, k, s, cfg) for d, k, s in sel["items"]]
    inv["meta"] = fetch_meta(cfg)
    jobs.sort(key=lambda j: -j[3])
    rows = []
    if jobs:
        with mp.get_context("fork").Pool(min(cfg["dl_workers"], len(jobs))) as pool:
            for k, r in enumerate(pool.imap_unordered(_fetch_one, jobs), 1):
                rows.append(r)
                if k % 10 == 0 or k == len(jobs):
                    LOG.info(
                        "SEA-AD files done: %d/%d (errors so far: %d)",
                        k,
                        len(jobs),
                        sum(str(x["status"]).startswith("error") for x in rows),
                    )
    st = pd.DataFrame(rows)
    inv["files"] = {
        "n": int(len(st)),
        "status": st.status.str.split(":").str[0].value_counts().to_dict() if len(st) else {},
        "errors": st[st.status.str.startswith("error")][["key", "status"]].to_dict("records") if len(st) else [],
    }
    if len(st):
        st.drop(columns=["key"]).to_csv(os.path.join(cfg["results_dir"], "01_data", "seaad_files.csv"), index=False)
    # what the objects hold (one info file per region is enough; the class mapping is summed over files)
    for region in cfg["regions"]:
        infos = sorted(__import__("glob").glob(os.path.join(cfg["pb_dir"], region, "*_info.json")))
        if infos:
            first = json.load(open(infos[0]))
            agg = {}
            for p in infos:
                for k2, v in json.load(open(p)).get("class_by_subclass", {}).items():
                    agg[k2] = agg.get(k2, 0) + v
            inv["regions"].setdefault(region, {}).update(
                {
                    "obs_columns": first.get("obs_columns"),
                    "counts": first.get("counts"),
                    "count_candidates": first.get("count_candidates"),
                    "layout": first.get("layout"),
                    "gene_column": first.get("gene_column"),
                    "n_genes": first.get("n_genes"),
                    "nuclei_by_class_and_subclass": agg,
                    "donor_column_matches_file_name": sorted({str(json.load(open(p)).get("donor_column_matches_file")) for p in infos}),
                }
            )
    write_json(inv, os.path.join(cfg["results_dir"], "01_data", "seaad_fetch.json"))
    return inv


# --------------------------------------------------------------------------- entries
def build_entries(cfg, resolver):
    from scipy.stats import mannwhitneyu

    ents, info = [], {}
    sheet = (
        SA.read_sheet_table(os.path.join(cfg["meta_dir"], "donor.xlsx"))
        if os.path.exists(os.path.join(cfg["meta_dir"], "donor.xlsx"))
        else None
    )
    cps = (
        SA.read_sheet_table(os.path.join(cfg["meta_dir"], "cps.xlsx"))
        if os.path.exists(os.path.join(cfg["meta_dir"], "cps.xlsx"))
        else None
    )
    info["donor_sheet_columns"] = None if sheet is None else list(map(str, sheet.columns))
    info["cps_sheet_columns"] = None if cps is None else list(map(str, cps.columns))
    for region in cfg["regions"]:
        counts, nser, fmul, meta = SA.load_region(os.path.join(cfg["pb_dir"], region))
        if not counts:
            info[region] = {"status": "no pseudobulk profiles"}
            continue
        dt, src = SA.donor_table(meta, sheet, cps, region)
        tra = SA.donor_traits(dt)
        ri = {
            "n_donors": int(len(tra)),
            "metadata_sources": src,
            "dementia": tra.dementia.value_counts(dropna=False).rename(str).to_dict(),
            "adnc": tra.trait_adnc.value_counts(dropna=False).rename(str).to_dict(),
            "severe": tra.severe.value_counts(dropna=False).rename(str).to_dict(),
            "trait_coverage": {c: float(tra[c].notna().mean()) for c in tra.columns},
            "classes": {},
        }
        for cls in SA.CLASSES:
            if cls not in counts:
                continue
            C, nn = counts[cls], nser[cls]
            keep = (nn >= cfg["min_cells"]).values
            C, nn = C.loc[keep], nn[keep]
            X = SN.log_cpm(C, cfg["min_lib"])
            tr = tra.reindex(X.index).copy()
            tr["loglib"] = np.log10(C.sum(axis=1).reindex(X.index).astype(float).values)
            tr["lognuc"] = np.log10(nn.reindex(X.index).astype(float).clip(lower=1).values)
            tr["fmulti"] = fmul[cls].reindex(X.index).astype(float).values
            depth = ["loglib", "lognuc"] + (["fmulti"] if tr["fmulti"].std() > 0.01 else [])
            covs = [c for c in ("age", "sex", "pmi") if tr[c].notna().mean() > 0.8]
            ci = {
                "n_donors": int(len(X)),
                "n_genes": int(X.shape[1]),
                "median_nuclei": float(nn.median()),
                "dementia": tr.dementia.value_counts().rename(str).to_dict(),
                "covariates": covs + depth,
            }
            ri["classes"][cls] = ci
            if len(X) < 30:
                continue
            Xs = RP.to_symbols(X, resolver)
            contrasts = {"Dementia": (tr.dementia.notna(), tr.dementia == 0), "ADNC": (tr.trait_adnc.isin([0, 1, 3]), tr.trait_adnc <= 1)}
            if (tr.severe == 1).sum() >= 3:
                contrasts["Dementia_noSevere"] = (tr.dementia.notna() & (tr.severe != 1), tr.dementia == 0)
            for name, (sel, h) in contrasts.items():
                sel = sel.values
                hh = h.values[sel]
                ci[f"{name}_n"] = [int((~hh).sum()), int(hh.sum())]
                if (~hh).sum() < cfg["min_group"] or hh.sum() < cfg["min_group"]:
                    continue
                spec = {
                    "key": f"SEAAD_{region}_{cls}_{name}",
                    "regime": "Neuro",
                    "study": f"SEAAD_{region}",
                    "tissue": cls,
                    "set": "celltype",
                    "block": f"SEAAD_{region}",
                }
                ents.append(RE.entry("cc", spec, X.loc[sel], Xs.loc[sel], hh, adjust=tr.loc[sel, depth + covs]))
            spec = {"key": f"SEAAD_{region}_{cls}_traits", "regime": "Neuro", "study": f"SEAAD_{region}", "tissue": cls, "set": "trait"}
            ents.append(RE.entry("trait", spec, X, Xs, (tr.dementia == 0).values, traits=tr, covars=covs + depth))
            for c in depth:
                a, b0 = tr.loc[tr.dementia == 1, c].dropna(), tr.loc[tr.dementia == 0, c].dropna()
                if len(a) >= 5 and len(b0) >= 5:
                    ci[f"{c}_dementia_minus_none_median"] = float(a.median() - b0.median())
                    ci[f"{c}_dementia_vs_none_p"] = float(mannwhitneyu(a, b0).pvalue)
        info[region] = ri
    return ents, info


# --------------------------------------------------------------------------- analyze
def stage_analyze(cfg):
    out = cfg["results_dir"]
    cfg_orig = load_config(cfg["orig_config"])
    for k, v in cfg_orig.items():
        if k not in ("results_dir", "zip_path", "threads", "seed"):
            cfg.setdefault(k, v)
    RE.STATE["cfg"] = cfg
    RE.STATE["recon"] = Recon(cfg_orig["recon_path"])
    tcache = {}
    if cfg_orig.get("use_original_mapping_cache", True):
        tcache, _, _ = load_original_cache(cfg_orig.get("original_mapping_cache_candidates", []))
    resolver = GeneResolver(RE.STATE["recon"], cfg_orig.get("hgnc_path"), cfg_orig.get("uniprot_idmapping_path"), tcache)
    RE.STATE["resolver"], RE.STATE["mres"] = resolver, MetaboliteResolver(RE.STATE["recon"])
    ej = cfg.get("estimate_json")
    RE.STATE["sets"] = json.load(open(ej)) if ej and os.path.exists(ej) else None
    ents, info = build_entries(cfg, resolver)
    RE.STATE["entries"] = ents
    write_json(info, os.path.join(out, "01_data", "seaad_construction.json"))
    LOG.info("SEA-AD entries: %d case-control, %d trait", sum(e["kind"] == "cc" for e in ents), sum(e["kind"] == "trait" for e in ents))
    n = len(ents)
    if not n:
        write_json({"errors": {"all": "no entries"}}, os.path.join(out, "00_run", "errors.json"))
        return {}
    order = sorted(range(n), key=lambda i: -ents[i]["T"].shape[0])
    with mp.get_context("fork").Pool(min(cfg["threads"], n)) as pool:
        res = pool.map(RE._work, order, chunksize=1)
    errs = {r["key"]: r["error"] for r in res if "error" in r}
    good = [r for r in res if "error" not in r]
    write_json({"errors": errs}, os.path.join(out, "00_run", "errors.json"))
    tests = collect(good, out, cfg)
    figures(out, cfg)
    report(out, tests, errs, info)
    return tests


def _cat(parts, path):
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(path, index=False, compression="gzip" if path.endswith(".gz") else None)
    return df


def concordance(cc, ros_path):
    from scipy.stats import binomtest, spearmanr

    if not os.path.exists(ros_path):
        return pd.DataFrame()
    ros = pd.read_csv(ros_path)
    rows = []
    for r in cc:
        key = r["summary"]["key"]
        _, region, cls, contrast = key.split("_", 3)
        for rc in ("AD", "MCI"):
            rp = ros[ros.Cohort == f"snRNA_{cls}_{rc}"][["Pathway", "dCI", "sig"]]
            if not len(rp):
                continue
            m = (
                r["pathways"][["Pathway", "dCI", "sig"]]
                .merge(rp, on="Pathway", suffixes=("_seaad", "_rosmap"))
                .dropna(subset=["dCI_seaad", "dCI_rosmap"])
            )
            if len(m) < 10:
                continue
            rho, p = spearmanr(m.dCI_seaad, m.dCI_rosmap)
            s = m[m.sig_rosmap.astype(bool)]
            nz = s[(s.dCI_seaad != 0) & (s.dCI_rosmap != 0)]
            same = int((np.sign(nz.dCI_seaad) == np.sign(nz.dCI_rosmap)).sum())
            rows.append(
                {
                    "seaad": key,
                    "region": region,
                    "class": cls,
                    "contrast": contrast,
                    "rosmap": f"snRNA_{cls}_{rc}",
                    "n_pathways": int(len(m)),
                    "spearman_rho": float(rho),
                    "p": float(p),
                    "n_rosmap_sig": int(len(s)),
                    "n_same_sign_on_rosmap_sig": same,
                    "p_sign_on_rosmap_sig": float(binomtest(same, len(nz), 0.5, alternative="greater").pvalue) if len(nz) else np.nan,
                    "frac_seaad_positive_on_rosmap_sig": float(np.mean(s.dCI_seaad > 0)) if len(s) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def collect(good, out, cfg):
    tests = {}
    cc = [r for r in good if r["kind"] == "cc"]
    summ = pd.DataFrame([r["summary"] for r in cc])
    if len(summ):
        summ = summ.sort_values("key")
        summ.to_csv(os.path.join(out, "02_celltype", "seaad_celltype_summary.csv"), index=False)
        _cat([r["pathways"] for r in cc], os.path.join(out, "02_celltype", "seaad_pathways.csv.gz"))
        _cat([r.get("adjusted_pathways") for r in cc], os.path.join(out, "02_celltype", "seaad_adjusted_pathways.csv.gz"))
        keep = [
            "key",
            "n_disease",
            "n_control",
            "n_pathways",
            "n_sig_bh",
            "median_dCI",
            "median_dCI_ci_lo",
            "median_dCI_ci_hi",
            "frac_dCI_positive",
            "p_wilcoxon_dCI",
            "mapping_rho",
        ]
        tests["celltype"] = (
            summ[[c for c in keep if c in summ] + [c for c in summ.columns if c.startswith("adj_") or c in ("gpr_auc_CI", "gpr_auc_GD")]]
            .round(6)
            .to_dict("records")
        )
    tt = _cat([r.get("traits") for r in good if r["kind"] == "trait"], os.path.join(out, "03_traits", "seaad_trait_associations.csv"))
    _cat([r.get("trait_pathways") for r in good if r["kind"] == "trait"], os.path.join(out, "03_traits", "seaad_trait_pathways.csv.gz"))
    if len(tt):
        tt["q"] = bh_adjust(tt.p.values)
        tt.to_csv(os.path.join(out, "03_traits", "seaad_trait_associations.csv"), index=False)
        tests["traits_CS"] = tt[tt.score == "CS"].round(6).to_dict("records")
    con = concordance(cc, cfg["rosmap_pathways"])
    if not len(con):
        con = pd.DataFrame(columns=["seaad", "region", "class", "contrast", "rosmap", "n_pathways", "spearman_rho", "p"])
    con.to_csv(os.path.join(out, "04_concordance", "concordance_with_rosmap.csv"), index=False)
    tests["concordance"] = con.round(6).to_dict("records") if len(con) else []
    # pre-specified read-out: neurons, primary contrast, both regions
    pre = {}
    for region in cfg["regions"]:
        for cls in ("inhibitory", "excitatory"):
            k = f"SEAAD_{region}_{cls}_Dementia"
            row = summ[summ.key == k] if len(summ) else pd.DataFrame()
            d = {}
            if len(row):
                r0 = row.iloc[0]
                d.update(
                    {
                        "median_dCI": float(r0.median_dCI),
                        "ci": [float(r0.median_dCI_ci_lo), float(r0.median_dCI_ci_hi)],
                        "p_wilcoxon": float(r0.p_wilcoxon_dCI),
                        "n_sig_bh": int(r0.n_sig_bh),
                        "n": [int(r0.n_disease), int(r0.n_control)],
                    }
                )
                for c in (
                    "adj_median_beta",
                    "adj_median_beta_adj",
                    "adj_n_positive_adj",
                    "adj_n_pathways",
                    "adj_p_sign_adj",
                    "adj_n_sig_adj",
                ):
                    if c in r0 and pd.notna(r0[c]):
                        d[c] = float(r0[c])
            if len(con):
                c1 = con[(con.seaad == k) & (con.rosmap == f"snRNA_{cls}_AD")]
                if len(c1):
                    d["concordance_rho"], d["concordance_p"] = float(c1.spearman_rho.iloc[0]), float(c1.p.iloc[0])
            if len(tt):
                t1 = tt[(tt.Cohort == f"SEAAD_{region}_{cls}_traits") & (tt.score == "CS") & (tt.adjustment == "covariates")]
                d["dose_response_adjusted"] = {
                    r.trait: {"beta": float(r.estimate), "p": float(r.p), "q": float(r.q), "n": int(r.n)} for r in t1.itertuples()
                }
            pre[k] = d
    tests["prespecified_neurons_primary"] = pre
    write_json(tests, os.path.join(out, "08_tests", "tests.json"))
    return tests


def figures(out, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = os.path.join(out, "09_figures")
    try:
        s = pd.read_csv(os.path.join(out, "02_celltype", "seaad_celltype_summary.csv"))
        ros = pd.read_csv(cfg["rosmap_celltype"]) if os.path.exists(cfg["rosmap_celltype"]) else pd.DataFrame()
        series = [("ROSMAP DLPFC, AD vs NCI", ros, "snRNA_{}_AD", "#5E3C99")]
        for region, col in zip(cfg["regions"], ("#B2182B", "#2166AC", "#1B7837")):
            series.append((f"SEA-AD {region}, dementia vs none", s, f"SEAAD_{region}_{{}}_Dementia", col))
        fig, ax = plt.subplots(figsize=(6, 4))
        for j, (lab, df, pat, col) in enumerate(series):
            labelled = False
            for i, cls in enumerate(SA.CLASSES):
                r = df[df.key == pat.format(cls)] if len(df) else df
                if not len(r):
                    continue
                r = r.iloc[0]
                y = i + (j - (len(series) - 1) / 2) * 0.2
                ax.plot([r.median_dCI_ci_lo, r.median_dCI_ci_hi], [y, y], color=col, lw=1)
                ax.scatter(r.median_dCI, y, color=col, s=14, zorder=3, label=None if labelled else lab)
                labelled = True
        ax.axvline(0, color="0.4", lw=0.6)
        ax.set_yticks(range(len(SA.CLASSES)))
        ax.set_yticklabels(SA.CLASSES)
        ax.invert_yaxis()
        ax.set_xlabel("median ΔCI over pathways (95% bootstrap CI)")
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(d, "seaad_vs_rosmap_forest.png"), dpi=200)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        LOG.warning("forest figure: %s", e)
    try:
        p = pd.read_csv(os.path.join(out, "02_celltype", "seaad_pathways.csv.gz"))
        ros = pd.read_csv(cfg["rosmap_pathways"])
        regs = list(cfg["regions"])
        fig, axes = plt.subplots(2, len(regs), figsize=(3.2 * len(regs), 6), squeeze=False)
        for i, cls in enumerate(("inhibitory", "excitatory")):
            for j, region in enumerate(regs):
                ax = axes[i, j]
                a = p[p.Cohort == f"SEAAD_{region}_{cls}_Dementia"][["Pathway", "dCI"]]
                b = ros[ros.Cohort == f"snRNA_{cls}_AD"][["Pathway", "dCI", "sig"]]
                m = a.merge(b, on="Pathway", suffixes=("_s", "_r"))
                if len(m):
                    ax.scatter(m.dCI_r, m.dCI_s, s=8, c=np.where(m.sig, "#B2182B", "0.6"))
                ax.axhline(0, color="0.5", lw=0.5)
                ax.axvline(0, color="0.5", lw=0.5)
                ax.set_title(f"{cls}, {region}", fontsize=8, loc="left")
                ax.set_xlabel("ΔCI ROSMAP (AD vs NCI)", fontsize=7)
                ax.set_ylabel("ΔCI SEA-AD (dementia vs none)", fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(d, "seaad_vs_rosmap_pathways.png"), dpi=200)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        LOG.warning("scatter figure: %s", e)


def report(out, tests, errs, info):
    L = [
        "# SEA-AD replication of the cell-type analysis",
        time.strftime("%Y-%m-%d %H:%M:%S"),
        "",
        f"Errors: {len(errs)}",
        "",
        "## Cohort construction",
        "```",
        json.dumps(info, indent=1, default=str)[:60000],
        "```",
        "",
        "## Tests",
        "```",
        json.dumps(tests, indent=1, default=str)[:200000],
        "```",
    ]
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(L))


def package(cfg, extra):
    out = cfg["results_dir"]
    with zipfile.ZipFile(cfg["zip_path"], "w", zipfile.ZIP_DEFLATED) as f:
        for root, _, files in os.walk(out):
            for fn in files:
                p = os.path.join(root, fn)
                if os.path.getsize(p) < 300e6:
                    f.write(p, os.path.join("seaad_results", os.path.relpath(p, out)))
        for p in extra:
            if p and os.path.exists(p):
                f.write(p, os.path.join("seaad_results", "00_run", os.path.basename(p)))
    LOG.info("Results archive: %s", cfg["zip_path"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["fetch", "analyze", "all"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = defaults(json.load(open(a.config)))
    if a.threads:
        cfg["threads"] = a.threads
    for sub in SUBDIRS:
        os.makedirs(os.path.join(cfg["results_dir"], sub), exist_ok=True)
    setup_logging(os.path.join(cfg["results_dir"], "00_run", f"seaad_{a.stage}.log"))
    shutil.copy(a.config, os.path.join(cfg["results_dir"], "00_run", "seaad_config.json"))
    rc = 0
    if a.stage in ("fetch", "all"):
        try:
            stage_fetch(cfg)
        except Exception:  # noqa: BLE001
            LOG.error("fetch failed:\n%s", traceback.format_exc())
            rc = 1
    if a.stage in ("analyze", "all"):
        try:
            stage_analyze(cfg)
        except Exception:  # noqa: BLE001
            LOG.error("analysis failed:\n%s", traceback.format_exc())
            rc = 1
        package(cfg, a.extra)
    return rc


if __name__ == "__main__":
    sys.exit(main())

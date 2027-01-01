#!/usr/bin/env python
"""Extension analyses on top of the replication set-up.

  E1  cell-type-resolved shifts: ROSMAP single-nucleus pseudobulk profiles
  E2  added value of the GPR mapping over a GPR-free gene-dispersion baseline
  E3  pan-cancer survival: canalization score and OS / PFI in all TCGA projects
  E4  dose-response: canalization score against Braak, CERAD, CDR and Vonsattel grade
  E5  propagation: canalization shift versus metabolite-dispersion shift (paired cohorts)
  E6  further neurodegenerative cohorts from GEO (HD, PD, ALS, AD) and TCGA-BLCA

Usage:  python run_extension.py --config extension_config.json [--stage fetch|analyze|all]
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

import run_replication as RR  # noqa: E402
from infoflow import composition as C  # noqa: E402
from infoflow import extension as E  # noqa: E402
from infoflow import geo as G  # noqa: E402
from infoflow import replication as RP  # noqa: E402
from infoflow import snrna as SN  # noqa: E402
from infoflow import sources as S  # noqa: E402
from infoflow.cohorts import Cohort, clean_missing, load_all, merge_clinical, read_metadata, _numeric, _read_indexed  # noqa: E402
from infoflow.mapping import GeneResolver, MetaboliteResolver, load_original_cache  # noqa: E402
from infoflow.prepare import prepare_cohort  # noqa: E402
from infoflow.recon import Recon  # noqa: E402
from infoflow.utils import LOG, bh_adjust, load_config, setup_logging, write_json  # noqa: E402

STATE = {}
SUBDIRS = (
    "00_run",
    "01_data",
    "02_casecontrol",
    "03_gpr",
    "04_survival",
    "05_traits",
    "06_propagation",
    "07_celltype",
    "08_tests",
    "09_figures",
)


def ext_defaults(cfg):
    d = {
        "min_normals": 15,
        "max_tumors_pan": 500,
        "exclude_projects": ["TCGA-LAML", "TCGA-DLBC"],
        "seed": 20261211,
        "threads": 32,
        "min_group": 15,
        "min_cells": 50,
        "min_lib": 2e4,
        "n_null": 1000,
        "n_bootstrap": 2000,
        "snrna_roots": [],
        "geo_studies": list(G.GEO_STUDIES),
    }
    for k, v in d.items():
        cfg.setdefault(k, v)
    return cfg


def rep_cfg(cfg):
    r = RR.rep_defaults(json.load(open(cfg["replication_config"])))
    r.update(
        {
            "results_dir": cfg["results_dir"],
            "min_normals": cfg["min_normals"],
            "threads": cfg["threads"],
            "min_group": cfg["min_group"],
            "n_bootstrap": cfg["n_bootstrap"],
        }
    )
    return r


# --------------------------------------------------------------------------- fetch
def stage_fetch(cfg):
    inv = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}
    rcfg = rep_cfg(cfg)
    try:
        rinv = RR.stage_fetch(rcfg)
        inv["replication_inventory"] = {k: v for k, v in rinv.items() if k != "ampad_files"}
        inv["ampad_files"] = rinv.get("ampad_files")
    except Exception as e:  # noqa: BLE001
        LOG.error("replication data: %s", traceback.format_exc())
        inv["replication_error"] = repr(e)
    sess = S._session()
    os.makedirs(cfg["tcga_pan_dir"], exist_ok=True)
    try:
        projects = [p for p in S.tcga_projects_all(sess) if p not in cfg["exclude_projects"]]
        inv["pan_projects"] = projects
        for p in projects:
            try:
                S.fetch_tcga_project(sess, p, cfg["tcga_pan_dir"], cfg["max_tumors_pan"], cfg["seed"], tumors_only=True)
            except Exception as e:  # noqa: BLE001
                LOG.error("TCGA pan %s: %s", p, e)
                inv.setdefault("pan_errors", {})[p] = repr(e)
        cdr = S.fetch_tcga_cdr(sess, cfg["tcga_cdr_csv"])
        inv["cdr_patients"] = None if cdr is None else int(len(cdr))
        api = S.fetch_tcga_clinical_api(sess, projects, cfg["tcga_api_clin_csv"])
        inv["api_clinical_patients"] = int(len(api))
    except Exception as e:  # noqa: BLE001
        LOG.error("TCGA pan-cancer: %s", traceback.format_exc())
        inv["pan_error"] = repr(e)
    inv["geo"] = G.fetch_geo(sess, cfg["geo_dir"], cfg["geo_studies"])
    found = SN.locate(cfg["snrna_roots"])
    inv["snrna_candidates"] = [{**x, "head": SN.read_text_head(x["path"])[:600]} for x in found["inventory"][:200]]
    inv["snrna_annotation"] = found["annotation"]
    write_json(inv, os.path.join(cfg["results_dir"], "00_run", "extension_inventory.json"))
    return inv


# --------------------------------------------------------------------------- helpers
def col(df, *names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        for k in (n.lower(), "clin_" + n.lower()):
            if k in low:
                return low[k]
    return None


def num(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace("+", "", regex=False).str.extract(r"([-\d.]+)")[0], errors="coerce").values


def rosmap_clinical_paths(cfg_orig, found):
    paths = (cfg_orig.get("neuro_clinical_files") or {}).get("ROSMAP", []) or []
    paths = [paths] if isinstance(paths, str) else list(paths)
    paths += list(found.get("rosmap_clinical", []) or [])
    out = []
    for p in paths:
        if p and os.path.exists(p) and p not in out:
            try:
                c = pd.read_csv(p, nrows=5, dtype=str)
            except Exception:  # noqa: BLE001
                continue
            if col(c, "cogdx") and (col(c, "individualID") or col(c, "projid")):
                out.append(p)
    return out


def rosmap_lookup(clin_path, ids):
    """Clinical rows of ROSMAP individuals; ids may be individualIDs (R...) or projids."""
    c = pd.read_csv(clin_path, low_memory=False, dtype=str)
    ind, prj = col(c, "individualID"), col(c, "projid")
    lut = {}
    for k in range(len(c)):
        if ind and pd.notna(c[ind].iat[k]):
            lut[str(c[ind].iat[k]).strip()] = k
        if prj and pd.notna(c[prj].iat[k]):
            p = str(c[prj].iat[k]).strip().split(".")[0]
            lut[p] = k
            lut[p.lstrip("0")] = k
    pos = [lut.get(str(i).strip(), lut.get(str(i).strip().lstrip("0"))) for i in ids]
    t = pd.DataFrame([c.iloc[k] if k is not None else pd.Series(dtype=object) for k in pos])
    t.index = list(ids)
    return t


def rosmap_traits(t):
    """Traits from a clinical table aligned to the samples (rows = samples)."""
    out = pd.DataFrame(index=t.index)
    cc = col(t, "cogdx")
    cog = num(t[cc]) if cc else np.full(len(t), np.nan)
    out["cogdx"] = cog
    out["trait_dx_stage"] = pd.Series(cog, index=out.index).map({1: 0, 2: 1, 3: 1, 4: 2, 5: 2})
    if col(t, "braaksc"):
        out["trait_braak"] = num(t[col(t, "braaksc")])
    if col(t, "ceradsc"):
        out["trait_cerad_severity"] = 4 - num(t[col(t, "ceradsc")])
    for k, names in (("age", ("age_death",)), ("sex", ("msex",)), ("pmi", ("pmi",))):
        c2 = col(t, *names)
        if c2:
            out[k] = num(t[c2])
    return out


# --------------------------------------------------------------------------- entries
def entry(kind, spec, T, Xsym, healthy, **kw):
    return {"kind": kind, "spec": spec, "T": T, "Xsym": Xsym, "healthy": np.asarray(healthy, bool), **kw}


def casecontrol_entries(cfg, rcfg, cfg_orig, resolver, inv):
    ents, info = [], []
    cohorts, derr = load_all(cfg_orig)
    paired = {"ROSMAP": set(), "Mayo": set(), "ROSMAP_exact": set(), "MayoRNASeq_exact": set()}
    for k, c in cohorts.items():
        if k in ("AD1", "MCI"):
            paired["ROSMAP"] |= set(map(str, c.T.index))
            paired["ROSMAP_exact"] |= set(map(str, c.T.index))
        if k == "AD2":
            paired["Mayo"] |= {re.sub(r"\D", "", str(i)) for i in c.T.index}
            paired["MayoRNASeq_exact"] |= set(map(str, c.T.index))
        spec = {
            "key": k,
            "regime": c.regime,
            "study": "atlas" if c.regime == "Cancer" else k,
            "tissue": RR.DISPLAY[k],
            "set": "discovery",
            "block": RR.DISC_BLOCK.get(k, k),
        }
        ents.append(entry("cc", spec, c.T, RP.to_symbols(c.T, resolver), c.healthy, M=c.M))
    for spec, X, Xs, h, cid in RR.tcga_cohorts(rcfg)[0]:
        ents.append(entry("cc", spec, X, Xs, h, case_ids=cid))
    p_specs, p_info = RR.processed_cohorts(rcfg, cfg_orig, resolver, paired)
    ents += [entry("cc", sp, X, Xs, h) for sp, X, Xs, h, _ in p_specs]
    found = inv.get("ampad_files") or S.locate_ampad(rcfg["ampad_roots"] + [rcfg["ampad_download_dir"]])
    a_specs, a_info = RR.ampad_cohorts(rcfg, found, resolver, paired)
    ents += [entry("cc", sp, X, Xs, h) for sp, X, Xs, h, _ in a_specs]
    info += p_info + a_info
    # GEO
    for acc in cfg["geo_studies"]:
        d = os.path.join(cfg["geo_dir"], acc)
        try:
            T, smp = G.load_geo_study(acc, d)
            gs = G.GEO_STUDIES[acc]
            regions = [None]
            if gs.get("region_tag") and gs["region_tag"] in smp.columns:
                smp["_region"] = (
                    smp[gs["region_tag"]]
                    .astype(str)
                    .map(lambda v: "motor" if "motor" in v.lower() else ("frontal" if "frontal" in v.lower() else None))
                )
                regions = sorted(smp["_region"].dropna().unique())
            for name in gs["contrasts"]:
                for reg in regions:
                    s2 = smp if reg is None else smp[smp["_region"] == reg]
                    if "subject id" in s2.columns:
                        s2 = s2[~s2["subject id"].duplicated()]
                    lab = s2[f"label_{name}"].dropna()
                    nd, nc = int((lab == "disease").sum()), int((lab == "control").sum())
                    key = f"{acc}_{name}" + (f"_{reg}" if reg else "")
                    row = {"study": acc, "contrast": name, "region": reg, "n_disease": nd, "n_control": nc}
                    if nd < cfg["min_group"] or nc < cfg["min_group"]:
                        info.append({**row, "status": "too few samples"})
                        continue
                    X = T.loc[lab.index]
                    X = X.loc[:, X.notna().mean() > 0.8].fillna(X.median())
                    spec = {
                        "key": key,
                        "regime": "Neuro",
                        "study": acc,
                        "tissue": gs["tissue"] + (f" {reg}" if reg else ""),
                        "set": "replication",
                        "block": acc,
                        "disease": name,
                    }
                    ents.append(entry("cc", spec, X, RP.to_symbols(X, resolver), (lab == "control").values))
                    info.append({**row, "status": "used"})
            if gs.get("trait") and gs["trait"] in smp.columns:
                lab = smp[f"label_{list(gs['contrasts'])[0]}"]
                tr = pd.to_numeric(smp[gs["trait"]], errors="coerce")
                tr[lab == "control"] = 0
                keep = tr.notna()
                X = T.loc[keep[keep].index]
                traits = pd.DataFrame({"trait_" + re.sub(r"\W+", "_", gs["trait"]): tr[keep].values}, index=X.index)
                spec = {"key": f"{acc}_trait", "regime": "Neuro", "study": acc, "set": "trait"}
                ents.append(entry("trait", spec, X, RP.to_symbols(X, resolver), (lab[keep] == "control").values, traits=traits, covars=[]))
        except Exception as e:  # noqa: BLE001
            LOG.error("GEO %s: %s", acc, traceback.format_exc())
            info.append({"study": acc, "status": f"error: {e!r}"})
    return ents, info, derr, paired, found


def trait_entries(cfg, rcfg, cfg_orig, resolver, found):
    ents, info = [], []
    clin_paths = rosmap_clinical_paths(cfg_orig, found)
    # ROSMAP bulk (processed_by_cohort), all individuals
    try:
        folder = os.path.join(cfg_orig["processed_root"], "ROSMAP")
        T = _numeric(_read_indexed(os.path.join(folder, "transcriptomics_processed.csv")))
        T = T.groupby(level=0).mean() if T.index.duplicated().any() else T
        meta = merge_clinical(read_metadata(folder), clin_paths[:1], list(T.index), "ROSMAP") if clin_paths else read_metadata(folder)
        t = meta.reindex(T.index)
        if col(t, "cogdx") is None or pd.to_numeric(t[col(t, "cogdx")], errors="coerce").notna().sum() < 30:
            t = rosmap_lookup(clin_paths[0], T.index) if clin_paths else t
        tr = rosmap_traits(t)
        ok = tr["cogdx"].notna().values
        T, tr = T.loc[ok], tr.loc[ok]
        T, _, _ = clean_missing(T, cfg_orig["max_missing_fraction"], "median")
        if len(T) >= 30:
            h = (tr["cogdx"] == 1).values
            spec = {"key": "ROSMAP_bulk_traits", "regime": "Neuro", "study": "ROSMAP", "set": "trait"}
            ents.append(entry("trait", spec, T, RP.to_symbols(T, resolver), h, traits=tr, covars=["age", "sex", "pmi"]))
        info.append(
            {"cohort": "ROSMAP bulk", "n": int(len(T)), "n_with_braak": int(tr["trait_braak"].notna().sum()) if "trait_braak" in tr else 0}
        )
    except Exception as e:  # noqa: BLE001
        LOG.error("ROSMAP traits: %s", traceback.format_exc())
        info.append({"cohort": "ROSMAP bulk", "status": f"error: {e!r}"})
    # MSBB regions, all individuals
    try:
        if found.get("msbb_counts"):
            counts = S.read_counts(found["msbb_counts"])
            spec_t = S.specimen_table(found.get("msbb_biospecimen", []))
            link = S.link_specimens(counts.columns, spec_t)
            counts = counts[list(link)]
            counts.columns = [link[c] for c in counts.columns]
            X = S.log_cpm(counts).astype("float32")
            meta = spec_t.reindex(X.index)
            ind = None
            for p in found.get("msbb_individual", []):
                c = S._read_any(p)
                if col(c, "individualID") and col(c, "CDR"):
                    ind = c.set_index(col(c, "individualID"))
                    break
            if ind is not None:
                ind.index = ind.index.astype(str)
                lab = S.diagnosis_msbb(found.get("msbb_individual", []))
                for tissue, g in meta.groupby("tissue"):
                    g = g[~g.individualID.duplicated()]
                    if len(g) < 60:
                        continue
                    r = ind.reindex(g.individualID.astype(str))
                    cer = num(r[col(r, "CERAD")]) if col(r, "CERAD") else np.full(len(r), np.nan)
                    traits = pd.DataFrame(
                        {
                            "trait_cdr": num(r[col(r, "CDR")]),
                            "trait_braak": num(r[col(r, "bbscore", "Braak")]) if col(r, "bbscore", "Braak") else np.nan,
                            "trait_cerad_severity": pd.Series(cer).map({1: 0, 4: 1, 3: 2, 2: 3}).values,
                            "age": num(r[col(r, "ageDeath", "AOD", "age_death")]) if col(r, "ageDeath", "AOD", "age_death") else np.nan,
                            "sex": (
                                (r[col(r, "sex")].astype(str).str.lower().str.startswith("m")).astype(float).values
                                if col(r, "sex")
                                else np.nan
                            ),
                            "pmi": num(r[col(r, "pmi", "PMI")]) if col(r, "pmi", "PMI") else np.nan,
                        },
                        index=g.index,
                    )
                    if col(r, "plaqueMean", "PlaqueMean"):
                        traits["trait_plaque_mean"] = num(r[col(r, "plaqueMean", "PlaqueMean")])
                    h = (g.individualID.astype(str).map(lab) == "control").values
                    Xg = X.loc[g.index]
                    spec = {"key": f"MSBB_{tissue}_traits", "regime": "Neuro", "study": "MSBB", "set": "trait"}
                    covs = [c for c in ("age", "sex", "pmi") if traits[c].notna().mean() > 0.8]
                    ents.append(entry("trait", spec, Xg, RP.to_symbols(Xg, resolver), h, traits=traits, covars=covs))
                    info.append({"cohort": f"MSBB {tissue}", "n": len(g)})
    except Exception as e:  # noqa: BLE001
        LOG.error("MSBB traits: %s", traceback.format_exc())
        info.append({"cohort": "MSBB", "status": f"error: {e!r}"})
    return ents, info, clin_paths


def snrna_entries(cfg, resolver, clin_paths):
    ents, info = [], {}
    found = SN.locate(cfg["snrna_roots"])
    info["candidates"] = len(found["pseudobulk"])
    if not found["pseudobulk"]:
        info["status"] = "no pseudobulk files found"
        return ents, info
    pb, report = SN.load_pseudobulk(found["pseudobulk"])
    info["files"] = report
    ncells = SN.cells_per_individual(found["annotation"])
    if not clin_paths:
        info["status"] = "ROSMAP clinical table not found"
        return ents, info
    for cls, counts in pb.items():
        nuc = None
        if ncells is not None and cls in ncells.columns:
            nuc = ncells[cls].reindex(counts.index).fillna(0)
            counts = counts.loc[(nuc >= cfg["min_cells"]).values]
        X = SN.log_cpm(counts, cfg["min_lib"])
        tr = rosmap_traits(rosmap_lookup(clin_paths[0], X.index))
        # depth of each pseudobulk profile: total counts and number of nuclei (log10)
        tr["loglib"] = np.log10(counts.sum(axis=1).reindex(X.index).astype(float).values)
        if nuc is not None:
            tr["lognuc"] = np.log10(nuc.reindex(X.index).astype(float).clip(lower=1).values)
        known = tr["cogdx"].notna()
        X, tr = X.loc[known.values], tr.loc[known.values]
        depth = [c for c in ("loglib", "lognuc") if c in tr]
        info[cls] = {"n_individuals": int(len(X)), "n_genes": int(X.shape[1]), "cogdx": tr["cogdx"].value_counts().to_dict()}
        if len(X) < 30:
            continue
        Xs = RP.to_symbols(X, resolver)
        for contrast, codes in (("AD", (4,)), ("MCI", (2,))):
            sel = tr["cogdx"].isin((1,) + codes).values
            h = (tr["cogdx"] == 1).values[sel]
            if (~h).sum() < cfg["min_group"] or h.sum() < cfg["min_group"]:
                continue
            spec = {
                "key": f"snRNA_{cls}_{contrast}",
                "regime": "Neuro",
                "study": "ROSMAP_snRNA",
                "tissue": cls,
                "set": "celltype",
                "block": "ROSMAP_snRNA",
            }
            ents.append(entry("cc", spec, X.loc[sel], Xs.loc[sel], h, adjust=tr.loc[sel, depth + ["age", "sex", "pmi"]]))
        spec = {"key": f"snRNA_{cls}_traits", "regime": "Neuro", "study": "ROSMAP_snRNA", "tissue": cls, "set": "trait"}
        ents.append(entry("trait", spec, X, Xs, (tr["cogdx"] == 1).values, traits=tr, covars=["age", "sex", "pmi"] + depth))
        from scipy.stats import mannwhitneyu

        for contrast, codes in (("AD", (4,)), ("MCI", (2,))):
            for c in depth:
                a, b0 = tr.loc[tr.cogdx.isin(codes), c].dropna(), tr.loc[tr.cogdx == 1, c].dropna()
                if len(a) >= 5 and len(b0) >= 5:
                    info[cls][f"{c}_{contrast}_minus_NCI_median"] = float(a.median() - b0.median())
                    info[cls][f"{c}_{contrast}_vs_NCI_p"] = float(mannwhitneyu(a, b0).pvalue)
    return ents, info


def survival_entries(cfg):
    ents = []
    cdr = pd.read_csv(cfg["tcga_cdr_csv"]) if os.path.exists(cfg["tcga_cdr_csv"]) else None
    api = pd.read_csv(cfg["tcga_api_clin_csv"]) if os.path.exists(cfg["tcga_api_clin_csv"]) else None
    clin = (
        pd.concat([x for x in (cdr, api) if x is not None]).drop_duplicates("bcr_patient_barcode")
        if (cdr is not None or api is not None)
        else None
    )
    if clin is None or not os.path.isdir(cfg["tcga_pan_dir"]):
        return ents, {"status": "no clinical data or tumours"}
    clin = clin.set_index("bcr_patient_barcode")
    src = "TCGA-CDR" if cdr is not None else "GDC case records"
    for p in sorted(os.listdir(cfg["tcga_pan_dir"])):
        pdir = os.path.join(cfg["tcga_pan_dir"], p)
        if not os.path.exists(os.path.join(pdir, "expression_log2tpm.csv.gz")):
            continue
        X, smp = S.load_tcga_project(pdir)
        c = clin.reindex(smp.case_id.values)
        d = pd.DataFrame(index=X.index)
        for ep in ("OS", "PFI"):
            if ep in c and f"{ep}.time" in c:
                d[ep] = pd.to_numeric(c[ep], errors="coerce").values
                d[f"{ep}.time"] = pd.to_numeric(c[f"{ep}.time"], errors="coerce").values
        d["age"] = pd.to_numeric(c.get("age_at_initial_pathologic_diagnosis"), errors="coerce").values
        d["stage"] = [S.stage_number(v) for v in c.get("ajcc_pathologic_tumor_stage", pd.Series([np.nan] * len(c)))]
        spec = {"key": p, "regime": "Cancer", "study": "TCGA", "set": "survival"}
        ents.append(entry("surv", spec, X, X, np.zeros(len(X), bool), clin=d))
    return ents, {"clinical_source": src, "n_projects": len(ents)}


# --------------------------------------------------------------------------- worker
def _prep(e):
    M = e.get("M")
    T = e["T"]
    c = Cohort(
        e["spec"]["key"],
        e["spec"]["regime"],
        T,
        M if M is not None else pd.DataFrame(index=T.index),
        e["healthy"],
        e["spec"].get("set", ""),
        {},
    )
    return prepare_cohort(c, STATE["recon"], STATE["resolver"], STATE["mres"], STATE["cfg"])


def _work(i):
    e = STATE["entries"][i]
    cfg = STATE["cfg"]
    key = e["spec"]["key"]
    try:
        prep = _prep(e)
        feats = E.pathway_features(prep, cfg)
        out = {"key": key, "kind": e["kind"]}
        if e["kind"] == "cc":
            spec = dict(e["spec"])
            if e.get("case_ids") is not None:
                spec["case_ids"] = e["case_ids"]
            res = RP.analyze_cohort(spec, prep, e["Xsym"], STATE["sets"], cfg, cfg["seed"] + i)
            if res is None:
                return {"key": key, "error": "no pathways"}
            if e.get("adjust") is not None:
                av, apt = E.adjusted_effects(feats, e["healthy"], e["adjust"].reindex(prep.Tsym.index).values)
                res["summary"].update({f"adj_{k}": v for k, v in av.items()})
                res["adjusted_pathways"] = apt.assign(Cohort=key)
            gv, gpt = E.gpr_added_value(feats, e["healthy"], cfg["seed"] + i)
            res["summary"].update({f"gpr_{k}": v for k, v in gv.items()})
            res["gpr_pathways"] = gpt.assign(Cohort=key)
            if e.get("M") is not None and e["M"].shape[1] > 0:
                ps, pt = E.propagation(key, feats, prep.M, e["healthy"], np.random.default_rng(cfg["seed"] + i), cfg["n_null"])
                if ps is not None:
                    res["propagation"], res["propagation_pathways"] = ps, pt
            out.update(res)
        elif e["kind"] == "trait":
            tr = e["traits"].reindex(prep.Tsym.index)
            extra = []
            comp, covs, axis = C.composition_scores(e["Xsym"].reindex(prep.Tsym.index), STATE["sets"], "Neuro")
            if comp is not None and comp["neuron"].notna().all():
                tr = tr.assign(neuron=comp["neuron"].values)
                extra = ["neuron"]
            t, pt = E.trait_association(key, feats, tr, [c for c in e["covars"] if c in tr and tr[c].notna().mean() > 0.8], extra)
            out.update({"traits": t, "trait_pathways": pt})
        elif e["kind"] == "surv":
            purity = None
            if STATE["sets"] is not None:
                purity = C.estimate_scores(e["Xsym"], STATE["sets"])["estimate"].values
            rows, prow = E.survival_project(key, feats, e["clin"], purity)
            out.update({"survival": rows, "survival_pathways": prow})
        return out
    except Exception:  # noqa: BLE001
        return {"key": key, "error": traceback.format_exc()}


# --------------------------------------------------------------------------- analyze
def stage_analyze(cfg, inv):
    out = cfg["results_dir"]
    rcfg = rep_cfg(cfg)
    cfg_orig = load_config(rcfg["orig_config"])
    for k, v in cfg_orig.items():
        if k not in ("results_dir", "zip_path", "threads", "seed"):
            cfg.setdefault(k, v)
    for k in ("n_perm_sample_labels",):
        cfg.setdefault(k, rcfg.get(k, 10000))
    STATE["cfg"] = cfg
    STATE["recon"] = Recon(cfg_orig["recon_path"])
    tcache = {}
    if cfg_orig.get("use_original_mapping_cache", True):
        tcache, _, _ = load_original_cache(cfg_orig.get("original_mapping_cache_candidates", []))
    resolver = GeneResolver(STATE["recon"], cfg_orig.get("hgnc_path"), cfg_orig.get("uniprot_idmapping_path"), tcache)
    STATE["resolver"], STATE["mres"] = resolver, MetaboliteResolver(STATE["recon"])
    STATE["sets"] = json.load(open(rcfg["estimate_json"])) if os.path.exists(rcfg["estimate_json"]) else None
    cc, cc_info, derr, paired, found = casecontrol_entries(cfg, rcfg, cfg_orig, resolver, inv)
    tr, tr_info, clin_paths = trait_entries(cfg, rcfg, cfg_orig, resolver, found)
    sn, sn_info = snrna_entries(cfg, resolver, clin_paths)
    sv, sv_info = survival_entries(cfg)
    STATE["entries"] = cc + tr + sn + sv
    write_json(
        {"casecontrol": cc_info, "traits": tr_info, "snrna": sn_info, "survival": sv_info},
        os.path.join(out, "01_data", "cohort_construction.json"),
    )
    LOG.info("Entries: %d case-control, %d trait, %d cell-type, %d survival", len(cc), len(tr), len(sn), len(sv))
    n = len(STATE["entries"])
    order = sorted(range(n), key=lambda i: -STATE["entries"][i]["T"].shape[0])
    with mp.get_context("fork").Pool(min(cfg["threads"], n)) as pool:
        res = pool.map(_work, order, chunksize=1)
    errs = {r["key"]: r["error"] for r in res if "error" in r}
    good = [r for r in res if "error" not in r]
    write_json({"errors": errs, "discovery_load_errors": derr}, os.path.join(out, "00_run", "errors.json"))
    tests = collect(good, out, cfg)
    figures(out)
    report(out, tests, errs)
    return tests


def _cat(parts, path):
    parts = [p for p in parts if p is not None and len(p)]
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(path, index=False, compression="gzip" if path.endswith(".gz") else None)
        return pd.concat(parts, ignore_index=True)
    return pd.DataFrame()


def collect(good, out, cfg):
    tests = {}
    cc = [r for r in good if r["kind"] == "cc"]
    summ = pd.DataFrame([r["summary"] for r in cc])
    summ.to_csv(os.path.join(out, "02_casecontrol", "cohort_summary.csv"), index=False)
    _cat([r["pathways"] for r in cc], os.path.join(out, "02_casecontrol", "pathways.csv.gz"))
    _cat([r.get("composition") for r in cc], os.path.join(out, "02_casecontrol", "composition.csv.gz"))
    mp_all = _cat([r.get("mapping") for r in cc], os.path.join(out, "02_casecontrol", "mapping.csv.gz"))
    # regime tests: all neurodegeneration, AD/MCI only, and with or without the new GEO cohorts
    base = summ[summ.set.isin(["discovery", "replication"])]
    tests["regime_all"] = RP.regime_tests(base, cfg["n_bootstrap"], cfg["seed"])
    is_ad = ~base.key.str.contains(r"_(HD|PD|ALS)(_|$)", regex=True)
    tests["regime_AD_MCI_only"] = RP.regime_tests(base[is_ad], cfg["n_bootstrap"], cfg["seed"])
    tests["calibration"] = RP.calibration(base, cfg["n_bootstrap"], cfg["seed"])
    if len(mp_all):
        ok = mp_all.replace([np.inf, -np.inf], np.nan).dropna(subset=["dCI_observed", "dCI_predicted"])
        ok = ok[(ok.dCI_predicted != 0) & ok.Cohort.isin(base.key)]
        from scipy.stats import spearmanr

        tests["mapping_rho"] = float(spearmanr(ok.dCI_observed, ok.dCI_predicted).correlation)
        tests["mapping_n"] = int(len(ok))
    neuro_new = summ[(summ.set == "replication") & summ.study.astype(str).str.startswith("GSE")]
    tests["geo_cohorts"] = (
        neuro_new[["key", "n_disease", "n_control", "n_sig_bh", "median_dCI", "median_dCI_ci_lo", "median_dCI_ci_hi", "p_wilcoxon_dCI"]]
        .round(5)
        .to_dict("records")
    )
    # E2
    gcols = [c for c in summ.columns if c.startswith("gpr_")]
    g = summ[["key", "set", "regime"] + gcols]
    g.to_csv(os.path.join(out, "03_gpr", "gpr_added_value_by_cohort.csv"), index=False)
    _cat([r.get("gpr_pathways") for r in cc], os.path.join(out, "03_gpr", "gpr_pathways.csv.gz"))
    gb = g[g.set.isin(["discovery", "replication"])]
    tests["gpr"] = {
        "n_cohorts": int(len(gb)),
        "median_auc": {k[8:]: float(gb[k].median()) for k in gcols if k.startswith("gpr_auc_")},
        "n_cohorts_auc_CI_gt_GD": int((gb.gpr_auc_CI > gb.gpr_auc_GD).sum()) if "gpr_auc_CI" in gb else None,
        "n_cohorts_auc_full_gt_GD_ME": int((gb["gpr_auc_GD+ME+CI"] > gb["gpr_auc_GD+ME"]).sum()) if "gpr_auc_GD+ME" in gb else None,
        "sum_sig_CI": int(gb.get("gpr_n_sig_CI", pd.Series(dtype=float)).sum()),
        "sum_sig_CI_beyond_GD_ME": int(gb.get("gpr_n_sig_CI_beyond_GD_ME", pd.Series(dtype=float)).sum()),
        "sum_sig_CI_not_GD": int(gb.get("gpr_n_sig_CI_not_GD", pd.Series(dtype=float)).sum()),
        "median_rho_CI_GD": float(gb.get("gpr_median_rho_CI_GD", pd.Series(dtype=float)).median()),
    }
    # E5
    prop = pd.DataFrame([r["propagation"] for r in cc if "propagation" in r])
    prop.to_csv(os.path.join(out, "06_propagation", "propagation_by_cohort.csv"), index=False)
    _cat([r.get("propagation_pathways") for r in cc if "propagation" in r], os.path.join(out, "06_propagation", "propagation_pathways.csv"))
    if len(prop):
        from scipy.stats import combine_pvalues

        tests["propagation"] = {
            "n_cohorts": int(len(prop)),
            "median_rho_dCI_dDM": float(prop.rho_dCI_dDM.median()),
            "n_positive": int((prop.rho_dCI_dDM > 0).sum()),
            "n_p_lt_0.05": int((prop.p_null_one_sided < 0.05).sum()),
            "n_tested": int(prop.p_null_one_sided.notna().sum()),
            "fisher_p": float(combine_pvalues(prop.p_null_one_sided.dropna(), method="fisher")[1]),
            "median_rho_dGD_dDM": float(prop.rho_dGD_dDM.median()),
        }
    # E1
    _cat([r.get("adjusted_pathways") for r in cc], os.path.join(out, "07_celltype", "celltype_adjusted_pathways.csv.gz"))
    ct = summ[summ.set == "celltype"]
    ct.to_csv(os.path.join(out, "07_celltype", "celltype_summary.csv"), index=False)
    tests["celltype"] = (
        ct[
            ["key", "n_disease", "n_control", "n_sig_bh", "median_dCI", "median_dCI_ci_lo", "median_dCI_ci_hi", "p_wilcoxon_dCI"]
            + [c for c in ct.columns if c.startswith("adj_")]
        ]
        .round(5)
        .to_dict("records")
        if len(ct)
        else []
    )
    # E4
    tt = _cat([r.get("traits") for r in good if r["kind"] == "trait"], os.path.join(out, "05_traits", "trait_associations.csv"))
    _cat([r.get("trait_pathways") for r in good if r["kind"] == "trait"], os.path.join(out, "05_traits", "trait_pathways.csv.gz"))
    if len(tt):
        tt["q"] = bh_adjust(tt.p.values)
        tt.to_csv(os.path.join(out, "05_traits", "trait_associations.csv"), index=False)
        tests["traits_CS"] = tt[(tt.score == "CS")].round(5).to_dict("records")
    # E3
    sv = [r for r in good if r["kind"] == "surv"]
    st = pd.DataFrame([x for r in sv for x in r["survival"]])
    st.to_csv(os.path.join(out, "04_survival", "survival_by_project.csv"), index=False)
    sp = pd.DataFrame([x for r in sv for x in r["survival_pathways"]])
    if len(st):
        meta = []
        for ep, g2 in st.groupby("endpoint"):
            for m in ("CS", "GS", "CS_adj", "GS_adj", "CS_GS_adj"):
                if f"logHR_{m}" in g2:
                    meta.append({"endpoint": ep, "model": m, **E.meta_random(g2[f"logHR_{m}"], g2[f"se_{m}"])})
            if "p_LR_CS_given_GS" in g2:
                from scipy.stats import combine_pvalues

                pv = g2.p_LR_CS_given_GS.dropna()
                meta.append(
                    {
                        "endpoint": ep,
                        "model": "LR_CS_given_GS_fisher",
                        "k": int(len(pv)),
                        "p": float(combine_pvalues(pv, method="fisher")[1]) if len(pv) else np.nan,
                        "n_p_lt_0.05": int((pv < 0.05).sum()),
                    }
                )
        meta = pd.DataFrame(meta)
        meta.to_csv(os.path.join(out, "04_survival", "survival_meta.csv"), index=False)
        tests["survival_meta"] = meta.round(6).to_dict("records")
    if len(sp):
        pm = []
        for (ep, pw), g3 in sp.groupby(["endpoint", "Pathway"]):
            r = E.meta_random(g3.logHR, g3.se)
            pm.append({"endpoint": ep, "Pathway": pw, **r})
        pm = pd.DataFrame(pm)
        if "p" in pm:
            pm["q"] = pm.groupby("endpoint")["p"].transform(lambda v: pd.Series(bh_adjust(v.values), index=v.index))
            tests["survival_pathways_q05"] = {ep: int((g4.q < 0.05).sum()) for ep, g4 in pm.groupby("endpoint")}
        pm.to_csv(os.path.join(out, "04_survival", "survival_pathway_meta.csv"), index=False)
        sp.to_csv(os.path.join(out, "04_survival", "survival_pathways_by_project.csv.gz"), index=False, compression="gzip")
    write_json(tests, os.path.join(out, "08_tests", "tests.json"))
    return tests


def figures(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = os.path.join(out, "09_figures")
    try:
        st = pd.read_csv(os.path.join(out, "04_survival", "survival_by_project.csv"))
        for ep, g in st.groupby("endpoint"):
            g = g.dropna(subset=["logHR_CS_adj"]).sort_values("logHR_CS_adj")
            if not len(g):
                continue
            fig, ax = plt.subplots(figsize=(5, 0.2 * len(g) + 1))
            y = np.arange(len(g))
            ax.errorbar(
                np.exp(g.logHR_CS_adj),
                y,
                xerr=[
                    np.exp(g.logHR_CS_adj) - np.exp(g.logHR_CS_adj - 1.96 * g.se_CS_adj),
                    np.exp(g.logHR_CS_adj + 1.96 * g.se_CS_adj) - np.exp(g.logHR_CS_adj),
                ],
                fmt="o",
                color="#B2182B",
                ms=3,
                lw=1,
            )
            ax.axvline(1, color="0.5", lw=0.7)
            ax.set_xscale("log")
            ax.set_yticks(y)
            ax.set_yticklabels(g.Project.str.replace("TCGA-", ""), fontsize=6)
            ax.set_xlabel(f"HR per SD of canalization score ({ep}, adjusted)")
            fig.tight_layout()
            fig.savefig(os.path.join(d, f"E3_survival_{ep}.png"), dpi=200)
            plt.close(fig)
    except Exception as e:  # noqa: BLE001
        LOG.warning("survival figure: %s", e)
    try:
        s = pd.read_csv(os.path.join(out, "02_casecontrol", "cohort_summary.csv"))
        s = s[s.set.isin(["discovery", "replication", "celltype"])].sort_values(["set", "regime", "median_dCI"]).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(6, 0.18 * len(s) + 1))
        for i, r in s.iterrows():
            c = "#B2182B" if r.regime == "Cancer" else ("#5E3C99" if r.set == "celltype" else "#2166AC")
            ax.plot([r.median_dCI_ci_lo, r.median_dCI_ci_hi], [i, i], color=c, lw=1)
            ax.scatter(r.median_dCI, i, color=c, s=12, zorder=3)
        ax.axvline(0, color="0.4", lw=0.6)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(s.key, fontsize=5)
        ax.set_xlabel("median ΔCI with 95% bootstrap CI (symlog)")
        fig.tight_layout()
        fig.savefig(os.path.join(d, "E1_E6_forest_all_cohorts.png"), dpi=200)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        LOG.warning("forest figure: %s", e)


def report(out, tests, errs):
    L = [
        "# Extension analyses",
        time.strftime("%Y-%m-%d %H:%M:%S"),
        "",
        f"Cohort errors: {len(errs)}",
        "",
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
                    f.write(p, os.path.join("extension_results", os.path.relpath(p, out)))
        for p in extra:
            if p and os.path.exists(p):
                f.write(p, os.path.join("extension_results", "00_run", os.path.basename(p)))
    LOG.info("Results archive: %s", cfg["zip_path"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["fetch", "analyze", "all"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = ext_defaults(json.load(open(a.config)))
    if a.threads:
        cfg["threads"] = a.threads
    for sub in SUBDIRS:
        os.makedirs(os.path.join(cfg["results_dir"], sub), exist_ok=True)
    setup_logging(os.path.join(cfg["results_dir"], "00_run", f"extension_{a.stage}.log"))
    shutil.copy(a.config, os.path.join(cfg["results_dir"], "00_run", "extension_config.json"))
    inv = {}
    if a.stage in ("fetch", "all"):
        inv = stage_fetch(cfg)
    else:
        p = os.path.join(cfg["results_dir"], "00_run", "extension_inventory.json")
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

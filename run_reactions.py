#!/usr/bin/env python
"""Reaction-level analyses: coordination and route entropy of alternative routes (package canal).

  calibrate  false-positive rates and power in simulated cohorts that use the real GPR rules
  cohorts    bulk cohorts: coordination, route entropy, matched non-metabolic genes, within-sample index
  snrna      the same for single-nucleus pseudobulk profiles (ROSMAP and SEA-AD)
  perturb    response of partner isozymes to CRISPRi knockdown (Perturb-seq)
  depmap     dependency of cell lines on a gene and the capacity of its partner isozymes
  cells      split-half budgets and coordination between single nuclei
  synth      agreement between cohorts and position in the network

Every stage leaves a marker in the state folder and is skipped when it is done.

  python run_reactions.py --config reactions.json --stage calibrate|cohorts|snrna|perturb|depmap|cells|synth|all
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import pickle
import re
import sys
import time
import traceback
import warnings
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

import run_extension as RE  # noqa: E402
import run_seaad as RS  # noqa: E402
from canal import audit as AU  # noqa: E402
from canal import calibrate as K  # noqa: E402
from canal import cells as CE  # noqa: E402
from canal import cohort as CO  # noqa: E402
from canal import depmap as DM  # noqa: E402
from canal import perturb as PT  # noqa: E402
from canal import rules as R  # noqa: E402
from canal import stats as S  # noqa: E402
from infoflow import composition as C  # noqa: E402
from infoflow import replication as RP  # noqa: E402
from infoflow import seaad as SA  # noqa: E402
from infoflow import snrna as SN  # noqa: E402
from infoflow.mapping import GeneResolver, MetaboliteResolver, load_original_cache  # noqa: E402
from infoflow.recon import Recon  # noqa: E402
from infoflow.utils import LOG, bh_adjust, load_config, setup_logging, write_json  # noqa: E402

G = {}
STAGES = ("calibrate", "cohorts", "snrna", "perturb", "depmap", "cells", "synth")
DEFAULTS = {
    "threads": 64,
    "seed": 20261222,
    "n_perm": 2000,
    "n_boot": 200,
    "n_dec": 20,
    "n_maps": 200,
    "n_maps_level": 40,
    "n_maps_depmap": 200,
    "min_activity": 1.0,
    "n_calibration": 200,
    "calibration_perm": 400,
    "min_cells_perturb": 25,
    "min_expr_perturb": 0.05,
    "max_residual": 0.5,
    "max_rule_genes": 40,
    "min_effect_sd": 0.08,
    "cell_chunk": 4000,
    "cell_maps": 5,
    "min_nuclei": 50,
    "dl_workers": 12,
    "figshare_perturb": {
        "K562_gwps": "https://ndownloader.figshare.com/files/35774443",
        "RPE1": "https://ndownloader.figshare.com/files/35775581",
        "K562_essential": "https://ndownloader.figshare.com/files/35773070",
    },
    "figshare_depmap": {
        "expression.csv": "https://ndownloader.figshare.com/files/51065489",
        "effect.csv": "https://ndownloader.figshare.com/files/51064667",
        "model.csv": "https://ndownloader.figshare.com/files/51065297",
    },
    "human_gem_url": "https://raw.githubusercontent.com/SysBioChalmers/Human-GEM/main/model/Human-GEM.yml",
}


def out(cfg, *a):
    p = os.path.join(cfg["results_dir"], *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def fetch(url, dest, tries=5):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    if not str(url).startswith("http"):
        return url
    import requests

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for k in range(tries):
        try:
            with requests.get(url, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                want = int(r.headers.get("content-length") or 0)
                with open(dest + ".part", "wb") as f:
                    for b in r.iter_content(8 << 20):
                        f.write(b)
            if want and "content-encoding" not in {k.lower() for k in r.headers} and os.path.getsize(dest + ".part") != want:
                raise IOError("incomplete download")
            os.replace(dest + ".part", dest)
            return dest
        except Exception as e:  # noqa: BLE001
            LOG.warning("download %s, try %d: %s", url, k + 1, e)
            time.sleep(20 * (k + 1))
    raise IOError(f"download failed: {url}")


def init(cfg):
    if G:
        return
    co = load_config(cfg["orig_config"])
    recon = Recon(co["recon_path"])
    tc = {}
    if co.get("use_original_mapping_cache", True):
        tc, _, _ = load_original_cache(co.get("original_mapping_cache_candidates", []))
    res = GeneResolver(recon, co.get("hgnc_path"), co.get("uniprot_idmapping_path"), tc)
    nets = [R.from_recon(recon, res)]
    try:
        p = fetch(cfg["human_gem_url"], os.path.join(cfg["data_dir"], "Human-GEM.yml"))
        nets.append(R.from_human_gem(p, res.ens2sym))
    except Exception as e:  # noqa: BLE001
        LOG.warning("Human-GEM not available, Recon3D only: %s", e)
    band = {}
    if co.get("hgnc_path") and os.path.exists(co["hgnc_path"]):
        h = pd.read_csv(co["hgnc_path"], sep="\t", dtype=str, low_memory=False)
        if "location" in h:
            band = {str(a).upper(): str(b) for a, b in zip(h.symbol, h.location) if pd.notna(b)}
    G.update(orig=co, recon=recon, resolver=res, nets=nets, band=band)
    RE.STATE.update(cfg=co, recon=recon, resolver=res, mres=MetaboliteResolver(recon), sets=None)
    ej = cfg.get("estimate_json")
    G["sets"] = json.load(open(ej)) if ej and os.path.exists(ej) else None
    write_json(
        {
            n.name: {"reactions": len(n.rx), "with_rule": sum(1 for r in n.rx.values() if r["tree"] not in (None, "MALFORMED"))}
            for n in nets
        },
        out(cfg, "00_run", "networks.json"),
    )


def sym(g):
    return RP._any_symbol(G["resolver"], g)


# ------------------------------------------------------------------ calibration
def _cal(a):
    s, seed, n, m = a
    try:
        return K.one(G["ccomp"], G["caud"], seed, s, n, m)
    except Exception as e:  # noqa: BLE001
        return {"scenario": s, "seed": seed, "error": repr(e)}


def stage_calibrate(cfg):
    net = G["nets"][0]
    every = set()
    for r in net.rx.values():
        if r["tree"] not in (None, "MALFORMED"):
            every |= {net.key(g) for g in R._leafset(r["tree"])}
    every.discard(None)
    rules = [r for r in net.rules(every) if r["kind"] != "single"]
    genes = sorted(every)
    G["ccomp"], G["caud"] = R.Compiled(rules, genes), AU.Audit(net, genes)
    jobs = [
        (s, cfg["seed"] + 1000 * i + j, cfg["calibration_perm"], 60) for i in range(cfg["n_calibration"]) for j, s in enumerate(K.SCENARIOS)
    ]
    with mp.get_context("fork").Pool(cfg["threads"]) as pool:
        res = pool.map(_cal, jobs, chunksize=1)
    D = pd.DataFrame(res)
    D.to_csv(out(cfg, "01_calibration", "simulations.csv.gz"), index=False)
    pc = [c for c in D if c.startswith(("p_", "ps_"))]
    A = D.groupby("scenario")[pc].agg(lambda x: float(np.mean(x.dropna() < 0.05)))
    B = D.groupby("scenario")[[c for c in D if c.startswith(("fp_", "power", "fdr", "median"))]].mean()
    A.join(B).to_csv(out(cfg, "01_calibration", "rejection_rates.csv"))


# ------------------------------------------------------------------ cohorts
def composition(e):
    try:
        comp, covs, _ = C.composition_scores(e["Xsym"], G["sets"], e["spec"]["regime"])
        if comp is not None and comp[covs].notna().all().all():
            return comp[covs]
    except Exception as x:  # noqa: BLE001
        LOG.warning("composition %s: %s", e["spec"]["key"], x)
    return None


def _entry(i):
    e, cfg = G["entries"][i], G["cfg"]
    k = e["spec"]["key"]
    ck = os.path.join(cfg["state_dir"], "entries", re.sub(r"\W+", "_", k) + f"_{e['kind']}.pkl")
    if os.path.exists(ck):
        return pickle.load(open(ck, "rb"))
    t0 = time.time()
    seed = [cfg["seed"], sum(ord(c) * (j + 1) for j, c in enumerate(k))]
    try:
        if e["kind"] == "trait":
            r = {"kind": "trait", "key": k, "traits": CO.trait_score(e["spec"], e["Xsym"], e["traits"], e["covars"], G["nets"], cfg, seed)}
        else:
            adj = e.get("adjust")
            z = adj if adj is not None else composition(e)
            ll = adj["loglib"].values if adj is not None and "loglib" in adj else None
            if z is not None and ll is not None:
                z = z.drop(columns=["loglib"])  # depth is matched by thinning instead
            r = {
                "kind": "cc",
                "key": k,
                **CO.analyze(
                    e["spec"], e["Xsym"], e["healthy"], G["nets"], cfg, seed, z, "+".join(z.columns) if z is not None else None, ll
                ),
            }
            if e.get("M") is not None and e["M"].shape[1] > 0:
                r["propagation"] = propagation(e, r["rules"], cfg, seed)
        r["seconds"] = time.time() - t0
        os.makedirs(os.path.dirname(ck), exist_ok=True)
        pickle.dump(r, open(ck + ".part", "wb"))
        os.replace(ck + ".part", ck)
        LOG.info("done %s (%.0f s)", k, r["seconds"])
        return r
    except Exception:  # noqa: BLE001
        LOG.error("%s failed:\n%s", k, traceback.format_exc())
        return {"key": k, "kind": e["kind"], "error": traceback.format_exc()[-800:]}


def propagation(e, tab, cfg, seed):
    """Paired cohorts: does a metabolite's variance shift follow the capacity-variance shift of its reactions?"""
    from infoflow.mapping import map_matrix
    from scipy.stats import spearmanr

    if tab is None:
        return None
    M, _ = map_matrix(e["M"], RE.STATE["mres"], "metabolite")
    M = M.astype(float)
    d = ~e["healthy"]
    L = np.log2(M.where(M > 0)) if np.nanmin(M.values) >= 0 and np.nanpercentile(M.values, 99) > 30 else M
    v = np.log2(L[d].var() / L[~d].var()).replace([np.inf, -np.inf], np.nan)
    t = tab[(tab.network == "Recon3D") & tab.testable]
    by = {}
    for r in G["nets"][0].rules(set(e["Xsym"].columns)):
        for x in r["rxns"]:
            by[x] = r["rule"]
    t = t.set_index("rule")
    rows = []
    for m in L.columns:
        rs = {by[x] for x in G["recon"].met_rxns.get(m, []) if x in by and by[x] in t.index}
        if rs and np.isfinite(v[m]):
            q = t.loc[sorted(rs)]
            rows.append((v[m], q["budget_total"].mean(), q["budget_coordination"].mean(), q["budget_source"].mean(), q["raw_dH"].mean()))
    A = pd.DataFrame(rows, columns=["metabolite", "total", "coordination", "source", "route_entropy"])
    res = {"key": e["spec"]["key"], "n_metabolites": len(A)}
    rng = np.random.default_rng(seed)
    for c in ("total", "coordination", "source", "route_entropy"):
        a = A[["metabolite", c]].dropna()
        if len(a) >= 15:
            r = spearmanr(a.metabolite, a[c])[0]
            nl = [spearmanr(rng.permutation(a.metabolite.values), a[c])[0] for _ in range(1000)]
            res[f"rho_{c}"], res[f"p_{c}"] = float(r), float((np.sum(np.abs(nl) >= abs(r)) + 1) / 1001)
    return res


def run_entries(cfg, ents, folder):
    G["entries"], G["cfg"] = ents, cfg
    order = sorted(range(len(ents)), key=lambda i: -ents[i]["Xsym"].shape[0])
    with mp.get_context("fork").Pool(min(cfg["threads"], max(1, len(ents)))) as pool:
        res = pool.map(_entry, order, chunksize=1)
    pd.DataFrame([s for r in res for s in r.get("summary") or []]).to_csv(out(cfg, folder, "summary.csv"), index=False)
    pd.DataFrame([s for r in res for s in r.get("audit") or []]).to_csv(out(cfg, folder, "audit_published_index.csv"), index=False)
    t = [r["rules"] for r in res if r.get("rules") is not None]
    if t:
        pd.concat(t, ignore_index=True).to_csv(out(cfg, folder, "rules.csv.gz"), index=False, float_format="%.5g")
    tr = pd.DataFrame([x for r in res for x in r.get("traits") or []])
    if len(tr):
        tr["q"] = bh_adjust(tr.p.values)
        tr.to_csv(out(cfg, folder, "dose_response.csv"), index=False)
    pr = [r["propagation"] for r in res if r.get("propagation")]
    if pr:
        pd.DataFrame(pr).to_csv(out(cfg, folder, "propagation_to_metabolites.csv"), index=False)
    err = {r["key"]: r["error"] for r in res if "error" in r}
    write_json({"errors": err, "seconds": {r["key"]: r.get("seconds") for r in res}}, out(cfg, folder, "run_info.json"))
    if err and len(err) == len(res):
        raise RuntimeError("every cohort failed")


def ext_cfg(cfg):
    e = RE.ext_defaults(json.load(open(cfg["extension_config"])))
    e["results_dir"], e["threads"] = cfg["results_dir"], cfg["threads"]
    r = RE.rep_cfg(e)
    r["orig_config"] = cfg["orig_config"]
    return e, r


def stage_cohorts(cfg):
    e, r = ext_cfg(cfg)
    inv = {}
    p = cfg.get("extension_inventory")
    if p and os.path.exists(p):
        inv = json.load(open(p))
        af = inv.get("ampad_files") or {}
        if not all(os.path.exists(x) for v in af.values() if v for x in ([v] if isinstance(v, str) else v if isinstance(v, list) else [])):
            inv = {}
    ents, info, derr, _, found = RE.casecontrol_entries(e, r, G["orig"], G["resolver"], inv)
    tr, ti, clin = RE.trait_entries(e, r, G["orig"], G["resolver"], found)
    ents = [x for x in ents if "prot" not in x["spec"]["key"].lower()]
    write_json({"cohorts": info, "traits": ti, "loading_errors": derr, "n_entries": len(ents)}, out(cfg, "02_cohorts", "construction.json"))
    if not ents:
        raise RuntimeError("no cohort could be loaded")
    run_entries(cfg, ents + tr, "02_cohorts")


# ------------------------------------------------------------------ single-nucleus pseudobulk
def snrna_all(cfg):
    e, r = ext_cfg(cfg)
    ents, info = [], {}
    clin = RE.rosmap_clinical_paths(G["orig"], RE.S.locate_ampad(r["ampad_roots"] + [r["ampad_download_dir"]]))
    try:
        a, info["ROSMAP"] = RE.snrna_entries(e, G["resolver"], clin)
        ents += a
    except Exception:  # noqa: BLE001
        LOG.error("ROSMAP pseudobulk: %s", traceback.format_exc())
        info["ROSMAP"] = traceback.format_exc()[-600:]
    try:
        s = json.load(open(cfg["seaad_config"]))
        s["results_dir"] = cfg["results_dir"]
        s = RS.defaults(s)
        a, info["SEA-AD"] = RS.build_entries(s, G["resolver"])
        ents += a
    except Exception:  # noqa: BLE001
        LOG.error("SEA-AD pseudobulk: %s", traceback.format_exc())
        info["SEA-AD"] = traceback.format_exc()[-600:]
    return ents, info


def stage_snrna(cfg):
    ents, info = snrna_all(cfg)
    write_json(info, out(cfg, "03_celltypes", "construction.json"))
    if not ents:
        raise RuntimeError("no pseudobulk profiles found")
    run_entries(cfg, ents, "03_celltypes")


# ------------------------------------------------------------------ external validation
def stage_perturb(cfg):
    sm, inf = [], []
    for name, url in cfg["figshare_perturb"].items():
        try:
            p = fetch(url, os.path.join(cfg["data_dir"], "perturb", name + ".h5ad"))
            for net in G["nets"]:
                P, Q, s, i = PT.analyze(p, name, net, G["band"], cfg, cfg["seed"], sym)
                P.to_csv(out(cfg, "04_perturb", f"pairs_{name}_{net.name}.csv.gz"), index=False, float_format="%.5g")
                Q.to_csv(out(cfg, "04_perturb", f"reactions_{name}_{net.name}.csv.gz"), index=False, float_format="%.5g")
                sm += [{**x, "network": net.name} for x in s]
                inf.append(
                    {
                        **i,
                        "network": net.name,
                        "status": "ok",
                        "median_reaction_compensation": float(Q.compensation.median()) if len(Q) else None,
                    }
                )
        except Exception:  # noqa: BLE001
            LOG.error("perturb %s: %s", name, traceback.format_exc())
            inf.append({"dataset": name, "status": traceback.format_exc()[-500:]})
    pd.DataFrame(sm).to_csv(out(cfg, "04_perturb", "summary.csv"), index=False)
    write_json(inf, out(cfg, "04_perturb", "info.json"))
    if not sm:
        raise RuntimeError("no perturbation data set could be analysed")


def stage_depmap(cfg):
    d = os.path.join(cfg["data_dir"], "depmap")
    f = {k: fetch(u, os.path.join(d, k)) for k, u in cfg["figshare_depmap"].items()}
    E, F, lin = DM.load(f["expression.csv"], f["effect.csv"], f["model.csv"], sym)
    res = {}
    for net in G["nets"]:
        T, res[net.name] = DM.analyze(E, F, lin, net, G["band"], cfg, cfg["seed"])
        T.to_csv(out(cfg, "05_depmap", f"genes_{net.name}.csv"), index=False)
    # coordination of isozymes across cell lines, within lineage
    X = E.T.groupby(level=0).first().T
    X = X.loc[:, X.notna().all()]
    X = X - X.groupby(lin).transform("mean") + X.mean()
    M = X.values.T.astype(float)
    genes = list(X.columns)
    ex = set().union(*[set(r["genes"]) for n in G["nets"] for r in n.rules(set(genes))])
    rng = np.random.default_rng(cfg["seed"])
    for net in G["nets"]:
        comp, ridx, pool = CO.setup(net, genes, ex, M, None)
        ok = K.testable(comp, M[ridx], np.arange(M.shape[1]) % 2)
        lv = S.terms(S.budget(comp, M[ridx], rng, cfg["n_dec"]))["coordination"]
        iso = ok & np.array([r["kind"] == "isozymes" for r in comp.rules])
        nl = [
            np.median(S.terms(S.budget(comp, M[m], rng, 6))["coordination"][iso])
            for m in S.pseudo_maps(M.mean(1), M.std(1), ridx, pool, None, cfg["n_maps_level"], rng)
        ]
        res[net.name].update(
            {
                "K_isozymes": float(np.median(lv[iso])),
                "K_isozymes_pseudo": float(np.median(nl)),
                "K_p_pseudo": S.two_sided_rank(float(np.median(lv[iso])), nl),
            }
        )
        pd.DataFrame(
            {"rule": [r["rule"] for r in comp.rules], "kind": [r["kind"] for r in comp.rules], "testable": ok, "K_cell_lines": lv}
        ).to_csv(out(cfg, "05_depmap", f"coordination_{net.name}.csv"), index=False)
    write_json(res, out(cfg, "05_depmap", "summary.json"))


# ------------------------------------------------------------------ raw nuclei
def _ros_annotation(paths):
    for p in sorted(paths, key=lambda x: ("n437" not in x, x)):
        if not re.search(r"\.(csv|tsv|txt)(\.gz)?$", p):
            continue
        a = pd.read_csv(p, sep="," if ".csv" in p else "\t", low_memory=False)
        cell = next((c for c in a.columns if re.fullmatch(r"cell|barcode|cell.?name|cell.?id|unnamed: 0", str(c), re.I)), None)
        ind = next((c for c in a.columns if re.search(r"individual|projid", str(c), re.I)), None)
        ct = next((c for c in a.columns if re.fullmatch(r"cell.?type", str(c), re.I)), None)
        if cell and ind and ct:
            sub = next(
                (c for c in a.columns if re.fullmatch(r"state|sub.?population|subtype|sub.?type|cell.?state|cluster", str(c), re.I)), None
            )
            return a.set_index(a[cell].astype(str)), ind, ct, sub, p
    return None


def _seaad_one(a):
    region, donor, key, size, cfg = a
    dst = os.path.join(cfg["data_dir"], "cells", f"SEAAD_{region}", donor + ".npz")
    if os.path.exists(dst):
        return {"key": key, "status": "cached"}
    tmp = os.path.join(cfg["data_dir"], "download", region, os.path.basename(key))
    remote = str(cfg["seaad_source"]).startswith("http")
    try:
        r = CE.H5ad(SA.download(cfg["seaad_source"], key, size, tmp))
        o = r.obs
        cls = np.array([SA.broad_class(x, y) for x, y in zip(o["class"], o["subclass"])], dtype=object)
        i = CE.process(
            r,
            cls,
            np.array([donor] * len(o)),
            o["subclass"].astype(str).values,
            G["crules"],
            G["exclude"],
            sym,
            dst,
            cfg["seed"],
            1,
            cfg["cell_chunk"],
            cfg["cell_maps"],
        )
        return {"key": key, "status": "ok", **i}
    except Exception as e:  # noqa: BLE001
        LOG.error("%s: %s", key, traceback.format_exc())
        return {"key": key, "status": f"error: {e!r}"}
    finally:
        if remote and os.path.exists(tmp):
            os.remove(tmp)


def stage_cells(cfg):
    net = G["nets"][0]
    known = G["resolver"].approved or None
    allg = known if known else {net.key(g) for r in net.rx.values() if r["tree"] not in (None, "MALFORMED") for g in R._leafset(r["tree"])}
    G["exclude"] = set().union(*[set(r["genes"]) for n in G["nets"] for r in n.rules(allg)])
    G["crules"] = net.rules(allg)
    log = []
    # ROSMAP objects
    files = sorted(f for d in cfg["h5seurat_dirs"] for f in glob.glob(os.path.join(d, "*.h5[sS]eurat")))
    ann = _ros_annotation([p for d in cfg["h5seurat_dirs"] for p in glob.glob(os.path.join(d, "*annotation*"))])
    LOG.info("ROSMAP: %d h5Seurat files; annotation: %s", len(files), None if ann is None else ann[4])
    for f in files if ann else []:
        name = os.path.basename(f)
        dst = os.path.join(cfg["data_dir"], "cells", "ROSMAP", re.sub(r"\W+", "_", name) + ".npz")
        if os.path.exists(dst):
            log.append({"file": name, "status": "cached"})
            continue
        try:
            a, ind, ct, sub, _ = ann
            r = CE.H5Seurat(f)
            q = a.reindex(r.cells)
            cls = np.array([None if pd.isna(x) or SN.SKIP.search(str(x)) else SN.cell_class(x) for x in q[ct]], dtype=object)
            t0 = time.time()
            i = CE.process(
                r,
                cls,
                q[ind].astype(str).values,
                q[sub].astype(str).values if sub else None,
                G["crules"],
                G["exclude"],
                sym,
                dst,
                cfg["seed"],
                cfg["cell_workers"],
                cfg["cell_chunk"],
                cfg["cell_maps"],
            )
            log.append(
                {
                    "file": name,
                    "status": "ok",
                    "matched_cells": float(q[ct].notna().mean()),
                    "subtype_column": sub,
                    "seconds": time.time() - t0,
                    **i,
                }
            )
            LOG.info("%s", log[-1])
        except Exception:  # noqa: BLE001
            LOG.error("%s: %s", name, traceback.format_exc())
            log.append({"file": name, "status": traceback.format_exc()[-400:]})
    # SEA-AD objects
    jobs = []
    for region, prefix in SA.REGIONS.items():
        try:
            sel = SA.select_objects(SA.list_objects(cfg["seaad_source"], prefix), prefix)
            jobs += [(region, d, k, s, cfg) for d, k, s in sel["items"] if d]
        except Exception as e:  # noqa: BLE001
            log.append({"file": prefix, "status": repr(e)})
    if jobs:
        with mp.get_context("fork").Pool(min(cfg["dl_workers"], len(jobs))) as pool:
            for j, x in enumerate(pool.imap_unordered(_seaad_one, sorted(jobs, key=lambda q: -q[3])), 1):
                log.append(x)
                if j % 10 == 0:
                    LOG.info("SEA-AD nuclei: %d/%d", j, len(jobs))
    lg = pd.DataFrame(log)
    if "key" in lg:  # no donor names in the results
        lg["key"] = lg.key.map(lambda x: "/".join(str(x).split("/")[:2]) if isinstance(x, str) else x)
    lg.to_csv(out(cfg, "06_nuclei", "files.csv"), index=False)
    ents, _ = snrna_all(cfg)
    ents = [e for e in ents if e["kind"] == "cc"]
    meta = {e["spec"]["key"]: (list(map(str, e["Xsym"].index)), e["healthy"], e["adjust"], e["spec"]) for e in ents}
    jobs = []
    for ds in ("ROSMAP", "SEAAD_DFC", "SEAAD_MTG"):
        ps = sorted(glob.glob(os.path.join(cfg["data_dir"], "cells", ds, "*.npz")))
        ps = [p for p in ps if not p.endswith(".tmp.npz")]
        if not ps:
            continue
        halves, coord = CE.load(ps)
        for k, m in meta.items():
            if (ds == "ROSMAP") != k.startswith("snRNA_") or (ds != "ROSMAP" and not k.startswith(ds + "_")):
                continue
            c = m[3]["tissue"]
            if c in halves:
                jobs.append((k, m, halves[c], coord.get(c, {}), ds, c))
    G["cjobs"], G["cfg"] = jobs, cfg
    if not jobs:
        raise RuntimeError("no nuclei files or no matching contrasts")
    with mp.get_context("fork").Pool(min(cfg["threads"], len(jobs))) as pool:
        res = pool.map(_cells_test, range(len(jobs)), chunksize=1)
    pd.DataFrame([r["budget"] for r in res if r.get("budget")]).to_csv(out(cfg, "06_nuclei", "split_half_budget.csv"), index=False)
    pd.DataFrame([r["noise"] for r in res if r.get("noise")]).to_csv(out(cfg, "06_nuclei", "cell_noise_coordination.csv"), index=False)
    for n, f in (("btab", "split_half_rules.csv.gz"), ("ntab", "cell_noise_rules.csv.gz")):
        t = [r[n] for r in res if r.get(n) is not None]
        if t:
            pd.concat(t, ignore_index=True).to_csv(out(cfg, "06_nuclei", f), index=False, float_format="%.5g")
    write_json({r["key"]: r["error"] for r in res if "error" in r}, out(cfg, "06_nuclei", "errors.json"))


def _cells_test(i):
    key, (ids, healthy, adj, spec), hv, cd, ds, cls = G["cjobs"][i]
    cfg = G["cfg"]
    rng = np.random.default_rng([cfg["seed"], i])
    r = {"key": key}
    base = {"key": key, "dataset": ds, "class": cls}
    try:
        h = pd.Series(np.asarray(healthy, bool), index=ids)
        Zall = adj.copy()
        Zall.index = ids
        # (a) split-half budget
        A, B = hv["A"], hv["B"]
        A, B = A.loc[:, ~A.columns.duplicated()], B.loc[:, ~B.columns.duplicated()]
        n = hv["nA"] + hv["nB"]
        keep = [
            x for x in ids if x in A.index and x in B.index and n[x] >= cfg["min_nuclei"] and A.loc[x].sum() > 1e4 and B.loc[x].sum() > 1e4
        ]
        d = (~h[keep].values).astype(float)
        if d.sum() >= 15 and (1 - d).sum() >= 15:
            genes = [g for g in A.columns if g in B.columns]
            LA, LB = (np.log2(q.loc[keep, genes].div(q.loc[keep].sum(axis=1), axis=0) * 1e6 + 1).values.T for q in (A, B))
            Z = S.clean_covariates(Zall.loc[keep].values)
            LA, LB = S.remove_covariates(LA, d, Z), S.remove_covariates(LB, d, Z)
            net = G["nets"][0]
            comp, ridx, _ = CO.setup(net, genes, G["exclude"], LA, d)
            bs = S.budget_shift(comp, LA[ridx], d, rng, cfg["n_dec"], cfg["n_boot"], LB[ridx])
            rel = np.minimum(bs["raw_dis"]["reliability"], bs["raw_ctl"]["reliability"])
            ok = K.testable(comp, LA[ridx], d) & (rel > 0.2) & (bs["raw_dis"]["Vdec"] > 0) & (bs["raw_ctl"]["Vdec"] > 0)
            iso = ok & np.array([x["kind"].startswith("isozymes") for x in comp.rules])
            o = {
                **base,
                "n_disease": int(d.sum()),
                "n_control": int((1 - d).sum()),
                "n_rules": int(iso.sum()),
                "median_reliability": float(np.median(rel)),
            }
            if iso.sum() >= 5:
                for t in ("total", "source", "redundancy", "coordination"):
                    m = [np.median(x[iso]) for x in bs["boot"][t]]
                    o[t] = float(np.median(bs["obs"][t][iso]))
                    o[t + "_lo"], o[t + "_hi"] = (float(x) for x in np.percentile(m, [2.5, 97.5]))
                o["K_control"], o["K_disease"] = float(np.median(bs["ctl"]["coordination"][iso])), float(
                    np.median(bs["dis"]["coordination"][iso])
                )
            r["budget"] = o
            r["btab"] = pd.DataFrame(
                {
                    "key": key,
                    "rule": [x["rule"] for x in comp.rules],
                    "ok": ok,
                    "reliability": rel,
                    **{t: bs["obs"][t] for t in bs["obs"]},
                    **{t + "_se": bs["se"][t] for t in bs["se"]},
                }
            )
        # (b) coordination between single nuclei
        if cd:
            donors, rules, Cm, Om = CE.coord_matrix(cd)
            at = {x: j for j, x in enumerate(donors)}
            keep = [x for x in ids if x in at]
            Y, Yo = Cm[[at[x] for x in keep]], Om[[at[x] for x in keep]]
            d = (~h[keep].values).astype(float)
            fin = np.isfinite(Y[:, :, 0]).mean(0) >= 0.7
            if d.sum() >= 15 and (1 - d).sum() >= 15 and fin.sum() >= 5:
                Z = S.clean_covariates(Zall.loc[keep].values)
                med = lambda M: np.nanmedian(M, axis=1)  # noqa: E731
                real, pseudo = med(Y[:, fin, 0]), (
                    np.nanmean(np.stack([med(Y[:, fin, j]) for j in range(1, Y.shape[2])], 1), 1) if Y.shape[2] > 1 else np.zeros(len(Y))
                )
                own = med(Yo[:, fin, 0])
                o = {
                    **base,
                    "n_disease": int(d.sum()),
                    "n_control": int((1 - d).sum()),
                    "n_rules": int(fin.sum()),
                    "coordination_control": float(np.median(real[d == 0])),
                    "pseudo_control": float(np.median(pseudo[d == 0])),
                    "frac_donors_real_below_pseudo": float(np.mean(real < pseudo)),
                    "own_noise_control": float(np.median(own[d == 0])),
                }
                from scipy.stats import wilcoxon

                o["p_real_vs_pseudo"] = float(wilcoxon(real - pseudo).pvalue)
                for lab, v in (("coordination", real), ("excess", real - pseudo), ("own_noise", own)):
                    b, t, p = (x[0] for x in S.ols_group(S.int_rows(v[None, :]), d, Z)[:3])
                    o.update({f"{lab}_shift_sd": float(b), f"{lab}_t": float(t), f"{lab}_p": float(p)})
                r["noise"] = o
                W = Y[:, fin, 0].T.copy()
                W = np.where(np.isfinite(W), W, np.nanmedian(W, axis=1, keepdims=True))
                g = S.group_test(S.int_rows(W), d, Z, rng, 0)
                r["ntab"] = pd.DataFrame(
                    {
                        "key": key,
                        "rule": np.array(rules)[fin],
                        "level_control": np.nanmedian(Y[d == 0][:, fin, 0], 0),
                        "shift_sd": g["beta"],
                        "t": g["t"],
                        "p": g["p"],
                        "q": g["q"],
                    }
                )
    except Exception:  # noqa: BLE001
        LOG.error("%s: %s", key, traceback.format_exc())
        r["error"] = traceback.format_exc()[-600:]
    return r


# ------------------------------------------------------------------ synthesis
def _load(cfg, *a):
    p = os.path.join(cfg["results_dir"], *a)
    return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 5 else pd.DataFrame()


def stage_synth(cfg):
    from scipy.stats import norm, spearmanr

    T = pd.concat(
        [x for x in (_load(cfg, "02_cohorts", "rules.csv.gz"), _load(cfg, "03_celltypes", "rules.csv.gz")) if len(x)], ignore_index=True
    )
    sm = pd.concat(
        [x for x in (_load(cfg, "02_cohorts", "summary.csv"), _load(cfg, "03_celltypes", "summary.csv")) if len(x)], ignore_index=True
    )
    reg = sm.dropna(subset=["key"]).drop_duplicates("key").set_index("key")
    T = T[T.testable].copy()
    for c in ("zK", "tH", "dH", "dK"):
        a, b = f"adj_{c}", f"raw_{c}"
        T[c] = T[a].where(T[a].notna(), T[b]) if a in T else T[b]
    cors, meta = [], []
    for net, g in T.groupby("network"):
        for v in ("zK", "tH"):
            W = g.pivot_table(index="rule", columns="key", values=v)
            ks = list(W.columns)
            for i, a in enumerate(ks):
                for b in ks[i + 1 :]:
                    q = W[[a, b]].dropna()
                    if len(q) >= 30:
                        rr, p = spearmanr(q[a], q[b])
                        cors.append(
                            {
                                "network": net,
                                "statistic": v,
                                "a": a,
                                "b": b,
                                "block_a": reg.block.get(a),
                                "block_b": reg.block.get(b),
                                "n": len(q),
                                "rho": rr,
                                "p": p,
                            }
                        )
            fam = {
                "tumors_TCGA": [k for k in ks if k.startswith("TCGA_")],
                "tumors_discovery": [k for k in ks if reg.regime.get(k) == "Cancer" and not k.startswith("TCGA_")],
                "AD_neurons": [k for k in ks if re.match(r"snRNA_(ex|in)\w+_AD$|SEAAD_DFC_(ex|in)\w+_Dementia$", k)],
                "AD_glia": [k for k in ks if re.match(r"snRNA_(ast|oli|opc|mic)\w*_AD$", k)],
            }
            for f, m in fam.items():
                if len(m) < 2:
                    continue
                Q = W[m]
                n = Q.notna().sum(axis=1)
                z = Q.sum(axis=1) / np.sqrt(n.clip(lower=1))  # Stouffer; neuron classes of one donor set are not independent, see README
                t = pd.DataFrame(
                    {
                        "network": net,
                        "statistic": v,
                        "family": f,
                        "rule": W.index,
                        "n_cohorts": n.values,
                        "stouffer_z": z.values,
                        "frac_negative": (Q < 0).sum(axis=1).values / n.clip(lower=1).values,
                    }
                )
                t = t[t.n_cohorts >= max(2, 0.6 * len(m))]
                t["p"] = 2 * norm.sf(t.stouffer_z.abs())
                t["q"] = bh_adjust(t.p.values)
                meta.append(t)
    pd.DataFrame(cors).to_csv(out(cfg, "07_synthesis", "between_cohort_correlations.csv.gz"), index=False)
    M = pd.concat(meta, ignore_index=True) if meta else pd.DataFrame()
    if len(M):
        M = M.merge(
            T.drop_duplicates(["network", "rule"])[["network", "rule", "kind", "subsystem", "n_genes"]], on=["network", "rule"], how="left"
        )
        M.to_csv(out(cfg, "07_synthesis", "consensus_rules.csv.gz"), index=False)
    # topology: does buffering depend on where a reaction sits in the network?
    rows = []
    for net in G["nets"]:
        tp = net.topology()
        g = T[T.network == net.name]
        if not len(g):
            continue
        rl = {r["rule"]: r for r in net.rules(set().union(*[set(re.findall(r"[^(),]+", x)) - {"or", "and"} for x in g.rule.unique()]))}
        X = pd.DataFrame(
            [
                {
                    "rule": k,
                    "choke": max(tp[x]["choke"] for x in r["rxns"]),
                    "min_deg": min(tp[x]["min_deg"] for x in r["rxns"]),
                    "n_rxns_rule": len(r["rxns"]),
                }
                for k, r in rl.items()
            ]
        )
        for key, q in g.groupby("key"):
            q = q.merge(X, on="rule")
            for v in ("adj_K_control", "raw_K_control", "H_control", "dK", "dH"):
                if v not in q or q[v].notna().sum() < 40 or q.choke.nunique() < 2:
                    continue
                w = q.dropna(subset=[v])
                Z = np.column_stack(
                    [np.ones(len(w)), np.log(w.n_genes), np.log(w.n_rxns_rule), (w.kind.str.startswith("isozymes")).astype(float)]
                )
                y = S.int_rows(w[v].values[None, :])
                b, t, p = (x[0] for x in S.ols_group(y, w.choke.astype(float).values, S.clean_covariates(Z[:, 1:]))[:3])
                rows.append(
                    {
                        "network": net.name,
                        "key": key,
                        "quantity": v,
                        "n": len(w),
                        "choke_effect_sd": b,
                        "t": t,
                        "p": p,
                        "rho_min_degree": spearmanr(w.min_deg, w[v])[0],
                    }
                )
    pd.DataFrame(rows).to_csv(out(cfg, "07_synthesis", "topology.csv"), index=False)
    # joining the evidence: observational coordination, causal compensation, dependency, tumour loss of routes
    ev = []
    for net in G["nets"]:
        D = _load(cfg, "05_depmap", f"genes_{net.name}.csv")
        L = _load(cfg, "05_depmap", f"coordination_{net.name}.csv")
        for name in cfg["figshare_perturb"]:
            Q = _load(cfg, "04_perturb", f"reactions_{name}_{net.name}.csv.gz")
            if len(Q) and len(L):
                q = Q.groupby("rule").compensation.mean().to_frame().join(L[L.testable].set_index("rule").K_cell_lines).dropna()
                if len(q) >= 20:
                    r, p = spearmanr(q.compensation, q.K_cell_lines)
                    ev.append(
                        {
                            "network": net.name,
                            "test": f"causal compensation ({name}) vs coordination across cell lines (negative expected)",
                            "n": len(q),
                            "rho": r,
                            "p": p,
                        }
                    )
            if len(Q) and len(D):
                q = Q.groupby("target").compensation.mean().to_frame().join(D.set_index("gene")[["t", "mean_effect"]]).dropna()
                if len(q) >= 20:
                    for c in ("t", "mean_effect"):
                        r, p = spearmanr(q.compensation, q[c])
                        ev.append(
                            {
                                "network": net.name,
                                "test": f"causal compensation ({name}) vs DepMap {c} (positive expected)",
                                "n": len(q),
                                "rho": r,
                                "p": p,
                            }
                        )
        if len(D) and len(M):
            z = M[(M.network == net.name) & (M.statistic == "tH") & (M.family == "tumors_TCGA")][
                ["rule", "stouffer_z", "q", "frac_negative", "n_cohorts"]
            ]
            j = D.merge(z, on="rule", how="inner")
            j["candidate"] = (j.q_calibrated < 0.1) & (j.q < 0.05) & (j.stouffer_z < 0)
            j.sort_values(["candidate", "p_calibrated"], ascending=[False, True]).to_csv(
                out(cfg, "07_synthesis", f"vulnerability_candidates_{net.name}.csv"), index=False
            )
    pd.DataFrame(ev).to_csv(out(cfg, "07_synthesis", "cross_evidence.csv"), index=False)


def package(cfg):
    z = cfg["zip_path"]
    with zipfile.ZipFile(z + ".part", "w", zipfile.ZIP_DEFLATED) as f:
        for root, _, files in os.walk(cfg["results_dir"]):
            for fn in files:
                p = os.path.join(root, fn)
                if os.path.getsize(p) < 200e6:
                    f.write(p, os.path.join("results", os.path.relpath(p, cfg["results_dir"])))
    os.replace(z + ".part", z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=STAGES + ("all",))
    a = ap.parse_args()
    cfg = {**DEFAULTS, **json.load(open(a.config))}
    cfg.setdefault("cell_workers", min(32, cfg["threads"]))
    cfg.setdefault("seaad_source", SA.S3)
    cfg.setdefault("h5seurat_dirs", [])
    for d in (cfg["results_dir"], cfg["data_dir"], cfg["state_dir"]):
        os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(cfg["results_dir"], "00_run"), exist_ok=True)
    setup_logging(out(cfg, "00_run", "canal.log"))
    status = {}
    sp = out(cfg, "00_run", "status.json")
    if os.path.exists(sp):
        status = json.load(open(sp))
    init(cfg)
    rc = 0
    for s in STAGES if a.stage == "all" else (a.stage,):
        mark = os.path.join(cfg["state_dir"], s + ".done")
        if os.path.exists(mark) and s != "synth":
            LOG.info("stage %s: already done", s)
            continue
        t0 = time.time()
        LOG.info("==== stage %s", s)
        try:
            globals()["stage_" + s](cfg)
            open(mark, "w").write(time.strftime("%F %T"))
            status[s] = {"status": "ok", "minutes": round((time.time() - t0) / 60, 1)}
        except Exception:  # noqa: BLE001
            LOG.error("stage %s failed:\n%s", s, traceback.format_exc())
            status[s] = {"status": "failed", "error": traceback.format_exc()[-1500:]}
            rc = 1
        write_json(status, sp)
        package(cfg)
    LOG.info("status: %s", {k: v["status"] for k, v in status.items()})
    return rc


if __name__ == "__main__":
    sys.exit(main())

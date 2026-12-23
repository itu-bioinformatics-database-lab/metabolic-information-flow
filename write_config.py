#!/usr/bin/env python
"""Write config.json (stdlib only). Locates the optional mapping
cache, synonym file and AMP-AD clinical files under DATA_ROOT."""

import argparse
import json
import os


def walk(root, proj, maxdepth):
    for dirpath, dirs, files in os.walk(root):
        if dirpath[len(root) :].count(os.sep) >= maxdepth or os.path.abspath(dirpath).startswith(os.path.abspath(proj)):
            dirs[:] = []
            continue
        yield dirpath, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--recon", required=True)
    ap.add_argument("--threads", type=int, default=128)
    a = ap.parse_args()
    root, proj = a.data_root, a.project
    cache, syn = [], []
    clin = {"ROSMAP": [], "MayoRNASeq": []}
    for dirpath, files in walk(root, proj, 4):
        for f in files:
            fl = f.lower()
            p = os.path.join(dirpath, f)
            if fl == "mapping_cache.json":
                cache.append(p)
            elif fl == "new-synonym-mapping.json":
                syn.append(p)
            elif (
                fl.endswith(".csv")
                and dirpath[len(root) :].count(os.sep) < 3
                and ("clinical" in fl or ("individual" in fl and "metadata" in fl))
            ):
                if "rosmap" in p.lower():
                    clin["ROSMAP"].append(p)
                elif "mayo" in p.lower():
                    clin["MayoRNASeq"].append(p)
                else:
                    clin["ROSMAP"].append(p)
                    clin["MayoRNASeq"].append(p)
    cfg = {
        "recon_path": a.recon,
        "trans_dir": os.path.join(root, "datasets", "Transcriptomics_Datasets"),
        "metab_dir": os.path.join(root, "datasets", "Metabolomics_Datasets"),
        "processed_root": os.path.join(root, "processed_by_cohort"),
        "hgnc_path": os.path.join(proj, "resources", "hgnc_complete_set.txt"),
        "uniprot_idmapping_path": os.path.join(proj, "resources", "HUMAN_9606_idmapping_selected.tab.gz"),
        "refmet_cache_path": os.path.join(proj, "resources", "refmet_cache.json"),
        "synonym_mapping_path": syn[0] if syn else "",
        "original_mapping_cache_candidates": cache,
        "use_original_mapping_cache": True,
        "neuro_clinical_files": clin,
        "results_dir": os.path.join(proj, "results", "infoflow_results"),
        "zip_path": os.path.join(proj, "results", "infoflow_results.zip"),
        "threads": a.threads,
        "seed": 20261209,
        "n_perm_sample_labels": 10000,
        "n_perm_gene_labels": 200,
        "n_perm_mi": 1000,
        "n_perm_mi_resampling": 200,
        "n_rewired_networks": 100,
        "rewire_swaps_per_edge": 10,
        "n_resamples": 100,
        "n_bootstrap": 2000,
    }
    ov = os.path.join(proj, "config_overrides.json")
    if os.path.exists(ov):
        with open(ov) as f:
            cfg.update(json.load(f))
        print("  applied overrides from", ov)
    with open(os.path.join(proj, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print("  config.json written")
    print("  Mapping_Cache.json         :", cache[0] if cache else "not found (offline HGNC/UniProt mapping will be used)")
    print("  new-synonym-mapping.json   :", syn[0] if syn else "not found")
    print("  AMP-AD clinical files      :", clin)


if __name__ == "__main__":
    main()

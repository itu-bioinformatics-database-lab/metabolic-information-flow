#!/usr/bin/env python
"""Download/prepare mapping resources (run on the login node at setup time,
because compute nodes may have no internet access).

  * HGNC complete set (symbols, aliases, Entrez, Ensembl, UniProt)
  * UniProt human id-mapping (UniProtKB accession -> Entrez GeneID)
  * RefMet standardized names for every metabolite column (cached JSON),
    so that the RefMet step runs offline on compute nodes.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time
import urllib.request

import re


def clear_metabolite_name(name):
    """Identical to infoflow.mapping.clear_metabolite_name (stdlib-only copy)."""
    if name is None:
        return ""
    name = str(name).strip()
    if name.lower() == "nan":
        return ""
    name = re.sub(r"\s*[\[\(].*?[\]\)]", "", name)
    name = name.replace("'", "").replace('"', "").replace("_", " ")
    name = re.sub(r"(?i)(_pos|_neg|_id| - ion| ion)$", "", name)
    return " ".join(name.lower().split())


HGNC_URLS = [
    "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
    "https://ftp.ebi.ac.uk/pub/databases/genenames/hgnc/tsv/hgnc_complete_set.txt",
]
UNIPROT_URLS = [
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/idmapping/by_organism/HUMAN_9606_idmapping_selected.tab.gz",
    "https://ftp.ebi.ac.uk/pub/databases/uniprot/current_release/knowledgebase/idmapping/by_organism/HUMAN_9606_idmapping_selected.tab.gz",
]
REFMET_URL = "https://www.metabolomicsworkbench.org/databases/refmet/name_to_refmet_new_min.php"


def download(urls, dest, min_bytes):
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        print(f"  present: {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")
        return True
    for u in urls:
        for attempt in range(3):
            try:
                print(f"  downloading {u} (attempt {attempt+1})")
                tmp = dest + ".part"
                with urllib.request.urlopen(u, timeout=120) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                if os.path.getsize(tmp) >= min_bytes:
                    os.replace(tmp, dest)
                    print(f"  saved {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")
                    return True
                print("  file too small, retrying")
            except Exception as e:  # noqa: BLE001
                print(f"  failed: {e}")
                time.sleep(3)
    return False


def metabolite_names(cfg):
    names = set()
    for p in glob.glob(os.path.join(cfg["metab_dir"], "metabData_*.csv")):
        if any(k in os.path.basename(p) for k in ("_AD", "_MCI")):
            continue
        with open(p, encoding="utf-8", errors="replace") as f:
            import csv

            header = next(csv.reader(f))
        names.update(header[1:])
    for study in ("ROSMAP", "MayoRNASeq"):
        p = os.path.join(cfg["processed_root"], study, "metabolomics_processed.csv")
        if os.path.exists(p):
            import csv

            with open(p, encoding="utf-8", errors="replace") as f:
                header = next(csv.reader(f))
            names.update(header[1:])
    return sorted({clear_metabolite_name(n) for n in names if n})


def refmet(cfg, dest):
    if os.path.exists(dest):
        with open(dest, encoding="utf-8") as f:
            cache = json.load(f)
    else:
        cache = {}
    names = [n for n in metabolite_names(cfg) if n and n not in cache]
    print(f"  RefMet: {len(names)} names to query ({len(cache)} already cached)")
    for i in range(0, len(names), 400):
        chunk = names[i : i + 400]
        data = ("metabolite_name=" + urllib.request.quote("\n".join(chunk))).encode()
        ok = False
        for attempt in range(3):
            try:
                req = urllib.request.Request(REFMET_URL, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    lines = r.read().decode("utf-8", errors="replace").split("\n")
                for line in lines[1:]:
                    parts = line.split("\t")
                    if len(parts) >= 2 and parts[0]:
                        cache[parts[0]] = parts[1] if parts[1] != "-" else None
                for n in chunk:
                    cache.setdefault(n, None)
                ok = True
                break
            except Exception as e:  # noqa: BLE001
                print(f"  RefMet chunk {i//400} failed: {e}")
                time.sleep(5)
        if not ok:
            print("  RefMet unavailable for this chunk; those names will be mapped without RefMet")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=0, ensure_ascii=False)
    print(f"  RefMet cache: {dest} ({sum(v is not None for v in cache.values())} standardized names)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    ok_h = os.path.exists(cfg["hgnc_path"]) and os.path.getsize(cfg["hgnc_path"]) > 1e6
    ok_u = os.path.exists(cfg["uniprot_idmapping_path"]) and os.path.getsize(cfg["uniprot_idmapping_path"]) > 1e6
    if a.check_only:
        print(
            f"HGNC table present: {ok_h}; UniProt id-mapping present: {ok_u}; "
            f"RefMet cache present: {os.path.exists(cfg['refmet_cache_path'])}"
        )
        if not (ok_h and ok_u):
            print("Trying to download missing resources from the compute node...")
            download(HGNC_URLS, cfg["hgnc_path"], 1_000_000)
            download(UNIPROT_URLS, cfg["uniprot_idmapping_path"], 1_000_000)
        return 0
    print("[resources] HGNC")
    h = download(HGNC_URLS, cfg["hgnc_path"], 1_000_000)
    print("[resources] UniProt id-mapping")
    u = download(UNIPROT_URLS, cfg["uniprot_idmapping_path"], 1_000_000)
    print("[resources] RefMet")
    try:
        refmet(cfg, cfg["refmet_cache_path"])
    except Exception as e:  # noqa: BLE001
        print(f"  RefMet step failed ({e}); continuing without RefMet names")
    if not (h and u):
        print(
            "WARNING: HGNC and/or UniProt tables could not be downloaded. Gene mapping for the "
            "UniProt-indexed ROSMAP/Mayo files needs the UniProt table."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

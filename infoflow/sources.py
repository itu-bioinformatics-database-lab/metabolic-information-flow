"""Transcriptome-only cohorts used to replicate Module A.

* TCGA (GDC open access, STAR - Counts): primary tumours vs solid tissue normals,
  log2(TPM + 1) of protein-coding genes, one matrix per project.
* AMP-AD RNA-seq harmonization (ROSMAP, MSBB, Mayo): log2(CPM + 1) of the
  harmonized gene counts; one cohort per study, brain region and contrast.
* ESTIMATE stromal and immune gene sets (Yoshihara et al., 2013), read from
  the CRAN package tidyestimate.
"""

import glob
import gzip
import io
import json
import os
import re
import shutil
import tarfile
import time

import numpy as np
import pandas as pd

from .utils import LOG

GDC = "https://api.gdc.cancer.gov"
SAMPLE_TYPES = {"Primary Tumor": False, "Solid Tissue Normal": True}


# --------------------------------------------------------------------------- http
def _session():
    import requests

    s = requests.Session()
    s.headers.update({"User-Agent": "infoflow/1.0"})
    return s


def _post_json(sess, url, payload, timeout=300, tries=5):
    last = None
    for k in range(tries):
        try:
            r = sess.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"POST {url} failed after {tries} tries: {last}")


# --------------------------------------------------------------------------- TCGA
def _filters(project=None, sample_types=None):
    f = [
        {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
        {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["STAR - Counts"]}},
        {"op": "in", "content": {"field": "access", "value": ["open"]}},
        {"op": "in", "content": {"field": "cases.project.program.name", "value": ["TCGA"]}},
    ]
    if project:
        f.append({"op": "in", "content": {"field": "cases.project.project_id", "value": [project]}})
    if sample_types:
        f.append({"op": "in", "content": {"field": "cases.samples.sample_type", "value": list(sample_types)}})
    return {"op": "and", "content": f}


def tcga_projects_with_normals(sess, min_normals):
    """Projects with at least `min_normals` solid-tissue-normal STAR count files."""
    payload = {"filters": _filters(sample_types=["Solid Tissue Normal"]), "facets": "cases.project.project_id", "size": 0, "format": "JSON"}
    r = _post_json(sess, f"{GDC}/files", payload)
    buckets = r.json()["data"]["aggregations"]["cases.project.project_id"]["buckets"]
    counts = {b["key"]: int(b["doc_count"]) for b in buckets}
    return {k: v for k, v in sorted(counts.items()) if v >= min_normals}, counts


def tcga_manifest(sess, project, sample_types=None):
    sample_types = list(sample_types or SAMPLE_TYPES)
    fields = [
        "file_id",
        "file_name",
        "cases.submitter_id",
        "cases.samples.sample_type",
        "cases.samples.submitter_id",
        "cases.samples.portions.analytes.aliquots.submitter_id",
    ]
    payload = {"filters": _filters(project, sample_types), "fields": ",".join(fields), "size": 20000, "format": "JSON"}
    hits = _post_json(sess, f"{GDC}/files", payload).json()["data"]["hits"]
    rows = []
    for h in hits:
        case = (h.get("cases") or [{}])[0]
        st, sid = None, None
        for s in case.get("samples", []):
            if s.get("sample_type") in SAMPLE_TYPES:
                st, sid = s["sample_type"], s.get("submitter_id")
                break
        if st is None:
            continue
        rows.append(
            {
                "file_id": h["file_id"],
                "file_name": h["file_name"],
                "case_id": case.get("submitter_id"),
                "sample_id": sid,
                "sample_type": st,
                "healthy": SAMPLE_TYPES[st],
            }
        )
    m = pd.DataFrame(rows)
    # one file per sample (re-sequenced aliquots: keep the first in sorted order)
    return m.sort_values(["sample_id", "file_name"]).drop_duplicates("sample_id").reset_index(drop=True)


def tcga_select(manifest, max_tumors, seed):
    """All normals; all tumours from patients with a normal; random others up to max_tumors."""
    rng = np.random.default_rng(seed)
    nor = manifest[manifest.healthy]
    tum = manifest[~manifest.healthy].drop_duplicates("case_id")
    paired = tum[tum.case_id.isin(set(nor.case_id))]
    rest = tum[~tum.case_id.isin(set(nor.case_id))]
    k = max(0, max_tumors - len(paired))
    if len(rest) > k:
        rest = rest.iloc[np.sort(rng.choice(len(rest), k, replace=False))]
    return pd.concat([nor, paired, rest]).reset_index(drop=True)


def parse_star_counts(fh):
    df = pd.read_csv(fh, sep="\t", comment="#", dtype={"gene_name": str})
    df = df[df["gene_type"] == "protein_coding"]
    s = pd.Series(df["tpm_unstranded"].astype(float).values, index=df["gene_name"].values)
    return s.groupby(level=0).sum()


def tcga_select_tumors(manifest, max_tumors, seed):
    """Primary tumours only, one per patient, at most max_tumors (random, fixed seed)."""
    rng = np.random.default_rng(seed)
    tum = manifest[~manifest.healthy].drop_duplicates("case_id").reset_index(drop=True)
    if len(tum) > max_tumors:
        tum = tum.iloc[np.sort(rng.choice(len(tum), max_tumors, replace=False))]
    return tum.reset_index(drop=True)


def fetch_tcga_project(sess, project, outdir, max_tumors, seed, batch=40, tumors_only=False):
    """Download, parse and store one project; resumable at batch level."""
    pdir = os.path.join(outdir, project)
    os.makedirs(pdir, exist_ok=True)
    final = os.path.join(pdir, "expression_log2tpm.csv.gz")
    if os.path.exists(final) and os.path.exists(os.path.join(pdir, "samples.csv")):
        return pdir
    man_path = os.path.join(pdir, "manifest_selected.csv")
    if os.path.exists(man_path):
        sel = pd.read_csv(man_path)
    elif tumors_only:
        sel = tcga_select_tumors(tcga_manifest(sess, project, ["Primary Tumor"]), max_tumors, seed)
        sel.to_csv(man_path, index=False)
    else:
        sel = tcga_select(tcga_manifest(sess, project), max_tumors, seed)
        sel.to_csv(man_path, index=False)
    chunk_dir = os.path.join(pdir, "chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    ids = sel.file_id.tolist()
    by_file = sel.set_index("file_name").sample_id.to_dict()
    for b in range(0, len(ids), batch):
        cpath = os.path.join(chunk_dir, f"chunk_{b // batch:04d}.pkl")
        if os.path.exists(cpath):
            continue
        part = ids[b : b + batch]
        cols, last = None, None
        for attempt in range(4):
            try:
                r = _post_json(sess, f"{GDC}/data", {"ids": part}, timeout=900)
                cols = {}
                if len(part) == 1:
                    name = sel.loc[sel.file_id == part[0], "file_name"].iloc[0]
                    cols[by_file[name]] = parse_star_counts(io.BytesIO(r.content))
                else:
                    with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tf:
                        for mem in tf.getmembers():
                            base = os.path.basename(mem.name)
                            if base in by_file and mem.isfile():
                                cols[by_file[base]] = parse_star_counts(tf.extractfile(mem))
                break
            except (EOFError, tarfile.TarError, OSError, ValueError) as e:  # truncated or corrupt archive
                last = e
                LOG.warning("TCGA %s: batch %d attempt %d failed (%s); retrying", project, b // batch + 1, attempt + 1, e)
                time.sleep(20 * (attempt + 1))
        if cols is None:
            raise RuntimeError(f"batch {b // batch + 1} failed after retries: {last!r}")
        pd.DataFrame(cols).astype("float32").to_pickle(cpath)
        LOG.info("TCGA %s: batch %d/%d (%d files)", project, b // batch + 1, (len(ids) + batch - 1) // batch, len(cols))
    mats = [pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(chunk_dir, "chunk_*.pkl")))]
    X = pd.concat(mats, axis=1)
    X = np.log2(X.T.astype(float) + 1).round(4)
    X.index.name = "sample_id"
    X.to_csv(final, compression="gzip")
    smp = sel[sel.sample_id.isin(X.index)][["sample_id", "case_id", "sample_type", "healthy"]]
    smp.to_csv(os.path.join(pdir, "samples.csv"), index=False)
    for p in glob.glob(os.path.join(chunk_dir, "chunk_*.pkl")):
        os.remove(p)
    os.rmdir(chunk_dir)
    LOG.info("TCGA %s: %d samples (%d normal) x %d genes", project, X.shape[0], int(smp.healthy.sum()), X.shape[1])
    return pdir


def tcga_projects_all(sess):
    """Every TCGA project with open STAR count files (primary tumours)."""
    payload = {"filters": _filters(sample_types=["Primary Tumor"]), "facets": "cases.project.project_id", "size": 0, "format": "JSON"}
    r = _post_json(sess, f"{GDC}/files", payload)
    buckets = r.json()["data"]["aggregations"]["cases.project.project_id"]["buckets"]
    return {b["key"]: int(b["doc_count"]) for b in sorted(buckets, key=lambda b: b["key"])}


# TCGA Pan-Cancer Clinical Data Resource (Liu et al., Cell 2018), as distributed by the GDC
CDR_FILE_ID = "1b5f413e-a8d1-4d10-92eb-7c4ae739ed81"
STAGE_MAP = [("IV", 4), ("III", 3), ("II", 2), ("I", 1)]


def stage_number(v):
    s = str(v).upper().replace("STAGE", "").strip()
    for k, n in STAGE_MAP:
        if s.startswith(k):
            return n
    return np.nan


def fetch_tcga_cdr(sess, dest_csv):
    """Curated survival endpoints (OS, PFI, DSS) per patient; returns None if unavailable."""
    if os.path.exists(dest_csv):
        return pd.read_csv(dest_csv)
    need = {"bcr_patient_barcode", "OS", "OS.time"}
    ids = [CDR_FILE_ID]
    try:  # also look the file up by name, in case its id has changed
        payload = {
            "filters": {"op": "in", "content": {"field": "file_name", "value": ["TCGA-CDR-SupplementalTableS1.xlsx"]}},
            "fields": "file_id,file_name",
            "size": 10,
            "format": "JSON",
        }
        ids += [h["file_id"] for h in _post_json(sess, f"{GDC}/files", payload).json()["data"]["hits"] if h["file_id"] not in ids]
    except Exception as e:  # noqa: BLE001
        LOG.warning("GDC file search for TCGA-CDR failed: %s", e)
    x = None
    for fid in ids:
        try:
            r = sess.get(f"{GDC}/data/{fid}", timeout=600)
            r.raise_for_status()
            cand = pd.read_excel(io.BytesIO(r.content), sheet_name=0)
            if need.issubset(cand.columns):
                x = cand
                LOG.info("TCGA-CDR from GDC file %s", fid)
                break
            LOG.warning("GDC file %s lacks the TCGA-CDR columns: %s", fid, list(cand.columns)[:20])
        except Exception as e:  # noqa: BLE001
            LOG.warning("GDC file %s: %s", fid, e)
    try:
        if x is None:
            LOG.warning("TCGA-CDR not available; overall survival will be taken from the GDC case records")
            return None
        keep = [
            c
            for c in [
                "bcr_patient_barcode",
                "type",
                "age_at_initial_pathologic_diagnosis",
                "gender",
                "ajcc_pathologic_tumor_stage",
                "clinical_stage",
                "histological_grade",
                "OS",
                "OS.time",
                "DSS",
                "DSS.time",
                "PFI",
                "PFI.time",
            ]
            if c in x.columns
        ]
        x = x[keep]
        x.to_csv(dest_csv, index=False)
        LOG.info("TCGA-CDR: %d patients", len(x))
        return x
    except Exception as e:  # noqa: BLE001
        LOG.warning("TCGA-CDR not available (%s); overall survival will be taken from the GDC case records", e)
        return None


def fetch_tcga_clinical_api(sess, projects, dest_csv):
    """Overall survival, age and stage from the GDC case records."""
    if os.path.exists(dest_csv):
        return pd.read_csv(dest_csv)
    fields = [
        "submitter_id",
        "project.project_id",
        "demographic.vital_status",
        "demographic.days_to_death",
        "demographic.gender",
        "diagnoses.age_at_diagnosis",
        "diagnoses.days_to_last_follow_up",
        "diagnoses.ajcc_pathologic_stage",
        "follow_ups.days_to_follow_up",
    ]
    rows = []
    for p in projects:
        payload = {
            "filters": {"op": "in", "content": {"field": "project.project_id", "value": [p]}},
            "fields": ",".join(fields),
            "size": 20000,
            "format": "JSON",
        }
        try:
            hits = _post_json(sess, f"{GDC}/cases", payload).json()["data"]["hits"]
        except Exception as e:  # noqa: BLE001
            LOG.warning("GDC cases %s: %s", p, e)
            continue
        for h in hits:
            dem = h.get("demographic") or {}
            dx = h.get("diagnoses") or [{}]
            fu = [f.get("days_to_follow_up") for f in (h.get("follow_ups") or []) if f.get("days_to_follow_up") is not None]
            fu += [d.get("days_to_last_follow_up") for d in dx if d.get("days_to_last_follow_up") is not None]
            dead = str(dem.get("vital_status", "")).lower() == "dead"
            t = dem.get("days_to_death") if dead else (max(fu) if fu else None)
            age = next((d.get("age_at_diagnosis") for d in dx if d.get("age_at_diagnosis") is not None), None)
            stage = next((d.get("ajcc_pathologic_stage") for d in dx if d.get("ajcc_pathologic_stage")), None)
            rows.append(
                {
                    "bcr_patient_barcode": h.get("submitter_id"),
                    "type": p.replace("TCGA-", ""),
                    "age_at_initial_pathologic_diagnosis": age / 365.25 if age else None,
                    "gender": dem.get("gender"),
                    "ajcc_pathologic_tumor_stage": stage,
                    "OS": int(dead) if dem.get("vital_status") else None,
                    "OS.time": t,
                }
            )
    x = pd.DataFrame(rows)
    x.to_csv(dest_csv, index=False)
    LOG.info("GDC case records: %d patients", len(x))
    return x


def load_tcga_project(pdir):
    X = pd.read_csv(os.path.join(pdir, "expression_log2tpm.csv.gz"), index_col=0)
    smp = pd.read_csv(os.path.join(pdir, "samples.csv")).set_index("sample_id").reindex(X.index)
    return X, smp


# --------------------------------------------------------------------------- ESTIMATE
CRAN = "https://cran.r-project.org/src/contrib"


def _sets_from_rda(path):
    """Find the stromal and immune signatures in any object of an .rda file:
    data-frame columns (tidyestimate) or rows (ESTIMATE's SI_geneset)."""
    import pyreadr

    out = {}
    for name, obj in pyreadr.read_r(path).items():
        if not isinstance(obj, pd.DataFrame) or obj.empty:
            continue
        cands = [(str(c), obj[c].dropna().astype(str).tolist()) for c in obj.columns]
        if obj.shape[0] <= 5:
            first = obj.iloc[:, 0].astype(str).tolist()
            idx = [str(i) for i in obj.index]
            labels = idx if any(re.search("strom|immun", i, re.I) for i in idx) else first
            body = obj if labels is idx else obj.iloc[:, 1:]
            for lab, (_, row) in zip(labels, body.iterrows()):
                cands.append((lab, row.dropna().astype(str).tolist()))
        if len(obj.columns) == 1:
            cands.append((name, obj.iloc[:, 0].dropna().astype(str).tolist()))
        for lab, genes in cands:
            genes = [g for g in genes if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-\.]*", g)]
            if 100 <= len(genes) <= 200:
                if re.search("strom", lab, re.I):
                    out["stromal"] = genes
                elif re.search("immun", lab, re.I):
                    out["immune"] = genes
    return out


def fetch_estimate_gene_sets(dest_json):
    """Stromal and immune signatures (141 genes each; Yoshihara et al., 2013), read from
    the CRAN package tidyestimate, or from the original ESTIMATE package (R-Forge)."""
    if os.path.exists(dest_json):
        return json.load(open(dest_json))
    sess = _session()
    urls = []
    try:
        idx = sess.get(f"{CRAN}/PACKAGES", timeout=120).text
        m = re.search(r"Package: tidyestimate\nVersion: ([^\n]+)", idx)
        if m:
            urls.append(f"{CRAN}/tidyestimate_{m.group(1).strip()}.tar.gz")
    except Exception as e:  # noqa: BLE001
        LOG.warning("CRAN index not reachable: %s", e)
    try:
        arch = sess.get(f"{CRAN}/Archive/tidyestimate/", timeout=120).text
        urls += [
            f"{CRAN}/Archive/tidyestimate/{v}" for v in sorted(set(re.findall(r"tidyestimate_[0-9.\-]+\.tar\.gz", arch)), reverse=True)
        ]
    except Exception:  # noqa: BLE001
        pass
    try:
        rf = sess.get("https://download.r-forge.r-project.org/src/contrib/", timeout=120).text
        urls += [
            "https://download.r-forge.r-project.org/src/contrib/" + v
            for v in sorted(set(re.findall(r"estimate_[0-9.\-]+\.tar\.gz", rf)), reverse=True)
        ]
    except Exception:  # noqa: BLE001
        urls.append("https://download.r-forge.r-project.org/src/contrib/estimate_1.0.13.tar.gz")
    work = dest_json + ".d"
    os.makedirs(work, exist_ok=True)
    for u in urls:
        try:
            r = sess.get(u, timeout=300)
            r.raise_for_status()
            sets = {}
            with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tf:
                for k, mem in enumerate(m for m in tf.getmembers() if re.search(r"\.(rda|RData)$", m.name)):
                    tmp = os.path.join(work, f"obj{k}.rda")
                    with open(tmp, "wb") as f:
                        f.write(tf.extractfile(mem).read())
                    try:
                        sets.update(_sets_from_rda(tmp))
                    except Exception as e:  # noqa: BLE001
                        LOG.info("  %s: %s not readable (%s)", os.path.basename(u), mem.name, e)
            if "stromal" in sets and "immune" in sets:
                sets["source"] = u
                json.dump(sets, open(dest_json, "w"), indent=1)
                shutil.rmtree(work, ignore_errors=True)
                LOG.info("ESTIMATE gene sets: %d stromal, %d immune genes (%s)", len(sets["stromal"]), len(sets["immune"]), u)
                return sets
            LOG.warning("no stromal/immune signatures found in %s", u)
        except Exception as e:  # noqa: BLE001
            LOG.warning("ESTIMATE gene sets from %s failed: %s", u, e)
    raise RuntimeError("ESTIMATE gene sets could not be obtained")


# --------------------------------------------------------------------------- AMP-AD files
ROLE_PATTERNS = {
    "rosmap_counts": r"rosmap.*(gene_all_counts|counts?)[^/]*\.(txt|tsv|csv)(\.gz)?$",
    "mayo_counts": r"mayo.*(gene_all_counts|counts?)[^/]*\.(txt|tsv|csv)(\.gz)?$",
    "msbb_counts": r"msbb.*(gene_all_counts|counts?)[^/]*\.(txt|tsv|csv)(\.gz)?$",
    "rosmap_clinical": r"rosmap.*clinical[^/]*\.csv$",
    "rosmap_biospecimen": r"rosmap.*biospecimen[^/]*\.csv$",
    "mayo_individual": r"mayo.*(individual|clinical)[^/]*\.csv$",
    "mayo_biospecimen": r"mayo.*biospecimen[^/]*\.csv$",
    "mayo_covariates": r"mayo.*covariates[^/]*\.(csv|tsv|txt)$",
    "msbb_individual": r"msbb.*(individual|clinical)[^/]*\.csv$",
    "msbb_biospecimen": r"msbb.*biospecimen[^/]*\.csv$",
}
ROLE_EXCLUDE = re.compile(
    r"mirna|ercc|transcript|isoform|tpm|fpkm|meth|proteom|single|snrna|scrna|h5|wgs|" r"swap|star_log|metrics|metabol|\.part$|unmapped",
    re.I,
)
PRUNE = {
    "miniforge3",
    "env",
    "envs",
    ".conda",
    ".cache",
    "pkgs",
    "snrnaseq",
    "results",
    "logs",
    "scratch",
    "node_modules",
    ".git",
    "fastq",
    "bam",
    "buffer",
    "__pycache__",
    "tcga",
}


def locate_ampad(roots, max_depth=7):
    """Find AMP-AD count and metadata files under the given roots (largest file per name)."""
    found = {k: {} for k in ROLE_PATTERNS}
    pats = {k: re.compile(v, re.I) for k, v in ROLE_PATTERNS.items()}
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirs, files in os.walk(root):
            depth = dirpath.count(os.sep) - base_depth
            dirs[:] = [d for d in dirs if d.lower() not in PRUNE and depth < max_depth]
            for fn in files:
                if ROLE_EXCLUDE.search(fn) and not fn.lower().endswith("_clinical.csv"):
                    continue
                for role, pat in pats.items():
                    if pat.search(fn):
                        p = os.path.join(dirpath, fn)
                        key = fn.lower()
                        if key not in found[role] or os.path.getsize(p) > os.path.getsize(found[role][key]):
                            found[role][key] = p
    return {k: sorted(v.values()) for k, v in found.items()}


def synapse_fetch(missing_roles, dest, token, max_minutes=30):
    """Fallback: look for missing AMP-AD files in the RNA-seq harmonization and
    study metadata folders on Synapse and download those that match."""
    import synapseclient
    import synapseutils

    syn = synapseclient.Synapse(silent=True)
    syn.login(authToken=token, silent=True)
    roots = {"counts": ["syn21241740"], "meta": ["syn3219045", "syn5550404", "syn3159438"]}
    pats = {k: re.compile(v, re.I) for k, v in ROLE_PATTERNS.items() if k in missing_roles}
    got = {}
    t0 = time.time()
    os.makedirs(dest, exist_ok=True)
    for kind, ids in roots.items():
        for rid in ids:
            try:
                for (dpath, _), _dirs, files in synapseutils.walk(syn, rid, includeTypes=["folder", "file"]):
                    if time.time() - t0 > max_minutes * 60:
                        LOG.warning("Synapse search stopped after %d min", max_minutes)
                        return got
                    if kind == "meta" and "metadata" not in dpath.lower():
                        continue
                    for fn, fid in files:
                        if ROLE_EXCLUDE.search(fn) and not fn.lower().endswith("_clinical.csv"):
                            continue
                        for role, pat in pats.items():
                            if pat.search(fn):
                                ent = syn.get(fid, downloadLocation=dest, ifcollision="keep.local")
                                got.setdefault(role, []).append(ent.path)
                                LOG.info("Synapse %s -> %s", fid, ent.path)
            except Exception as e:  # noqa: BLE001
                LOG.warning("Synapse walk of %s failed: %s", rid, e)
    return got


# --------------------------------------------------------------------------- AMP-AD loading
def _read_any(path):
    sep = "," if path.lower().endswith(".csv") else "\t"
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        head = f.readline()
    if path.lower().endswith((".txt", ".txt.gz", ".tsv", ".tsv.gz")) and head.count(",") > head.count("\t"):
        sep = ","
    return pd.read_csv(path, sep=sep, low_memory=False)


RAW_COUNT_EXCLUDE = re.compile(r"normali[sz]ed|residual|filtered|cqn|cpm|fpkm|tpm|_vst|voom|logcpm", re.I)


def select_count_files(paths):
    """Keep raw gene count matrices only. The harmonized 'gene_all_counts_matrix_clean'
    files are preferred, then 'gene_all_counts_matrix', then any other raw file (largest)."""
    raw = [p for p in paths if not RAW_COUNT_EXCLUDE.search(os.path.basename(p))]
    for tag in ("gene_all_counts_matrix_clean", "gene_all_counts_matrix"):
        hit = [p for p in raw if tag in os.path.basename(p).lower()]
        if hit:
            return sorted(hit)
    return [max(raw, key=os.path.getsize)] if raw else []


def read_counts(paths):
    """Merge harmonized count matrices (genes x specimens); drop STAR summary rows."""
    mats = []
    paths = select_count_files(paths)
    for p in paths:
        df = _read_any(p)
        gcol = df.columns[0]
        df = df[~df[gcol].astype(str).str.startswith("N_")]
        df = df.set_index(gcol)
        df.index = [str(i).split(".")[0] for i in df.index]
        df = df.apply(pd.to_numeric, errors="coerce")
        df = df.loc[:, df.notna().mean() > 0.9]
        df = df.groupby(level=0).sum()
        mats.append(df)
        LOG.info("counts %s: %d genes x %d specimens", os.path.basename(p), df.shape[0], df.shape[1])
    if not mats:
        return None
    X = pd.concat(mats, axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    return X.groupby(level=0).sum()


def log_cpm(counts):
    lib = counts.sum(axis=0)
    cpm = counts.div(lib.replace(0, np.nan), axis=1) * 1e6
    return np.log2(cpm.fillna(0) + 1).T


def _col(df, *cands):
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def _norm_tissue(t):
    t = str(t).strip().lower()
    table = [
        ("dorsolateral prefrontal", "DLPFC"),
        ("posterior cingulate", "PCC"),
        ("anterior cingulate", "ACC"),
        ("caudate", "HCN"),
        ("temporal cortex", "TCX"),
        ("cerebellum", "CBE"),
        ("frontal pole", "FP"),
        ("superior temporal", "STG"),
        ("parahippocampal", "PHG"),
        ("inferior frontal", "IFG"),
    ]
    for k, v in table:
        if k in t:
            return v
    return re.sub(r"[^A-Za-z0-9]+", "_", t)[:20] or "unknown"


def specimen_table(biospecimen_paths):
    rows = []
    for p in biospecimen_paths:
        b = _read_any(p)
        sc, ic, tc = _col(b, "specimenID"), _col(b, "individualID"), _col(b, "tissue")
        if sc and ic:
            t = b[tc] if tc else "unknown"
            rows.append(
                pd.DataFrame(
                    {
                        "specimenID": b[sc].astype(str),
                        "individualID": b[ic].astype(str),
                        "tissue": pd.Series(t, index=b.index).map(_norm_tissue),
                    }
                )
            )
    if not rows:
        return pd.DataFrame(columns=["specimenID", "individualID", "tissue"])
    return pd.concat(rows).drop_duplicates("specimenID").set_index("specimenID")


def link_specimens(columns, spec):
    """Map count-matrix columns to specimens (exact, then prefix/suffix variants)."""
    out = {}
    keys = set(spec.index)
    for c in columns:
        s = str(c)
        cands = [s, s.split(".")[0], re.sub(r"^X(?=\d)", "", s), s.replace(".", "-"), s.replace("-", "_")]
        for k in cands:
            if k in keys:
                out[c] = k
                break
    return out


def diagnosis_rosmap(clin_paths):
    for p in clin_paths:
        c = _read_any(p)
        ic, dc = _col(c, "individualID"), _col(c, "cogdx")
        if ic and dc:
            code = pd.to_numeric(c[dc], errors="coerce")
            lab = code.map({1: "control", 2: "MCI", 4: "AD"})
            return pd.Series(lab.values, index=c[ic].astype(str)).dropna()
    return pd.Series(dtype=object)


def diagnosis_mayo(ind_paths, cov_paths):
    def mapdx(v):
        s = str(v).strip().lower()
        if s in ("ad", "alzheimer disease", "alzheimer's disease", "alzheimers disease") or "alzheimer" in s:
            return "AD"
        if s in ("control", "ctrl", "normal"):
            return "control"
        return None

    for p in ind_paths:
        c = _read_any(p)
        ic, dc = _col(c, "individualID"), _col(c, "diagnosis", "Diagnosis")
        if ic and dc:
            return pd.Series(c[dc].map(mapdx).values, index=c[ic].astype(str)).dropna(), "individual"
    for p in cov_paths:
        c = _read_any(p)
        ic, dc = _col(c, "ID", "SampleID", "specimenID"), _col(c, "Diagnosis", "diagnosis")
        if ic and dc:
            ids = c[ic].astype(str).str.replace(r"_(TCX|CER|CBE)$", "", regex=True)
            return pd.Series(c[dc].map(mapdx).values, index=ids).dropna(), "covariates"
    return pd.Series(dtype=object), "none"


def diagnosis_msbb(ind_paths):
    """Neuropathology-based contrast: AD = CDR >= 1, Braak >= 4 and CERAD definite or
    probable AD (codes 2, 3); control = CDR <= 0.5, Braak <= 3 and CERAD normal (1)."""
    for p in ind_paths:
        c = _read_any(p)
        ic = _col(c, "individualID")
        cdr, braak, cerad = _col(c, "CDR"), _col(c, "Braak", "bbscore"), _col(c, "CERAD")
        if ic and cdr and braak and cerad:
            C = pd.to_numeric(c[cdr], errors="coerce")
            B = pd.to_numeric(c[braak], errors="coerce")
            E = pd.to_numeric(c[cerad], errors="coerce")
            lab = pd.Series(None, index=c.index, dtype=object)
            lab[(C >= 1) & (B >= 4) & E.isin([2, 3])] = "AD"
            lab[(C <= 0.5) & (B <= 3) & (E == 1)] = "control"
            return pd.Series(lab.values, index=c[ic].astype(str)).dropna()
    return pd.Series(dtype=object)

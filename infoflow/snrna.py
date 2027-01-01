"""Pseudobulk profiles of single-nucleus RNA-seq (ROSMAP DLPFC; Mathys et al., 2023).

The profiles (summed counts per individual and cell type) are read from files
prepared beforehand. Because their exact layout can differ, the
loader accepts several layouts and reports what it found:

  * one matrix per cell type (csv/tsv/txt[.gz], parquet, feather, npz, h5ad,
    or Matrix Market with gene and sample lists), cell type taken from the
    file name, individuals as rows or as columns;
  * one long table with individual, cell type, gene and count columns;
  * one wide table whose column names join individual and cell type.

Cell types are pooled into broad classes: excitatory and inhibitory neurons,
astrocytes, oligodendrocytes, OPCs, microglia and vascular cells.
"""

import gzip
import os
import re

import numpy as np
import pandas as pd

from .utils import LOG

CLASSES = [
    ("excitatory", r"(^|[^a-z])(exc|excit|ext|cux2|it[_ ]|l[2-6])"),
    ("inhibitory", r"(^|[^a-z])(inh|inhib|interneuron|gaba|sst|pvalb|vip|lamp5)"),
    ("astrocyte", r"(^|[^a-z])(ast|astro)"),
    ("oligodendrocyte", r"(^|[^a-z])(oli|oligo)(?!.*(opc|precursor))"),
    ("opc", r"(opc|precursor|polydendro)"),
    ("microglia", r"(^|[^a-z])(mic|micro)"),
    ("vascular", r"(vasc|endo|peri|fib|smc|vlmc|vascular)"),
]
# files that are not one of the classes above, or that pool several of them, are left out
SKIP = re.compile(r"niche|macrophage|monocyte|lymph|t[_ ]?cell|b[_ ]?cell|nk[_ ]|neutrophil|immune", re.I)
ID_PAT = re.compile(r"^(R\d{6,8}|\d{6,9})$")
EXTS = (".csv", ".tsv", ".txt", ".csv.gz", ".tsv.gz", ".txt.gz", ".parquet", ".feather", ".npz", ".h5ad", ".mtx", ".mtx.gz")
PRUNE = {"miniforge3", "env", "envs", ".conda", ".cache", "pkgs", "node_modules", ".git", "fastq", "bam", "tmp", "scratch"}


def cell_class(name):
    n = str(name).lower()
    for cls, pat in CLASSES:
        if re.search(pat, n):
            return cls
    return None


def locate(roots, max_depth=7):
    """Candidate pseudobulk files and the cell annotation table."""
    found = {"pseudobulk": [], "annotation": [], "inventory": []}
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        base = root.rstrip(os.sep).count(os.sep)
        for dp, dirs, files in os.walk(root):
            if dp.count(os.sep) - base >= max_depth:
                dirs[:] = []
            dirs[:] = [x for x in dirs if x.lower() not in PRUNE]
            in_pb = "pseudobulk" in dp.lower() or "pseudo_bulk" in dp.lower()
            for fn in files:
                p = os.path.join(dp, fn)
                low = fn.lower()
                if re.search(r"cell[-_.]?annotation", low) and low.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz")):
                    found["annotation"].append(p)
                if (in_pb or "pseudobulk" in low or "pseudo_bulk" in low) and low.endswith(EXTS):
                    found["pseudobulk"].append(p)
                    found["inventory"].append({"path": p, "bytes": os.path.getsize(p)})
    return found


def _read_table(p):
    low = p.lower()
    if low.endswith(".parquet"):
        return pd.read_parquet(p)
    if low.endswith(".feather"):
        return pd.read_feather(p)
    sep = "," if ".csv" in low else "\t"
    return pd.read_csv(p, sep=sep, low_memory=False)


def _orient(df):
    """Return individuals x genes with numeric values, or None."""
    df = df.copy()
    first = df.columns[0]
    looks_id = df[first].astype(str).head(50).map(lambda v: bool(ID_PAT.match(v.split(".")[0]))).mean() > 0.8
    if df[first].dtype == object or looks_id or re.search(r"projid|individual|donor|subject|sample|unnamed|^id$", str(first), re.I):
        df = df.set_index(first)
        df.index = [str(i).split(".")[0] if looks_id else str(i) for i in df.index]
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    idx_ids = np.mean([bool(ID_PAT.match(i)) for i in df.index[:200]])
    col_ids = np.mean([bool(ID_PAT.match(c)) for c in df.columns[:200]])
    if col_ids > idx_ids:
        df = df.T
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.loc[:, df.notna().mean() > 0.9].fillna(0)
    if df.shape[1] < 100 or df.shape[0] < 10:
        return None
    return df


def _read_npz(p):
    z = np.load(p, allow_pickle=False)
    keys = set(z.files)
    genes = next((z[k] for k in ("genes", "gene_names", "var_names", "features") if k in keys), None)
    samples = next((z[k] for k in ("individuals", "samples", "obs_names", "barcodes", "projid", "ids") if k in keys), None)
    if {"data", "indices", "indptr", "shape"} <= keys:
        from scipy.sparse import csr_matrix, csc_matrix

        shape = tuple(z["shape"])
        fmt = str(z["format"]) if "format" in keys else "csr"
        M = (csc_matrix if "csc" in fmt else csr_matrix)((z["data"], z["indices"], z["indptr"]), shape=shape).toarray()
    else:
        k = next((k for k in ("counts", "X", "matrix", "arr_0") if k in keys), None)
        if k is None:
            return None
        M = z[k]
    if genes is None or samples is None:
        return None
    genes, samples = [str(g) for g in genes], [str(s) for s in samples]
    if M.shape == (len(genes), len(samples)):
        M = M.T
    if M.shape != (len(samples), len(genes)):
        return None
    return pd.DataFrame(M, index=samples, columns=genes)


def _read_mtx(p):
    from scipy.io import mmread

    d = os.path.dirname(p)
    M = mmread(p).tocsr().toarray()
    side = {}
    for fn in os.listdir(d):
        low = fn.lower()
        if any(k in low for k in ("gene", "feature", "var")) and low.endswith((".tsv", ".txt", ".csv", ".tsv.gz", ".txt.gz", ".csv.gz")):
            side["genes"] = os.path.join(d, fn)
        if any(k in low for k in ("sample", "barcode", "obs", "individual", "column")) and low.endswith(
            (".tsv", ".txt", ".csv", ".tsv.gz", ".txt.gz", ".csv.gz")
        ):
            side["samples"] = os.path.join(d, fn)
    if len(side) < 2:
        return None
    rd = lambda q: pd.read_csv(q, sep=None, engine="python", header=None).iloc[:, 0].astype(str).tolist()  # noqa: E731
    genes, samples = rd(side["genes"]), rd(side["samples"])
    if M.shape == (len(genes), len(samples)):
        M = M.T
    return pd.DataFrame(M, index=samples, columns=genes) if M.shape == (len(samples), len(genes)) else None


def _read_h5ad(p):
    import anndata

    a = anndata.read_h5ad(p)
    X = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
    df = pd.DataFrame(X, index=a.obs_names.astype(str), columns=a.var_names.astype(str))
    obs = a.obs.copy()
    obs.index = obs.index.astype(str)
    return df, obs


def load_pseudobulk(paths):
    """{cell class: individuals x genes counts}, report."""
    out, report = {}, []
    for p in paths:
        low = p.lower()
        try:
            if low.endswith(".h5ad"):
                df, obs = _read_h5ad(p)
                ind_col = next((c for c in obs.columns if re.search(r"individual|projid|donor|subject", c, re.I)), None)
                ct_col = next((c for c in obs.columns if re.search(r"cell.?type|celltype|class|major", c, re.I)), None)
                if ind_col and ct_col:
                    for ct, g in obs.groupby(ct_col):
                        cls = cell_class(ct)
                        if cls:
                            sub = df.loc[g.index]
                            sub.index = g[ind_col].astype(str).values
                            out.setdefault(cls, []).append(sub.groupby(level=0).sum())
                    report.append({"path": p, "layout": "h5ad", "status": "used"})
                    continue
                cls = cell_class(os.path.basename(p))
                if cls:
                    out.setdefault(cls, []).append(df)
                    report.append({"path": p, "layout": "h5ad per cell type", "status": "used", "class": cls})
                continue
            if low.endswith(".npz"):
                df = _read_npz(p)
            elif low.endswith((".mtx", ".mtx.gz")):
                df = _read_mtx(p)
            else:
                raw = _read_table(p)
                lc = {c.lower(): c for c in raw.columns}
                ind = next((lc[c] for c in lc if re.search(r"individual|projid|donor|subject", c)), None)
                ctc = next((lc[c] for c in lc if re.search(r"cell.?type|celltype|class", c)), None)
                gc = next((lc[c] for c in lc if re.search(r"^gene|symbol|feature", c)), None)
                vc = next((lc[c] for c in lc if re.search(r"count|value|expr", c)), None)
                if ind and ctc and gc and vc:
                    for ct, g in raw.groupby(ctc):
                        cls = cell_class(ct)
                        if cls:
                            out.setdefault(cls, []).append(g.pivot_table(index=ind, columns=gc, values=vc, aggfunc="sum").fillna(0))
                    report.append({"path": p, "layout": "long", "status": "used"})
                    continue
                df = _orient(raw)
                if df is not None and cell_class(os.path.basename(p)) is None:
                    parts = [re.split(r"[|:]|__", c) for c in df.index]
                    if all(len(x) == 2 for x in parts):
                        lab = pd.DataFrame(parts, index=df.index)
                        kc = 0 if lab[0].map(cell_class).notna().mean() > lab[1].map(cell_class).notna().mean() else 1
                        for ct, g in lab.groupby(kc):
                            cls = cell_class(ct)
                            if cls:
                                sub = df.loc[g.index]
                                sub.index = g[1 - kc].values
                                out.setdefault(cls, []).append(sub)
                        report.append({"path": p, "layout": "wide combined", "status": "used"})
                        continue
            cls = cell_class(os.path.basename(p))
            if SKIP.search(os.path.basename(p)):
                report.append({"path": p, "status": "left out (not a single major class)"})
                continue
            if df is None or cls is None:
                report.append({"path": p, "status": "not parsed" if df is None else "no cell class in name"})
                continue
            out.setdefault(cls, []).append(df)
            report.append(
                {"path": p, "layout": "per cell type", "status": "used", "class": cls, "n_individuals": df.shape[0], "n_genes": df.shape[1]}
            )
        except Exception as e:  # noqa: BLE001
            report.append({"path": p, "status": f"error: {e!r}"})
    merged = {}
    for cls, parts in out.items():
        X = pd.concat(parts, axis=0).fillna(0)
        X.index = X.index.astype(str)
        merged[cls] = X.groupby(level=0).sum()
        LOG.info("pseudobulk %s: %d individuals x %d genes", cls, *merged[cls].shape)
    return merged, report


def cells_per_individual(annotation_paths):
    """Nuclei per individual and cell class from the cell annotation table (or None)."""
    for p in annotation_paths:
        try:
            opener = gzip.open if p.endswith(".gz") else open
            with opener(p, "rt") as f:
                head = f.readline()
            sep = "," if head.count(",") >= head.count("\t") else "\t"
            a = pd.read_csv(p, sep=sep, low_memory=False)
            ind = next((c for c in a.columns if re.search(r"individual|projid", c, re.I)), None)
            ct = next((c for c in a.columns if re.search(r"cell.?type", c, re.I)), None)
            if ind and ct:
                a["cls"] = a[ct].map(cell_class)
                n = a.dropna(subset=["cls"]).groupby([a[ind].astype(str), "cls"]).size().unstack(fill_value=0)
                return n
        except Exception as e:  # noqa: BLE001
            LOG.warning("annotation %s: %s", p, e)
    return None


def log_cpm(counts, min_lib=2e4):
    lib = counts.sum(axis=1)
    keep = lib >= min_lib
    X = counts.loc[keep]
    return np.log2(X.div(X.sum(axis=1), axis=0) * 1e6 + 1)


_REDACT = re.compile(r"(?<![A-Za-z0-9])(R\d{6,8}|\d{5,9})(?![A-Za-z0-9])")


def read_text_head(p, n=5):
    """First lines of a text file with individual identifiers replaced by <id>, for the
    file inventory (shows the layout without exposing identifiers)."""
    opener = gzip.open if p.endswith(".gz") else open
    try:
        with opener(p, "rt", errors="replace") as f:
            lines = [f.readline()[:300] for _ in range(n)]
    except Exception:  # noqa: BLE001
        return ""
    return "".join(_REDACT.sub("<id>", x) for x in lines)


__all__ = ["locate", "load_pseudobulk", "cells_per_individual", "log_cpm", "cell_class", "read_text_head"]

"""Further neurodegenerative cohorts from NCBI GEO.

Each entry gives the files to fetch and how disease and control samples are
recognised. Expression values are used on the scale provided by the
submitters (normalized counts or normalized array intensities).

  GSE64810   Huntington's disease, prefrontal cortex BA9, RNA-seq (Labadorf et al., 2015)
  GSE68719   Parkinson's disease, prefrontal cortex BA9, RNA-seq (Dumitriu et al., 2016)
  GSE33000   Alzheimer's and Huntington's disease, prefrontal cortex, two-colour array (Narayanan et al., 2014)
  GSE132903  Alzheimer's disease, middle temporal gyrus, Illumina array (Piras et al., 2019)
  GSE124439  ALS, frontal and motor cortex, RNA-seq (Tam et al., 2019)
"""

import gzip
import io
import os
import re
import tarfile
import time

import numpy as np
import pandas as pd

from .utils import LOG

FTP = "https://ftp.ncbi.nlm.nih.gov/geo"

GEO_STUDIES = {
    "GSE64810": {
        "kind": "suppl_counts",
        "file": "GSE64810_mlhd_DESeq2_norm_counts_adjust.txt.gz",
        "contrasts": {"HD": "Huntington"},
        "tissue": "BA9",
        "trait": "vonsattel grade",
    },
    "GSE68719": {
        "kind": "suppl_counts",
        "file": "GSE68719_mlpd_PCG_DESeq2_norm_counts.txt.gz",
        "contrasts": {"PD": "Parkinson"},
        "tissue": "BA9",
        "title_prefix": {"C": "control", "P": "PD"},
    },
    "GSE33000": {"kind": "series_matrix", "platform": "GPL4372", "contrasts": {"AD": "Alzheimer", "HD": "Huntington"}, "tissue": "PFC"},
    "GSE132903": {"kind": "series_matrix", "platform": "GPL10558", "contrasts": {"AD": "AD"}, "tissue": "MTG"},
    "GSE124439": {"kind": "raw_tar_counts", "contrasts": {"ALS": "ALS"}, "tissue": "cortex", "region_tag": "cns subregion"},
}
CONTROL_PAT = re.compile(r"^(nd|non[- ]?demented|neurologically normal|normal|control|non-neurological control|ctrl)$", re.I)


def _series_dir(acc):
    return f"{FTP}/series/{acc[:-3]}nnn/{acc}"


def _platform_dir(gpl):
    return f"{FTP}/platforms/{gpl[:-3]}nnn/{gpl}"


def _get(sess, url, dest, tries=4, timeout=900):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    last = None
    for k in range(tries):
        try:
            with sess.get(url, timeout=timeout, stream=True) as r:
                r.raise_for_status()
                tmp = dest + ".part"
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"download failed: {url}: {last}")


def fetch_geo(sess, outdir, studies=None):
    """Download what each study needs; returns {accession: status}."""
    status = {}
    for acc, spec in GEO_STUDIES.items():
        if studies and acc not in studies:
            continue
        d = os.path.join(outdir, acc)
        os.makedirs(d, exist_ok=True)
        try:
            _get(sess, f"{_series_dir(acc)}/matrix/{acc}_series_matrix.txt.gz", os.path.join(d, f"{acc}_series_matrix.txt.gz"))
            if spec["kind"] == "suppl_counts":
                _get(sess, f"{_series_dir(acc)}/suppl/{spec['file']}", os.path.join(d, spec["file"]))
            elif spec["kind"] == "series_matrix":
                gpl = spec["platform"]
                try:
                    _get(sess, f"{_platform_dir(gpl)}/annot/{gpl}.annot.gz", os.path.join(d, f"{gpl}.annot.gz"))
                except Exception:  # noqa: BLE001
                    _get(sess, f"{_platform_dir(gpl)}/soft/{gpl}_family.soft.gz", os.path.join(d, f"{gpl}_family.soft.gz"))
            elif spec["kind"] == "raw_tar_counts":
                _get(sess, f"{_series_dir(acc)}/suppl/{acc}_RAW.tar", os.path.join(d, f"{acc}_RAW.tar"), timeout=3600)
            status[acc] = "ok"
            LOG.info("GEO %s: files ready", acc)
        except Exception as e:  # noqa: BLE001
            status[acc] = f"error: {e!r}"
            LOG.error("GEO %s: %s", acc, e)
    return status


# --------------------------------------------------------------------------- parsing
def parse_series_matrix(path):
    """(sample table with title and characteristics, expression table or None)."""
    meta, rows, in_table = {}, [], False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                in_table = False
                continue
            if in_table:
                rows.append(line.split("\t"))
            elif line.startswith("!Sample_"):
                parts = [p.strip('"') for p in line.split("\t")]
                key = parts[0][len("!Sample_") :]
                meta.setdefault(key, []).append(parts[1:])
    gsm = meta["geo_accession"][0]
    smp = pd.DataFrame({"gsm": gsm, "title": meta.get("title", [gsm])[0]})
    blocks = [b for k in sorted(meta) if k.startswith("characteristics_ch") for b in meta[k]]
    for block in blocks:
        for i, v in enumerate(block):
            if ": " in v:
                tag, val = v.split(": ", 1)
                tag = tag.strip().lower()
                if tag not in smp.columns or pd.isna(smp.loc[i, tag]) or str(smp.loc[i, tag]) == "":
                    smp.loc[i, tag] = val.strip()
    smp = smp.set_index("gsm")
    expr = None
    if len(rows) > 1:
        hdr = [h.strip('"') for h in rows[0]]
        expr = pd.DataFrame([r[1:] for r in rows[1:]], index=[r[0].strip('"') for r in rows[1:]], columns=hdr[1:])
        expr = expr.apply(pd.to_numeric, errors="coerce")
    return smp, expr


def platform_symbols(d, gpl):
    """Probe -> gene symbol from a GEO annot file or the platform SOFT table."""
    p_annot = os.path.join(d, f"{gpl}.annot.gz")
    p_soft = os.path.join(d, f"{gpl}_family.soft.gz")
    path = p_annot if os.path.exists(p_annot) else p_soft
    lines, on = [], False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                on = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if on:
                lines.append(line)
    t = pd.read_csv(io.StringIO("".join(lines)), sep="\t", dtype=str, low_memory=False)
    col = next((c for c in t.columns if re.fullmatch(r"(gene[ _]?symbol|symbol|genesymbol)", c, re.I)), None)
    if col is None:
        col = next((c for c in t.columns if re.search(r"symbol", c, re.I)), None)
    if col is None:
        raise RuntimeError(f"{gpl}: no gene symbol column in {list(t.columns)[:15]}")
    m = t[[t.columns[0], col]].dropna()
    m[col] = m[col].str.split(r"\s*(?:///|//|;|,)\s*").str[0].str.strip()
    m = m[m[col] != ""]
    return pd.Series(m[col].values, index=m[t.columns[0]].astype(str).values)


def _to_genes(expr, probe2sym):
    sym = probe2sym.reindex(expr.index)
    keep = sym.notna()
    X = expr[keep.values]
    X.index = sym[keep].values
    return X.groupby(level=0).mean()


def _label(value, pattern):
    v = str(value).strip()
    if CONTROL_PAT.match(v):
        return "control"
    if re.search(pattern, v, re.I):
        return "disease"
    return None


def load_geo_study(acc, d):
    """Returns (expression samples x features, sample table with 'label_<contrast>' columns)."""
    spec = GEO_STUDIES[acc]
    smp, expr = parse_series_matrix(os.path.join(d, f"{acc}_series_matrix.txt.gz"))
    if spec["kind"] == "suppl_counts":
        X = pd.read_csv(os.path.join(d, spec["file"]), sep="\t", index_col=0)
        X = X.apply(pd.to_numeric, errors="coerce")
        X.index = [str(i).split(".")[0] for i in X.index]
        X = X.groupby(level=0).mean()
        t2g = {str(t).split(" ")[0]: g for g, t in smp["title"].items()}
        cols = {c: t2g.get(str(c)) for c in X.columns}
        X = X[[c for c, g in cols.items() if g]]
        X.columns = [cols[c] for c in X.columns]
        T = np.log2(X.T.clip(lower=0) + 1)  # normalized counts -> log2(x + 1)
    elif spec["kind"] == "series_matrix":
        T = _to_genes(expr, platform_symbols(d, spec["platform"])).T
    else:
        T = read_raw_tar_counts(os.path.join(d, f"{acc}_RAW.tar"))
        T = np.log2(T.div(T.sum(axis=1), axis=0) * 1e6 + 1)
    smp = smp.reindex(T.index)
    diag_col = next((c for c in smp.columns if re.search(r"diagnosis|disease|sample group|status|group", c, re.I)), None)
    for name, pat in spec["contrasts"].items():
        if diag_col is not None:
            lab = smp[diag_col].map(lambda v: _label(v, pat))
        else:
            lab = pd.Series(None, index=smp.index, dtype=object)
        if spec.get("title_prefix"):
            pref = smp["title"].astype(str).str[0].map(spec["title_prefix"])
            lab = pref.map(lambda v: "control" if v == "control" else ("disease" if v == name else None))
        smp[f"label_{name}"] = lab
    return T, smp


def read_raw_tar_counts(path):
    """Per-sample count files (gene id, count) packed in a GEO RAW.tar -> samples x genes."""
    cols = {}
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            if not m.isfile() or not re.search(r"count", m.name, re.I):
                continue
            gsm = re.match(r"(GSM\d+)", os.path.basename(m.name))
            if not gsm:
                continue
            raw = tf.extractfile(m).read()
            if m.name.endswith(".gz"):
                raw = gzip.decompress(raw)
            t = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", header=None, comment="#")
            num = t.columns[-1]
            t = t[pd.to_numeric(t[num], errors="coerce").notna()]
            ids = t[t.columns[0]].astype(str)
            keep = ~ids.str.contains(":") & ~ids.str.startswith("__")
            s = pd.Series(pd.to_numeric(t.loc[keep, num]).values, index=ids[keep].str.split(".").str[0].values)
            cols[gsm.group(1)] = s.groupby(level=0).sum()
    if not cols:
        raise RuntimeError("no count files found in " + path)
    return pd.DataFrame(cols).fillna(0).T

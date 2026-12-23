"""SEA-AD single-nucleus RNA-seq (Seattle Alzheimer's Disease Brain Cell Atlas; Allen Institute;
Gabitto et al., Nat. Neurosci. 2024): an independent cohort for the cell-type analysis.

The processed snRNA-seq objects are open access on AWS (s3://sea-ad-single-cell-profiling, no
account needed). For each region (dorsolateral frontal cortex, DFC; middle temporal gyrus, MTG) the
bucket holds one AnnData file per donor (``donors_objects/``) and one file for all donors. Each file
is read with h5py, in blocks, and the raw UMI counts are summed per donor and broad cell class
(pseudobulk), exactly as for the ROSMAP profiles. Only the summed profiles are kept on disk.

  * list_objects / select_objects  S3 (or local mirror) listing and choice of the newest release
  * download                       resumable HTTPS download with size check
  * aggregate                      pseudobulk sums per donor x class from one h5ad file
  * load_region                    the summed profiles of a region (classes -> donors x genes)
  * donor_table / donor_traits     donor metadata (from the objects, the donor spreadsheet and the
                                   pseudo-progression spreadsheet) and the numeric traits
"""

import glob
import json
import os
import re
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .utils import LOG

S3 = "https://sea-ad-single-cell-profiling.s3.amazonaws.com"
REGIONS = {"DFC": "PFC/RNAseq/", "MTG": "MTG/RNAseq/"}
DONOR_RE = re.compile(r"donors?_objects/(?P<donor>[^/]+?)_SEAAD_[A-Za-z0-9]+_RNAseq_final-nuclei\.(?P<date>\d{4}-\d{2}-\d{2})\.h5ad$")
FULL_RE = re.compile(r"^SEAAD_[A-Za-z0-9]+_RNAseq_final-nuclei\.(?P<date>\d{4}-\d{2}-\d{2})\.h5ad$")

# obs columns used (first column whose name matches, case-insensitive)
OBS_COLS = {
    "donor": r"^donor[ _]?id$|^donor$",
    "class": r"^class$",
    "subclass": r"^subclass$",
    "method": r"^method$",
    "cognitive": r"cognitive[ _]?status",
    "adnc": r"^adnc$|overall[ _]ad[ _]neuropath",
    "braak": r"braak",
    "cerad": r"cerad",
    "thal": r"^thal|thal[ _]phase",
    "age": r"age[ _]at[ _]death|^age$|age_death",
    "sex": r"^sex$",
    "pmi": r"^pmi$",
    "severe": r"severely[ _]affected",
}
META_KEYS = [k for k in OBS_COLS if k not in ("donor", "class", "subclass", "method")]
CLASSES = ["excitatory", "inhibitory", "astrocyte", "oligodendrocyte", "opc", "microglia", "vascular"]


# --------------------------------------------------------------------------- listing
def parse_s3_listing(text):
    """(objects [(key, size)], is_truncated, next_token) from one ListObjectsV2 XML page."""
    root = ET.fromstring(text)
    strip = lambda t: t.split("}", 1)[-1]  # noqa: E731
    items, trunc, token = [], False, None
    for el in root:
        tag = strip(el.tag)
        if tag == "Contents":
            d = {strip(c.tag): c.text for c in el}
            items.append((d.get("Key"), int(d.get("Size") or 0)))
        elif tag == "IsTruncated":
            trunc = (el.text or "").strip().lower() == "true"
        elif tag == "NextContinuationToken":
            token = el.text
    return items, trunc, token


def list_objects(source, prefix, sess=None):
    """All objects under prefix: an S3 bucket URL (ListObjectsV2) or a local mirror folder."""
    if not str(source).startswith("http"):
        base = os.path.join(source, prefix)
        out = []
        for dp, _, files in os.walk(base):
            for fn in files:
                p = os.path.join(dp, fn)
                out.append((os.path.relpath(p, source).replace(os.sep, "/"), os.path.getsize(p)))
        return sorted(out)
    import requests

    sess = sess or requests.Session()
    out, token = [], None
    for _ in range(1000):
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        r = sess.get(source.rstrip("/") + "/", params=params, timeout=120)
        r.raise_for_status()
        items, trunc, token = parse_s3_listing(r.text)
        out += items
        if not trunc or not token:
            break
    return out


def select_objects(objs, prefix):
    """Per-donor objects of the newest release; else the newest all-donor object."""
    donors = {}
    for key, size in objs:
        if "previous_objects" in key or not key.startswith(prefix):
            continue
        m = DONOR_RE.search(key)
        if m:
            d = m.group("donor")
            if d not in donors or m.group("date") > donors[d][2]:
                donors[d] = (key, size, m.group("date"))
    if donors:
        dates = sorted({v[2] for v in donors.values()})
        return {"mode": "donors", "release": dates[-1], "dates": dates, "items": [(d, k, s) for d, (k, s, _) in sorted(donors.items())]}
    full = []
    for key, size in objs:
        if "previous_objects" in key or not key.startswith(prefix):
            continue
        m = FULL_RE.match(key[len(prefix) :])
        if m:
            full.append((m.group("date"), key, size))
    if full:
        date, key, size = sorted(full)[-1]
        return {"mode": "full", "release": date, "items": [(None, key, size)]}
    return {"mode": "none", "items": []}


def download(source, key, size, dest, sess=None, tries=6):
    """Path of the object: the local mirror file, or a verified download to dest."""
    if not str(source).startswith("http"):
        return os.path.join(source, key)
    import requests

    sess = sess or requests.Session()
    url = source.rstrip("/") + "/" + key
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    for k in range(tries):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if size and have > size:
                os.remove(part)
                have = 0
            if not size or have < size:
                hdr = {"Range": f"bytes={have}-"} if have else {}
                with sess.get(url, stream=True, timeout=(30, 300), headers=hdr) as r:
                    if r.status_code == 200 and have:
                        have = 0  # server ignored the range: start again
                    elif r.status_code not in (200, 206):
                        r.raise_for_status()
                    with open(part, "ab" if have else "wb") as fh:
                        for chunk in r.iter_content(chunk_size=8 << 20):
                            if chunk:
                                fh.write(chunk)
            got = os.path.getsize(part)
            if size and got != size:
                raise IOError(f"size {got} != {size}")
            os.replace(part, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            LOG.warning("download %s (try %d): %s", key, k + 1, e)
            time.sleep(min(300, 15 * 2**k))
    raise IOError(f"download failed: {key}")


# --------------------------------------------------------------------------- h5ad reading
def _str(v):
    return v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v)


def _read_node(f, node):
    """An obs/var column or index as a 1-D numpy array (strings or numbers)."""
    import h5py

    try:
        try:
            from anndata.io import read_elem
        except ImportError:
            from anndata.experimental import read_elem
        v = read_elem(node)
        if isinstance(v, pd.Categorical):
            return np.asarray(v.astype(object))
        if isinstance(v, (pd.Series, pd.Index)):
            return np.asarray(v.values)
        return np.asarray(v)
    except Exception:  # noqa: BLE001  (older encodings)
        if isinstance(node, h5py.Group) and "codes" in node and "categories" in node:
            cats = np.array([_str(c) for c in node["categories"][...]], dtype=object)
            codes = node["codes"][...]
            out = np.full(len(codes), None, dtype=object)
            out[codes >= 0] = cats[codes[codes >= 0]]
            return out
        vals = node[...]
        if "categories" in node.attrs:
            cats = np.array([_str(c) for c in f[node.attrs["categories"]][...]], dtype=object)
            out = np.full(len(vals), None, dtype=object)
            out[vals >= 0] = cats[vals[vals >= 0]]
            return out
        if vals.dtype.kind in "SO":
            return np.array([_str(x) for x in vals], dtype=object)
        return vals


def _column_names(g):
    order = g.attrs.get("column-order", None)
    names = [_str(x) for x in order] if order is not None and len(order) else [k for k in g.keys() if k not in ("__categories",)]
    idx = _str(g.attrs.get("_index", "_index"))
    return [n for n in names if n != idx and n in g], idx


def obs_frame(f, want=None):
    """Selected obs columns ({key: regex}) as a DataFrame and the column names found."""
    want = want or OBS_COLS
    names, idx = _column_names(f["obs"])
    found, out = {}, {}
    for k, pat in want.items():
        c = next((n for n in names if re.search(pat, n, re.I)), None)
        if c is not None:
            found[k] = c
            out[k] = _read_node(f, f["obs"][c])
    n = len(next(iter(out.values()))) if out else f["obs"][idx].shape[0]
    return pd.DataFrame(out, index=pd.RangeIndex(n)), found


def _shape(node):
    import h5py

    if isinstance(node, h5py.Dataset):
        return node.shape
    return tuple(int(x) for x in node.attrs["shape"])


def _is_count_matrix(node, n_check=200000):
    import h5py

    if isinstance(node, h5py.Dataset):
        x = node[: min(200, node.shape[0])]
    else:
        d = node["data"]
        n = d.shape[0]
        if n == 0:
            return False
        mid = n // 2
        x = np.concatenate([d[: min(n, n_check)], d[mid : min(n, mid + n_check)]])
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[x != 0]
    return len(x) > 0 and bool(np.all(np.abs(x - np.round(x)) < 1e-6)) and x.min() >= 0 and x.max() >= 1


def counts_location(f):
    """Path of the raw UMI count matrix: layers (UMIs/counts first), raw/X, X."""
    cands = []
    if "layers" in f:
        keys = list(f["layers"].keys())
        pref = [k for k in keys if k.lower() in ("umis", "umi", "counts", "raw_counts", "raw")]
        cands += [f"layers/{k}" for k in pref + [k for k in keys if k not in pref]]
    if "raw" in f and "X" in f["raw"]:
        cands.append("raw/X")
    cands.append("X")
    for c in cands:
        try:
            if _is_count_matrix(f[c]):
                return c, cands
        except Exception as e:  # noqa: BLE001
            LOG.warning("count matrix candidate %s: %s", c, e)
    raise ValueError(f"no non-negative integer count matrix among {cands}")


def gene_names(f, loc):
    g = f["raw/var"] if loc.startswith("raw/") else f["var"]
    names, idx = _column_names(g)
    sym = next((n for n in names if re.fullmatch(r"gene_name|gene_names|gene_symbol|gene_symbols|feature_name|symbol|gene", n, re.I)), None)
    vals = _read_node(f, g[sym]) if sym else _read_node(f, g[idx])
    ens = next((n for n in names if re.search(r"ensembl|gene_id", n, re.I)), None)
    ensv = _read_node(f, g[ens]) if ens else None
    out = []
    for k, v in enumerate(vals):
        s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
        if not s and ensv is not None:
            s = str(ensv[k])
        out.append(s)
    return out, (sym or idx)


def _sum_by_group(node, Gc, n_cells, n_genes, target_nnz=4e7):
    """Gc (groups x cells, CSC) times the count matrix, read block by block -> dense groups x genes."""
    import h5py
    from scipy.sparse import csc_matrix, csr_matrix

    S = np.zeros((Gc.shape[0], n_genes))
    if isinstance(node, h5py.Dataset):
        step = max(100, int(target_nnz // max(n_genes, 1)))
        for s in range(0, n_cells, step):
            e = min(n_cells, s + step)
            S += Gc[:, s:e] @ np.asarray(node[s:e], dtype=np.float64)
        return S, "dense"
    enc = _str(node.attrs.get("encoding-type", node.attrs.get("h5sparse_format", "csr_matrix")))
    indptr = node["indptr"][:].astype(np.int64)
    data, ind = node["data"], node["indices"]
    if "csc" not in enc:
        step = max(500, int(target_nnz // max(indptr[-1] / max(n_cells, 1), 1)))
        for s in range(0, n_cells, step):
            e = min(n_cells, s + step)
            a, b = indptr[s], indptr[e]
            if b == a:
                continue
            blk = csr_matrix((np.asarray(data[a:b], dtype=np.float64), np.asarray(ind[a:b]), indptr[s : e + 1] - a), shape=(e - s, n_genes))
            S += (Gc[:, s:e] @ blk).toarray()
        return S, "csr"
    Gr = Gc.tocsr()
    step = max(50, int(target_nnz // max(indptr[-1] / max(n_genes, 1), 1)))
    for j in range(0, n_genes, step):
        k = min(n_genes, j + step)
        a, b = indptr[j], indptr[k]
        if b == a:
            continue
        blk = csc_matrix((np.asarray(data[a:b], dtype=np.float64), np.asarray(ind[a:b]), indptr[j : k + 1] - a), shape=(n_cells, k - j))
        S[:, j:k] += (Gr @ blk).toarray()
    return S, "csc"


def broad_class(cls, sub):
    """SEA-AD Class / Subclass -> the broad classes used for ROSMAP (None: left out)."""
    c = "" if cls is None else str(cls).lower()
    s = "" if sub is None else str(sub).lower()
    if "glutamat" in c:
        return "excitatory"
    if "gaba" in c:
        return "inhibitory"
    if re.search(r"astro", s):
        return "astrocyte"
    if re.search(r"(^|[^a-z])opc([^a-z]|$)|precursor", s):
        return "opc"
    if re.search(r"oligo", s):
        return "oligodendrocyte"
    if re.search(r"microglia", s):
        return "microglia"
    if re.search(r"endothel|vlmc|pericyte|(^|[^a-z])smc([^a-z]|$)|vascular", s):
        return "vascular"
    if "non-neuronal" in c or "non neuronal" in c:
        return None
    if re.search(r"(^|[^a-z])(it|et|np|ct)([^a-z]|$)|l6b|l2/3", s):
        return "excitatory"
    if re.search(r"lamp5|pax6|pvalb|sncg|sst|vip|chandelier", s):
        return "inhibitory"
    return None


def aggregate(path, donor_hint=None):
    """Pseudobulk sums of one h5ad file: {S (groups x genes), groups ['donor|class'], n_nuc, n_multi,
    genes, meta (donor-level DataFrame of raw metadata values), info}."""
    import h5py
    from scipy.sparse import csr_matrix

    with h5py.File(path, "r") as f:
        obs, found = obs_frame(f)
        n = len(obs)
        if "donor" in obs:
            donor = obs["donor"].astype(str).values
        elif donor_hint:
            donor = np.array([donor_hint] * n, dtype=object)
        else:
            raise ValueError("no donor column and no donor in the file name")
        cls = np.array(
            [
                broad_class(a, b)
                for a, b in zip(obs["class"] if "class" in obs else [None] * n, obs["subclass"] if "subclass" in obs else [None] * n)
            ],
            dtype=object,
        )
        multi = (
            obs["method"].astype(str).str.contains("multiome", case=False, na=False).values.astype(float)
            if "method" in obs
            else np.zeros(n)
        )
        keep = np.array([c is not None for c in cls])
        key = pd.Series(donor[keep]).astype(str) + "|" + pd.Series(cls[keep]).astype(str)
        codes, uniq = pd.factorize(key)
        G = csr_matrix((np.ones(keep.sum()), (codes, np.where(keep)[0])), shape=(len(uniq), n)).tocsc()
        loc, cands = counts_location(f)
        node = f[loc]
        shp = _shape(node)
        if shp[0] != n:
            raise ValueError(f"{loc} has {shp[0]} rows but obs has {n}")
        genes, gcol = gene_names(f, loc)
        S, layout = _sum_by_group(node, G, n, shp[1])
        n_nuc = np.asarray(G.sum(axis=1)).ravel()
        n_multi = np.asarray(G @ multi).ravel()
        mcols = [k for k in META_KEYS if k in obs]
        meta = (
            obs[mcols]
            .assign(donor=donor)
            .groupby("donor")
            .agg(lambda v: next((x for x in v if x is not None and str(x) not in ("nan", "None", "")), None))
        )
        sub_counts = {}
        if "subclass" in obs:
            sc = pd.Series(obs["subclass"].astype(str).values)
            for (c, s), k in pd.crosstab(pd.Series(cls).astype(str), sc).stack().items():
                if k:
                    sub_counts[f"{c}|{s}"] = int(k)
        info = {
            "n_nuclei": int(n),
            "n_kept": int(keep.sum()),
            "counts": loc,
            "count_candidates": cands,
            "layout": layout,
            "gene_column": gcol,
            "n_genes": int(shp[1]),
            "obs_columns": found,
            "class_by_subclass": sub_counts,
            "donor_column_matches_file": (None if not (donor_hint and "donor" in obs) else bool(np.all(donor == donor_hint))),
        }
    return {
        "S": S,
        "groups": np.array(uniq, dtype=str),
        "n_nuc": n_nuc,
        "n_multi": n_multi,
        "genes": np.array(genes, dtype=str),
        "meta": meta,
        "info": info,
    }


def save_aggregate(res, out_npz):
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    tmp = out_npz[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, S=res["S"], groups=res["groups"], n_nuc=res["n_nuc"], n_multi=res["n_multi"], genes=res["genes"])
    res["meta"].to_csv(out_npz[:-4] + "_meta.csv")
    with open(out_npz[:-4] + "_info.json", "w") as fh:
        json.dump(res["info"], fh, indent=1, default=str)
    os.replace(tmp, out_npz)


def load_region(pb_dir):
    """{class: donors x genes counts}, {class: nuclei per donor}, {class: multiome fraction}, donor meta."""
    parts, nuc, mul, metas = {}, {}, {}, []
    for p in sorted(glob.glob(os.path.join(pb_dir, "*.npz"))):
        if p.endswith(".tmp.npz"):
            continue
        z = np.load(p, allow_pickle=False)
        genes = z["genes"].astype(str)
        for g, row, nn, nm in zip(z["groups"].astype(str), z["S"], z["n_nuc"], z["n_multi"]):
            d, c = g.rsplit("|", 1)
            parts.setdefault(c, []).append(pd.Series(row, index=genes, name=d))
            nuc.setdefault(c, {})[d] = nuc.get(c, {}).get(d, 0) + float(nn)
            mul.setdefault(c, {})[d] = mul.get(c, {}).get(d, 0) + float(nm)
        mp = p[:-4] + "_meta.csv"
        if os.path.exists(mp):
            metas.append(pd.read_csv(mp, dtype=str).set_index("donor"))
    counts, nser, fmul = {}, {}, {}
    for c, rows in parts.items():
        X = pd.concat(rows, axis=1).T.fillna(0)
        X = X.groupby(level=0).sum()  # same donor split over files
        X = X.T.groupby(level=0).sum().T  # duplicated gene names
        X = X.loc[:, [g for g in X.columns if g and g.lower() not in ("nan", "none")]]
        counts[c] = X
        nser[c] = pd.Series(nuc[c]).reindex(X.index)
        fmul[c] = (pd.Series(mul[c]) / pd.Series(nuc[c]).clip(lower=1)).reindex(X.index)
    meta = pd.concat(metas) if metas else pd.DataFrame()
    if len(meta):
        meta = meta.groupby(level=0).first()
    return counts, nser, fmul, meta


# --------------------------------------------------------------------------- donor metadata
def read_sheet_table(path, key_pat=r"donor[ _]?id"):
    """The sheet table of a spreadsheet that has a donor-identifier column and the most data columns
    (a sheet of notes that merely mentions the donor ID is skipped)."""
    try:
        sheets = pd.read_excel(path, sheet_name=None, header=None)
    except Exception as e:  # noqa: BLE001
        LOG.warning("spreadsheet %s: %s", path, e)
        return None
    best = None
    for name, df in sheets.items():
        for h in range(min(15, len(df))):
            row = [str(x) for x in df.iloc[h].values]
            if any(re.search(key_pat, x, re.I) for x in row):
                tab = df.iloc[h + 1 :].copy()
                tab.columns = [str(x).strip() for x in df.iloc[h].values]
                tab = tab.loc[:, [c for c in tab.columns if c and c.lower() != "nan"]]
                dc = next(c for c in tab.columns if re.search(key_pat, c, re.I))
                tab = tab[tab[dc].notna()]
                tab[dc] = tab[dc].astype(str).str.strip()
                tab = tab.set_index(dc)
                if tab.shape[1] >= 1 and len(tab) >= 3 and (best is None or tab.shape[1] > best.shape[1]):
                    best = tab
                break
    return best


def cps_column(tab, region):
    """The pseudo-progression column of a region (else the global one)."""
    cols = [c for c in tab.columns if re.search(r"cps|pseudo", c, re.I)]
    toks = {"MTG": r"mtg|temporal", "DFC": r"dfc|pfc|a9|prefrontal|frontal"}[region]
    reg = [c for c in cols if re.search(toks, c, re.I) and not re.search(r"\bse\b|sd|lower|upper|ci", c, re.I)]
    glob_ = [c for c in cols if re.search(r"global|overall|whole", c, re.I)]
    return (reg or glob_ or cols or [None])[0]


def _one_row_per_donor(tab, region):
    """A sheet with several rows per donor (e.g. one per region): the rows of this region, else the first."""
    if tab is None or not tab.index.duplicated().any():
        return tab
    toks = {"MTG": r"mtg|temporal", "DFC": r"dfc|pfc|a9|prefrontal|frontal"}[region]
    regcol = next((c for c in tab.columns if re.search(r"region|area|structure|tissue", c, re.I)), None)
    if regcol is not None:
        sub = tab[tab[regcol].astype(str).str.contains(toks, case=False, regex=True, na=False)]
        if len(sub):
            tab = sub
    return tab[~tab.index.duplicated()]


def donor_table(obs_meta, sheet=None, cps=None, region="DFC"):
    """Donor metadata: the objects' obs values first, then the donor spreadsheet; CPS from its sheet."""
    t = obs_meta.copy() if obs_meta is not None else pd.DataFrame()
    src = {k: "objects" for k in t.columns}
    sheet, cps = _one_row_per_donor(sheet, region), _one_row_per_donor(cps, region)
    if sheet is not None and len(sheet):
        for k, pat in OBS_COLS.items():
            if k in ("donor", "class", "subclass", "method"):
                continue
            c = next((c for c in sheet.columns if re.search(pat, c, re.I)), None)
            if c is None:
                continue
            v = sheet[c].reindex(t.index) if len(t) else sheet[c]
            if k not in t.columns:
                t[k] = v
                src[k] = f"donor sheet ({c})"
            else:
                miss = t[k].isna()
                if miss.any():
                    t.loc[miss, k] = v[miss]
                    src[k] = src[k] + f" + donor sheet ({c})"
    if cps is not None and len(cps):
        c = cps_column(cps, region)
        if c:
            t["cps"] = pd.to_numeric(cps[c], errors="coerce").reindex(t.index)
            src["cps"] = f"CPS sheet ({c})"
    return t, src


def _roman(s):
    m = re.search(r"\b([0IVX]+|\d)\b", str(s).upper().replace("BRAAK", " ").replace("STAGE", " "))
    if not m:
        return np.nan
    v = m.group(1)
    if v.isdigit():
        return float(v)
    return float({"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}.get(v, np.nan))


def _num(v):
    m = re.search(r"-?\d+(\.\d+)?", str(v))
    return float(m.group(0)) if m else np.nan


def donor_traits(t):
    """Numeric traits (rows = donors). Codings: dementia 1/0; ADNC Not AD 0 .. High 3; Braak 0..6;
    CERAD Absent 0 .. Frequent 3; Thal 0..5; sex male 1."""
    out = pd.DataFrame(index=t.index)

    def lower(k):
        if k not in t:
            return pd.Series("", index=t.index)
        return t[k].map(lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x).strip().lower())

    cog = lower("cognitive")
    out["dementia"] = np.where(cog.str.contains("no dementia"), 0.0, np.where(cog.str.contains("dementia"), 1.0, np.nan))
    ad = lower("adnc")
    out["trait_adnc"] = [
        0.0 if "not" in a else 1.0 if "low" in a else 2.0 if "intermediate" in a else 3.0 if "high" in a else np.nan for a in ad
    ]
    out["trait_braak"] = [_roman(x) if x not in ("", "nan", "none") and "ref" not in x else np.nan for x in lower("braak")]
    ce = lower("cerad")
    out["trait_cerad"] = [
        (
            0.0
            if "absent" in a or a in ("none", "0")
            else 1.0 if "sparse" in a else 2.0 if "moderate" in a else 3.0 if "frequent" in a else np.nan
        )
        for a in ce
    ]
    out["trait_thal"] = [_num(x) if "thal" in x or x.strip().isdigit() else np.nan for x in lower("thal")]
    if "cps" in t:
        out["trait_cps"] = pd.to_numeric(t["cps"], errors="coerce").values
    out["age"] = [_num(x) for x in lower("age")]
    sx = lower("sex")
    out["sex"] = np.where(sx.str.startswith("m"), 1.0, np.where(sx.str.startswith("f"), 0.0, np.nan))
    out["pmi"] = [_num(x) for x in lower("pmi")]
    sv = lower("severe")
    out["severe"] = np.where(
        sv.isin(["y", "yes", "true", "1", "1.0"]), 1.0, np.where(sv.isin(["n", "no", "false", "0", "0.0"]), 0.0, np.nan)
    )
    return out


__all__ = [
    "S3",
    "REGIONS",
    "parse_s3_listing",
    "list_objects",
    "select_objects",
    "download",
    "aggregate",
    "save_aggregate",
    "load_region",
    "read_sheet_table",
    "donor_table",
    "donor_traits",
    "broad_class",
    "CLASSES",
]

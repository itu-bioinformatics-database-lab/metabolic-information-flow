"""Cohort loading and sample pairing.

Cancer cohorts (datasets/): the n-th row of geneData_<ds>.csv and of
metabData_<ds>.csv belong to the same patient (row-order pairing).

Neurodegenerative cohorts (processed_by_cohort/): ROSMAP -> AD1 and MCI,
MayoRNASeq -> AD2. Transcriptome and metabolome are paired by sample id;
diagnosis labels are resolved from the cohort metadata files.
"""

import glob
import os
import re

import numpy as np
import pandas as pd

from .utils import LOG, is_healthy_label, label_col

CANCER = ["breast", "ccRCC3", "ccRCC4", "coad", "pdac", "prostat"]
NEURO = {"AD1": ("ROSMAP", "AD"), "MCI": ("ROSMAP", "MCI"), "AD2": ("MayoRNASeq", "AD")}

DIAG_COL_PRIORITY = [
    "cogdx",
    "dcfdx_lv",
    "dcfdx",
    "diagnosis",
    "dx",
    "clinical_diagnosis",
    "diagnosis_group",
    "final_diagnosis",
    "neuropath_diagnosis",
    "ad_status",
    "adstatus",
    "case_control",
    "disease_status",
    "condition",
    "group",
    "phenotype",
    "status",
    "disease",
    "class",
    "factors",
]
COGDX_CODES = {1: "control", 2: "MCI", 3: "MCI_other", 4: "AD", 5: "AD_other", 6: "other"}


class Cohort:
    def __init__(self, key, regime, T, M, healthy, source, notes):
        self.key = key
        self.regime = regime
        self.T = T  # samples x raw gene features (numeric)
        self.M = M  # samples x raw metabolite features (numeric)
        self.healthy = np.asarray(healthy, dtype=bool)
        self.source = source
        self.notes = notes

    @property
    def n_sick(self):
        return int((~self.healthy).sum())

    @property
    def n_ctrl(self):
        return int(self.healthy.sum())


def _numeric(df):
    out = df.apply(pd.to_numeric, errors="coerce")
    keep = out.notna().any(axis=0)
    return out.loc[:, keep]


def clean_missing(df, max_missing, how):
    """Drop features with > max_missing NaN, impute the rest (median for
    transcripts, feature minimum for metabolites = left-censoring)."""
    frac = df.isna().mean(axis=0)
    kept = df.loc[:, frac <= max_missing]
    n_drop = df.shape[1] - kept.shape[1]
    n_imp = int(kept.isna().sum().sum())
    if n_imp:
        fill = kept.median(axis=0) if how == "median" else kept.min(axis=0)
        kept = kept.fillna(fill)
    return kept, n_drop, n_imp


def load_cancer(ds, trans_dir, metab_dir, cfg):
    tp = os.path.join(trans_dir, f"geneData_{ds}.csv")
    mp = os.path.join(metab_dir, f"metabData_{ds}.csv")
    t = pd.read_csv(tp, low_memory=False)
    m = pd.read_csv(mp, low_memory=False)
    tl, ml = label_col(t), label_col(m)
    if tl is None or ml is None:
        raise ValueError(f"{ds}: label column not found")
    notes = {"transcriptome_file": tp, "metabolome_file": mp, "rows_transcriptome": len(t), "rows_metabolome": len(m)}
    n = min(len(t), len(m))
    if len(t) != len(m):
        LOG.warning("%s: row counts differ (T=%d, M=%d); pairing first %d rows", ds, len(t), len(m), n)
    ht = t[tl].iloc[:n].apply(is_healthy_label).values
    hm = m[ml].iloc[:n].apply(is_healthy_label).values
    agree = ht == hm
    notes["label_disagreements"] = int((~agree).sum())
    if (~agree).any():
        LOG.warning("%s: %d rows whose labels disagree between T and M were dropped", ds, (~agree).sum())
    idx = np.where(agree)[0]
    T = _numeric(t.drop(columns=[tl]).iloc[idx].reset_index(drop=True))
    M = _numeric(m.drop(columns=[ml]).iloc[idx].reset_index(drop=True))
    sid = [f"{ds}_{i:04d}" for i in idx]
    T.index, M.index = sid, sid
    T, d1, i1 = clean_missing(T, cfg["max_missing_fraction"], "median")
    M, d2, i2 = clean_missing(M, cfg["max_missing_fraction"], "min")
    notes.update({"T_dropped_missing": d1, "T_imputed": i1, "M_dropped_missing": d2, "M_imputed": i2})
    healthy = ht[idx]
    LOG.info(
        "%s: %d paired samples (%d disease, %d control); %d genes, %d metabolites",
        ds,
        len(idx),
        (~healthy).sum(),
        healthy.sum(),
        T.shape[1],
        M.shape[1],
    )
    return Cohort(ds, "Cancer", T, M, healthy, "datasets (row-order pairing)", notes)


# ---------------------------------------------------------------------------
# Neurodegenerative cohorts
# ---------------------------------------------------------------------------
def _read_indexed(path):
    df = pd.read_csv(path, low_memory=False)
    first = df.columns[0]
    df[first] = df[first].astype(str).str.strip()
    df = df.set_index(first)
    df.index.name = "sample_id"
    return df


def read_metadata(folder):
    frames = []
    for p in sorted(glob.glob(os.path.join(folder, "*_metadata.csv"))):
        try:
            frames.append(_read_indexed(p))
        except Exception as e:  # noqa: BLE001
            LOG.warning("Could not read %s: %s", p, e)
    if not frames:
        return pd.DataFrame()
    allm = pd.concat(frames, axis=0, sort=False)
    allm = allm.groupby(level=0).first()
    return allm


def merge_clinical(meta, paths, ref_ids, study):
    """Merge external clinical tables (e.g. AMP-AD ROSMAP_clinical.csv, Mayo
    individual metadata) into the metadata, reconciling id formats."""
    ref = set(ref_ids)
    for p in paths or []:
        if not p or not os.path.exists(p):
            continue
        try:
            c = pd.read_csv(p, low_memory=False, dtype=str)
        except Exception as e:  # noqa: BLE001
            LOG.warning("Could not read clinical file %s: %s", p, e)
            continue
        best, best_hits = None, 0
        for col in c.columns:
            vals = c[col].astype(str).str.strip()
            for f in (lambda x: x, lambda x: "Mayo" + x, lambda x: x.replace("Mayo", ""), lambda x: "R" + x if x.isdigit() else x):
                hits = len(set(vals.map(f)) & ref)
                if hits > best_hits:
                    best, best_hits = (col, f), hits
        if not best or best_hits < 10:
            LOG.warning("Clinical file %s: no id column matches %s sample ids", p, study)
            continue
        col, f = best
        c = c.assign(_id=c[col].astype(str).str.strip().map(f)).drop_duplicates("_id").set_index("_id")
        c.index.name = "sample_id"
        c = c.add_prefix("clin_") if any(x in meta.columns for x in c.columns) else c
        LOG.info("Merged clinical file %s for %s via column %s (%d ids matched)", p, study, col, best_hits)
        meta = c if meta.empty else meta.join(c, how="outer")
    return meta


def _norm_value(v):
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def classify_string(s):
    if s is None or s == "" or s == "nan":
        return None
    if s in {
        "control",
        "controls",
        "ctrl",
        "nci",
        "normal",
        "healthy",
        "cn",
        "nc",
        "hc",
        "no cognitive impairment",
        "cognitively normal",
        "non-ad",
        "noad",
        "no ad",
        "0",
    }:
        return "control"
    if s.startswith("control") or s.startswith("normal") or s.startswith("cognitively normal"):
        return "control"
    if s.endswith("+") or "+" in s:
        if "mci" in s:
            return "MCI_other"
        if re.match(r"^ad\b", s) or s.startswith("alzheimer"):
            return "AD_other"
        return "other"
    if "mci" in s or "mild cognitive" in s:
        return "MCI"
    if s in {
        "ad",
        "alzheimer",
        "alzheimers",
        "alzheimer disease",
        "alzheimer's disease",
        "alzheimers disease",
        "ad dementia",
        "probable ad",
        "definite ad",
        "possible ad",
    }:
        return "AD"
    if s.startswith("alzheimer") or re.match(r"^ad\b", s):
        return "AD"
    return "other"


def classify_column(series, colname):
    """Map a metadata column to control/MCI/AD/other labels."""
    vals = series.dropna()
    if vals.empty:
        return None, "empty"
    is_code = any(k in colname.lower() for k in ("cogdx", "dcfdx"))
    num = pd.to_numeric(vals, errors="coerce")
    if is_code and num.notna().mean() > 0.9:
        lab = series.map(lambda v: COGDX_CODES.get(int(float(v))) if pd.notna(v) and str(v).replace(".", "", 1).isdigit() else None)
        return lab, "cogdx_codes(1=NCI,2=MCI,4=AD)"
    lab = series.map(lambda v: classify_string(_norm_value(v)))
    return lab, "string_rules"


def resolve_neuro_labels(meta, study, cfg):
    """Return (labels Series indexed by sample id, report dict)."""
    report = {"study": study, "metadata_columns": list(meta.columns), "candidates": []}
    ovr = (cfg.get("neuro_label_override") or {}).get(study)
    if ovr:
        col = ovr["column"]
        mp = {str(k): v for k, v in ovr["map"].items()}
        lab = meta[col].map(lambda v: mp.get(str(v).strip()) if pd.notna(v) else None)
        report.update({"chosen_column": col, "rule": "config override", "counts": lab.value_counts().to_dict()})
        return lab, report
    cols = list(meta.columns)
    lower = {c.lower(): c for c in cols}
    ordered = [lower[c] for c in DIAG_COL_PRIORITY if c in lower]
    ordered += [c for c in cols if c not in ordered and re.search(r"diag|dx|cogn|status|group|condition", c, re.I)]
    for c in ordered:
        lab, rule = classify_column(meta[c], c)
        if lab is None:
            continue
        counts = lab.value_counts().to_dict()
        report["candidates"].append(
            {"column": c, "rule": rule, "counts": counts, "raw_values": meta[c].astype(str).value_counts().head(15).to_dict()}
        )
        if counts.get("control", 0) >= 10 and (counts.get("AD", 0) >= 10 or counts.get("MCI", 0) >= 10):
            report.update({"chosen_column": c, "rule": rule, "counts": counts})
            return lab, report
    report["chosen_column"] = None
    return None, report


def load_neuro(key, root, cfg):
    study, disease = NEURO[key]
    folder = os.path.join(root, study)
    tp = os.path.join(folder, "transcriptomics_processed.csv")
    mp = os.path.join(folder, "metabolomics_processed.csv")
    T = _numeric(_read_indexed(tp))
    M = _numeric(_read_indexed(mp))
    notes = {
        "transcriptome_file": tp,
        "metabolome_file": mp,
        "T_duplicate_ids": int(T.index.duplicated().sum()),
        "M_duplicate_ids": int(M.index.duplicated().sum()),
    }
    if notes["T_duplicate_ids"]:
        T = T.groupby(level=0).mean()
    if notes["M_duplicate_ids"]:
        M = M.groupby(level=0).mean()
    meta = read_metadata(folder)
    clin = (cfg.get("neuro_clinical_files") or {}).get(study, [])
    if isinstance(clin, str):
        clin = [clin]
    if clin:
        meta = merge_clinical(meta, clin, list(T.index) + list(M.index), study)
    labels, rep = resolve_neuro_labels(meta, study, cfg)
    notes["label_resolution"] = rep
    if labels is None:
        raise RuntimeError(
            f"{key}: diagnosis labels could not be resolved from {folder}/*_metadata.csv "
            f"(columns: {list(meta.columns)}). See label_resolution in the report."
        )
    common = sorted(set(T.index) & set(M.index) & set(labels.dropna().index))
    lab = labels.reindex(common)
    keep = [s for s in common if lab[s] in ("control", disease)]
    notes["paired_ids_total"] = len(common)
    notes["paired_label_counts"] = lab.value_counts().to_dict()
    T, M = T.loc[keep], M.loc[keep]
    T, d1, i1 = clean_missing(T, cfg["max_missing_fraction"], "median")
    M, d2, i2 = clean_missing(M, cfg["max_missing_fraction"], "min")
    notes.update({"T_dropped_missing": d1, "T_imputed": i1, "M_dropped_missing": d2, "M_imputed": i2})
    healthy = np.array([lab[s] == "control" for s in keep])
    LOG.info(
        "%s (%s): %d paired samples (%d %s, %d control); %d transcripts, %d metabolites; label column=%s",
        key,
        study,
        len(keep),
        (~healthy).sum(),
        disease,
        healthy.sum(),
        T.shape[1],
        M.shape[1],
        rep.get("chosen_column"),
    )
    return Cohort(key, "Neuro", T, M, healthy, f"processed_by_cohort/{study} (id pairing)", notes)


def load_all(cfg):
    cohorts, errors = {}, {}
    for ds in CANCER:
        try:
            cohorts[ds] = load_cancer(ds, cfg["trans_dir"], cfg["metab_dir"], cfg)
        except Exception as e:  # noqa: BLE001
            LOG.exception("Failed to load %s", ds)
            errors[ds] = repr(e)
    for key in ("AD1", "AD2", "MCI"):
        try:
            cohorts[key] = load_neuro(key, cfg["processed_root"], cfg)
        except Exception as e:  # noqa: BLE001
            LOG.exception("Failed to load %s", key)
            errors[key] = repr(e)
    return cohorts, errors

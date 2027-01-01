"""Shared helpers: logging, configuration, multiple testing, I/O."""

import json
import logging
import os
import sys
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

LOG = logging.getLogger("infoflow")


def setup_logging(log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOG.addHandler(fh)
    LOG.addHandler(sh)
    return LOG


@contextmanager
def timed(label):
    t0 = time.time()
    LOG.info("START %s", label)
    try:
        yield
    finally:
        LOG.info("END   %s (%.1f s)", label, time.time() - t0)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    defaults = {
        "seed": 20261209,
        "entropy_bins": 20,
        "mi_quantile_bins": 5,
        "top_variance_quantile": 0.95,
        "alpha": 0.05,
        "n_perm_sample_labels": 10000,
        "n_perm_gene_labels": 200,
        "n_perm_mi": 1000,
        "n_perm_mi_resampling": 200,
        "n_rewired_networks": 100,
        "rewire_swaps_per_edge": 10,
        "n_resamples": 100,
        "n_bootstrap": 2000,
        "min_group_n_for_mi": 15,
        "max_missing_fraction": 0.20,
        "linear_scale_p999_threshold": 50.0,
        "use_original_mapping_cache": True,
        "threads": 8,
        "neuro_label_override": {},
    }
    for k, v in defaults.items():
        cfg.setdefault(k, v)
    return cfg


def bh_adjust(pvals):
    """Benjamini-Hochberg adjusted p-values; NaNs are passed through."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(1, m + 1))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def write_csv(df, path, index=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=index)
    return path


def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        if isinstance(o, set):
            return sorted(o)
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=conv, ensure_ascii=False)
    return path


def label_col(df):
    """Find the disease/control label column."""
    for col in df.columns:
        if str(col).lower() in ["factors", "group", "class", "disease", "phenotype", "status"]:
            return col
    return None


def is_healthy_label(val):
    """True for control/normal/healthy labels."""
    s = str(val).strip().lower()
    return s in ["control", "healthy", "normal"] or val == 1 or val == "1"


REGIME = {
    "breast": "Cancer",
    "ccRCC3": "Cancer",
    "ccRCC4": "Cancer",
    "coad": "Cancer",
    "pdac": "Cancer",
    "prostat": "Cancer",
    "AD1": "Neuro",
    "AD2": "Neuro",
    "MCI": "Neuro",
}
DISPLAY = {
    "breast": "Breast",
    "ccRCC3": "ccRCC3",
    "ccRCC4": "ccRCC4",
    "coad": "COAD",
    "pdac": "PDAC",
    "prostat": "Prostate",
    "AD1": "AD1",
    "AD2": "AD2",
    "MCI": "MCI",
}
COHORT_ORDER = ["breast", "ccRCC3", "ccRCC4", "coad", "pdac", "prostat", "AD1", "AD2", "MCI"]

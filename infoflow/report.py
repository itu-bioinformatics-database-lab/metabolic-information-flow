"""Markdown helpers, environment record, checksums and the results archive."""

import hashlib
import os
import platform
import zipfile

import numpy as np


def md_table(df, max_rows=60, floatfmt="{:.4g}"):
    if df is None or len(df) == 0:
        return "_(empty)_\n"
    d = df.head(max_rows)

    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v).replace("|", "/")

    cols = list(d.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    extra = f"\n_({len(df) - max_rows} more rows in the CSV)_\n" if len(df) > max_rows else ""
    return "\n".join(lines) + "\n" + extra


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def environment_info():
    import importlib

    info = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "networkx", "matplotlib", "rapidfuzz", "statsmodels"):
        try:
            info[mod] = importlib.import_module(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = "n/a"
    return info


def zip_results(results_dir, zip_path, exclude_dirs=("work",), max_file_mb=60):
    n = 0
    skipped = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(results_dir):
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            for fn in files:
                p = os.path.join(root, fn)
                if os.path.abspath(p) == os.path.abspath(zip_path):
                    continue
                if os.path.getsize(p) > max_file_mb * 1e6:
                    skipped.append(p)
                    continue
                z.write(p, os.path.relpath(p, os.path.dirname(results_dir)))
                n += 1
    return n, skipped

"""Synthetic TCGA-like and AMP-AD-like inputs for testing run_replication.py.

Run tests/make_fixture.py <folder> first, then
    python tests/make_replication_fixture.py <folder>
"""

import json
import os
import sys

import numpy as np
import pandas as pd

root = sys.argv[1]
rng = np.random.default_rng(7)
res = os.path.join(root, "resources")

# extra (non-Recon3D) genes for the stromal and immune signatures
hg = pd.read_csv(os.path.join(res, "hgnc_complete_set.txt"), sep="\t", dtype=str)
n_base = len(hg)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from infoflow.composition import BRAIN_MARKERS  # noqa: E402

brain = [g for v in BRAIN_MARKERS.values() for g in v]
extra = [f"STR{j}" for j in range(60)] + [f"IMM{j}" for j in range(60)] + brain
rows = [
    {
        "hgnc_id": f"HGNC:{n_base + j}",
        "symbol": s,
        "alias_symbol": "",
        "prev_symbol": "",
        "entrez_id": str(90000 + j),
        "ensembl_gene_id": f"ENSG{200000 + j:011d}",
        "uniprot_ids": "",
    }
    for j, s in enumerate(extra)
]
pd.concat([hg, pd.DataFrame(rows)]).to_csv(os.path.join(res, "hgnc_complete_set.txt"), sep="\t", index=False)
json.dump({"stromal": extra[:60], "immune": extra[60:120], "source": "fixture"}, open(os.path.join(root, "estimate_gene_sets.json"), "w"))

base_sym = hg["symbol"].tolist()
base_ens = hg["ensembl_gene_id"].tolist()
all_sym = base_sym + extra
all_ens = base_ens + [r["ensembl_gene_id"] for r in rows]
is_str = np.array([s.startswith("STR") for s in all_sym])
is_imm = np.array([s.startswith("IMM") for s in all_sym])
is_neu = np.isin(all_sym, BRAIN_MARKERS["neuron"])
G = len(all_sym)
loadings = rng.normal(0, 0.6, G)


def simulate(disease, admix, scale=1.0):
    n = len(disease)
    latent = rng.normal(size=n) + 1.2 * disease * scale
    X = rng.normal(5, 1.4, (n, G)) + np.outer(latent, loadings)
    X[:, is_str] += 2.0 * admix[:, None]
    X[:, is_imm] += 1.5 * admix[:, None]
    X[:, is_neu] -= 0.8 * disease[:, None] * (scale < 1)
    return np.clip(X, 0, None)


# ---------------- TCGA-like projects (log2 TPM + 1, gene symbols) ----------------
for p, n_t, n_n, n_pair in (("TCGA-AAA", 60, 24, 20), ("TCGA-BBB", 50, 20, 18), ("TCGA-CCC", 40, 30, 25)):
    d = os.path.join(root, "tcga", p)
    os.makedirs(d, exist_ok=True)
    healthy = np.array([False] * n_t + [True] * n_n)
    cases_t = [f"{p}-T{i:03d}" for i in range(n_t)]
    cases_n = cases_t[:n_pair] + [f"{p}-N{i:03d}" for i in range(n_n - n_pair)]
    case = np.array(cases_t + cases_n)
    sid = [f"{c}-01A" for c in cases_t] + [f"{c}-11A" for c in cases_n]
    admix = np.where(healthy, rng.normal(0.8, 0.3, len(case)), rng.normal(0.0, 0.5, len(case)))
    X = simulate(~healthy, admix)
    df = pd.DataFrame(X.round(4), index=pd.Index(sid, name="sample_id"), columns=all_sym)
    df.to_csv(os.path.join(d, "expression_log2tpm.csv.gz"), compression="gzip")
    pd.DataFrame(
        {"sample_id": sid, "case_id": case, "sample_type": np.where(healthy, "Solid Tissue Normal", "Primary Tumor"), "healthy": healthy}
    ).to_csv(os.path.join(d, "samples.csv"), index=False)

# ---------------- AMP-AD-like harmonized counts and metadata ----------------
amp = os.path.join(root, "ampad")


def write_counts(path, specimens, X):
    counts = np.round(2**X * 3).astype(int)
    df = pd.DataFrame(counts.T, columns=specimens)
    df.insert(0, "feature", [f"{e}.{k % 9 + 1}" for k, e in enumerate(all_ens)])
    star = pd.DataFrame([["N_unmapped"] + [1000] * len(specimens), ["N_multimapping"] + [500] * len(specimens)], columns=df.columns)
    pd.concat([star, df]).to_csv(path, sep="\t", index=False)


# ROSMAP: 20 individuals overlap the paired discovery set and must be excluded
os.makedirs(os.path.join(amp, "rosmap_meta"), exist_ok=True)
ind = [f"R{1000000 + i}" for i in range(20)] + [f"R{3000000 + i}" for i in range(110)]
cog = rng.choice([1, 2, 4, 3], len(ind), p=[0.4, 0.25, 0.3, 0.05])
pd.DataFrame({"individualID": ind, "projid": range(len(ind)), "cogdx": cog}).to_csv(
    os.path.join(amp, "rosmap_meta", "ROSMAP_clinical.csv"), index=False
)
spec, sind, tis = [], [], []
for t in ("dorsolateral prefrontal cortex", "posterior cingulate cortex"):
    for i, r in enumerate(ind):
        spec.append(f"{i}_{t[:4]}_{rng.integers(100000, 999999)}")
        sind.append(r)
        tis.append(t)
pd.DataFrame({"individualID": sind, "specimenID": spec, "tissue": tis, "assay": "rnaSeq"}).to_csv(
    os.path.join(amp, "rosmap_meta", "ROSMAP_biospecimen_metadata.csv"), index=False
)
dis = np.isin(cog[np.arange(len(spec)) % len(ind)], [2, 4]).astype(float)
X = simulate(dis, rng.normal(0, 0.3, len(spec)), scale=0.25)
half = len(spec) // 2
write_counts(os.path.join(amp, "ROSMAP_batch1_gene_all_counts_matrix_clean.txt"), spec[:half], X[:half])
write_counts(os.path.join(amp, "ROSMAP_batch2_gene_all_counts_matrix_clean.txt"), spec[half:], X[half:])

# Mayo
os.makedirs(os.path.join(amp, "mayo_meta"), exist_ok=True)
mind = [str(2000 + i) for i in range(10)] + [str(5000 + i) for i in range(70)]
dx = rng.choice(["Alzheimer Disease", "control", "progressive supranuclear palsy"], len(mind), p=[0.45, 0.4, 0.15])
pd.DataFrame({"individualID": mind, "diagnosis": dx}).to_csv(
    os.path.join(amp, "mayo_meta", "MayoRNAseq_individual_metadata.csv"), index=False
)
spec, sind, tis = [], [], []
for t, code in (("temporal cortex", "TCX"), ("cerebellum", "CER")):
    for m in mind:
        spec.append(f"{m}_{code}")
        sind.append(m)
        tis.append(t)
pd.DataFrame({"individualID": sind, "specimenID": spec, "tissue": tis}).to_csv(
    os.path.join(amp, "mayo_meta", "MayoRNAseq_biospecimen_metadata.csv"), index=False
)
dis = np.array([d == "Alzheimer Disease" for d in dx] * 2, float)
write_counts(os.path.join(amp, "Mayo_gene_all_counts_matrix_clean.txt"), spec, simulate(dis, rng.normal(0, 0.3, len(spec)), scale=0.3))

# MSBB
os.makedirs(os.path.join(amp, "msbb_meta"), exist_ok=True)
sind_ = [f"AMPAD_MSSM_{i:07d}" for i in range(90)]
ad = rng.random(90) < 0.5
cdr = np.where(ad, rng.choice([1, 2, 3], 90), rng.choice([0, 0.5], 90))
braak = np.where(ad, rng.choice([4, 5, 6], 90), rng.choice([0, 1, 2, 3], 90))
cerad = np.where(ad, rng.choice([2, 3], 90), 1)
pd.DataFrame({"individualID": sind_, "CDR": cdr, "bbscore": braak, "CERAD": cerad}).to_csv(
    os.path.join(amp, "msbb_meta", "MSBB_individual_metadata.csv"), index=False
)
spec, sind, tis = [], [], []
for t in ("frontal pole", "superior temporal gyrus"):
    for i, m in enumerate(sind_):
        spec.append(f"BM_{t[:2]}_{i}")
        sind.append(m)
        tis.append(t)
pd.DataFrame({"individualID": sind, "specimenID": spec, "tissue": tis}).to_csv(
    os.path.join(amp, "msbb_meta", "MSBB_biospecimen_metadata.csv"), index=False
)
write_counts(
    os.path.join(amp, "MSBB_gene_all_counts_matrix_clean.txt"),
    spec,
    simulate(np.array(list(ad) * 2, float), rng.normal(0, 0.3, len(spec)), scale=0.3),
)

# ---------------- processed_by_cohort: individuals without a metabolome, other layers and cohorts ----------------
pb = os.path.join(root, "processed_by_cohort")
markers = brain + extra[:10]


def add_rows(study, ids, labels, label_col, layer="transcriptomics"):
    d = os.path.join(pb, study)
    os.makedirs(d, exist_ok=True)
    tp, mp = os.path.join(d, f"{layer}_processed.csv"), os.path.join(d, f"{layer}_metadata.csv")
    base_cols = (
        list(pd.read_csv(os.path.join(pb, "ROSMAP", "transcriptomics_processed.csv"), nrows=1).columns[1:])
        if study in ("ROSMAP", "MayoRNASeq")
        else base_sym
    )
    old = pd.read_csv(tp) if os.path.exists(tp) else None
    cols = [c for c in (list(old.columns[1:]) if old is not None else base_cols) if c not in markers] + markers
    n = len(ids)
    dis = np.array([lab not in ("control", "Control", 1) for lab in labels], float)
    latent = rng.normal(size=n) + 0.5 * dis
    X = rng.normal(4, 1.2, (n, len(cols))) + np.outer(latent, rng.normal(0, 0.3, len(cols)))
    X[:, [cols.index(g) for g in BRAIN_MARKERS["neuron"]]] -= 0.6 * dis[:, None]
    new = pd.DataFrame(np.round(2**X, 3), columns=cols)
    new.insert(0, "sample_id", ids)
    if old is not None:
        miss = [g for g in markers if g not in old.columns]
        if miss:
            fill = pd.DataFrame(np.round(2 ** rng.normal(4, 1.2, (len(old), len(miss))), 3), columns=miss, index=old.index)
            old = pd.concat([old, fill], axis=1)
        new = pd.concat([old[["sample_id"] + cols], new])
    new.to_csv(tp, index=False)
    oldm = pd.read_csv(mp) if os.path.exists(mp) else None
    md = pd.DataFrame({"index": ids, label_col: labels})
    (pd.concat([oldm, md]) if oldm is not None else md).to_csv(mp, index=False)


ids = [f"R{4000000 + i}" for i in range(100)]
cg = list(rng.choice([1, 2, 4], 100, p=[0.4, 0.3, 0.3]))
add_rows("ROSMAP", ids, cg, "cogdx")
add_rows("ROSMAP", ids[:80], cg[:80], "cogdx", layer="proteomics")
add_rows("MayoRNASeq", [f"Mayo{7000 + i}" for i in range(60)], list(rng.choice(["AD", "Control"], 60)), "diagnosis")
add_rows("FreshMicro", [f"FM{i}" for i in range(80)], ["AD"] * 38 + ["Control"] * 42, "diagnosis")
add_rows("MCSA", [f"MC{i}" for i in range(90)], ["MCI"] * 30 + ["Control"] * 60, "diagnosis")
add_rows("ACOM", [f"AC{i}" for i in range(20)], ["AD"] * 10 + ["Control"] * 10, "diagnosis")
print("replication fixture written to", root)

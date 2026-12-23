"""Synthetic inputs for testing run_extension.py.

Run tests/make_fixture.py <folder> and tests/make_replication_fixture.py <folder> first, then
    python tests/make_extension_fixture.py <folder>

Writes: tumour-only TCGA-like projects with survival records, GEO-like files for the five
GEO studies, single-nucleus pseudobulk files and a cell annotation table, and adds
neuropathology traits to the ROSMAP and MSBB clinical tables.
"""

import glob
import gzip
import io
import os
import sys
import tarfile

import numpy as np
import pandas as pd

root = sys.argv[1]
rng = np.random.default_rng(11)
hg = pd.read_csv(os.path.join(root, "resources", "hgnc_complete_set.txt"), sep="\t", dtype=str)
sym = hg["symbol"].tolist()
ens = hg["ensembl_gene_id"].tolist()
G = len(sym)
load = rng.normal(0, 0.6, G)


def simulate(n, disease, scale=1.0, mean=5.0):
    latent = rng.normal(size=n) + 1.0 * disease * scale
    X = rng.normal(mean, 1.3, (n, G)) + np.outer(latent, load)
    return np.clip(X, 0, None), latent


# ---------------- pan-cancer TCGA-like projects: primary tumours with survival ----------------
cdr = []
for p, n in (("TCGA-PA1", 120), ("TCGA-PA2", 100), ("TCGA-PA3", 90), ("TCGA-PA4", 110)):
    d = os.path.join(root, "tcga_pan", p)
    os.makedirs(d, exist_ok=True)
    X, latent = simulate(n, np.zeros(n))
    case = [f"{p}-{i:04d}" for i in range(n)]
    sid = [f"{c}-01A" for c in case]
    pd.DataFrame(X.round(4), index=pd.Index(sid, name="sample_id"), columns=sym).to_csv(
        os.path.join(d, "expression_log2tpm.csv.gz"), compression="gzip"
    )
    pd.DataFrame({"sample_id": sid, "case_id": case, "sample_type": "Primary Tumor", "healthy": False}).to_csv(
        os.path.join(d, "samples.csv"), index=False
    )
    haz = np.exp(0.5 * latent)
    t_ev = rng.exponential(1500 / haz)
    t_c = rng.uniform(200, 3000, n)
    t_pf = rng.exponential(900 / haz)
    for i in range(n):
        cdr.append(
            {
                "bcr_patient_barcode": case[i],
                "type": p[5:],
                "age_at_initial_pathologic_diagnosis": int(rng.integers(35, 85)),
                "gender": rng.choice(["MALE", "FEMALE"]),
                "ajcc_pathologic_tumor_stage": rng.choice(["Stage I", "Stage IIA", "Stage III", "Stage IV"]),
                "OS": int(t_ev[i] < t_c[i]),
                "OS.time": round(min(t_ev[i], t_c[i])),
                "PFI": int(t_pf[i] < t_c[i]),
                "PFI.time": round(min(t_pf[i], t_c[i])),
            }
        )
pd.DataFrame(cdr).to_csv(os.path.join(root, "tcga_cdr.csv"), index=False)

# ---------------- GEO-like studies ----------------
geo = os.path.join(root, "geo")


def series_matrix(path, gsm, titles, chars, table=None):
    L = [
        '!Series_title\t"fixture"',
        "!Sample_title\t" + "\t".join(f'"{t}"' for t in titles),
        "!Sample_geo_accession\t" + "\t".join(f'"{g}"' for g in gsm),
    ]
    for tag, vals in chars.items():
        L.append("!Sample_characteristics_ch1\t" + "\t".join(f'"{tag}: {v}"' for v in vals))
    L.append("!series_matrix_table_begin")
    if table is not None:
        L.append('"ID_REF"\t' + "\t".join(f'"{g}"' for g in gsm))
        for pid, row in zip(table.index, table.values):
            L.append(f'"{pid}"\t' + "\t".join(f"{v:.4f}" for v in row))
    else:
        L.append('"ID_REF"\t' + "\t".join(f'"{g}"' for g in gsm))
    L.append("!series_matrix_table_end")
    with gzip.open(path, "wt") as f:
        f.write("\n".join(L) + "\n")


def annot(path, probes, genes):
    L = ["^Annotation", "!platform_table_begin", "ID\tIDENTIFIER\tGene symbol\tGene ID"]
    L += [f"{p}\t{g}\t{g}\t{k}" for k, (p, g) in enumerate(zip(probes, genes))]
    L.append("!platform_table_end")
    with gzip.open(path, "wt") as f:
        f.write("\n".join(L) + "\n")


# GSE64810: HD, DESeq2-normalised counts with Ensembl ids; Vonsattel grade
d = os.path.join(geo, "GSE64810")
os.makedirs(d, exist_ok=True)
nc, nd = 30, 20
titles = [f"C_{i:04d}" for i in range(nc)] + [f"H_{i:04d}" for i in range(nd)]
gsm = [f"GSM9{100 + i}" for i in range(nc + nd)]
dis = np.array([0] * nc + [1] * nd, float)
X, _ = simulate(nc + nd, dis, 0.8)
counts = pd.DataFrame(np.round(2**X).T, index=[f"{e}.{k % 7 + 1}" for k, e in enumerate(ens)], columns=titles)
counts.to_csv(os.path.join(d, "GSE64810_mlhd_DESeq2_norm_counts_adjust.txt.gz"), sep="\t", compression="gzip")
series_matrix(
    os.path.join(d, "GSE64810_series_matrix.txt.gz"),
    gsm,
    titles,
    {
        "diagnosis": ["Neurologically normal"] * nc + ["Huntington's Disease"] * nd,
        "vonsattel grade": ["NA"] * nc + list(rng.choice([2, 3, 4], nd)),
    },
)

# GSE68719: PD, titles carry the group
d = os.path.join(geo, "GSE68719")
os.makedirs(d, exist_ok=True)
nc, nd = 25, 22
titles = [f"C_{i:04d} [reanalysis]" for i in range(nc)] + [f"P_{i:04d} [reanalysis]" for i in range(nd)]
gsm = [f"GSM8{100 + i}" for i in range(nc + nd)]
X, _ = simulate(nc + nd, np.array([0] * nc + [1] * nd, float), 0.6)
pd.DataFrame(np.round(2**X).T, index=sym, columns=[t.split(" ")[0] for t in titles]).to_csv(
    os.path.join(d, "GSE68719_mlpd_PCG_DESeq2_norm_counts.txt.gz"), sep="\t", compression="gzip"
)
series_matrix(os.path.join(d, "GSE68719_series_matrix.txt.gz"), gsm, titles, {"tissue": ["BA9"] * (nc + nd)})

# GSE33000: AD and HD vs non-demented, two-colour array (log ratios)
d = os.path.join(geo, "GSE33000")
os.makedirs(d, exist_ok=True)
grp = ["non-demented"] * 30 + ["Alzheimer's disease"] * 35 + ["Huntington's disease"] * 20
gsm = [f"GSM7{100 + i}" for i in range(len(grp))]
X, _ = simulate(len(grp), np.array([g != "non-demented" for g in grp], float), 0.7, mean=0.0)
probes = [str(10000000 + k) for k in range(G)]
series_matrix(
    os.path.join(d, "GSE33000_series_matrix.txt.gz"),
    gsm,
    [f"s{i}" for i in range(len(grp))],
    {"disease status": grp},
    pd.DataFrame((X - 1).T, index=probes, columns=gsm),
)
annot(os.path.join(d, "GPL4372.annot.gz"), probes, sym)

# GSE132903: AD vs ND, Illumina
d = os.path.join(geo, "GSE132903")
os.makedirs(d, exist_ok=True)
grp = ["ND"] * 30 + ["AD"] * 28
gsm = [f"GSM6{100 + i}" for i in range(len(grp))]
X, _ = simulate(len(grp), np.array([g == "AD" for g in grp], float), 0.5, mean=7.0)
probes = [f"ILMN_{1000000 + k}" for k in range(G)]
series_matrix(
    os.path.join(d, "GSE132903_series_matrix.txt.gz"),
    gsm,
    [f"t{i}" for i in range(len(grp))],
    {"diagnosis": grp},
    pd.DataFrame(X.T, index=probes, columns=gsm),
)
annot(os.path.join(d, "GPL10558.annot.gz"), probes, sym)

# GSE124439: ALS, frontal and motor cortex, per-sample counts in RAW.tar
d = os.path.join(geo, "GSE124439")
os.makedirs(d, exist_ok=True)
subj = [f"NEU{i:03d}" for i in range(52)]
sgrp = ["Non-Neurological Control"] * 18 + ["ALS Spectrum MND"] * 28 + ["Other Neurological Disorders"] * 6
rows = []
for s, g in zip(subj, sgrp):
    rows.append((s, g, "Frontal Cortex"))
    rows.append((s, g, rng.choice(["Motor Cortex (Medial)", "Motor Cortex (Lateral)"])))
    if rng.random() < 0.2:
        rows.append((s, g, "Motor Cortex"))
gsm = [f"GSM5{1000 + i}" for i in range(len(rows))]
X, _ = simulate(len(rows), np.array([r[1].startswith("ALS") for r in rows], float), 0.6)
with tarfile.open(os.path.join(d, "GSE124439_RAW.tar"), "w") as tf:
    for k, g in enumerate(gsm):
        cnt = pd.Series(np.round(2 ** X[k]).astype(int), index=sym)
        txt = "gene/TE\tcount\n" + "\n".join(f"{a}\t{b}" for a, b in cnt.items()) + "\nL1HS:L1:LINE\t5000\nAluY:Alu:SINE\t3000\n"
        raw = gzip.compress(txt.encode())
        info = tarfile.TarInfo(f"{g}_counts.txt.gz")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))
series_matrix(
    os.path.join(d, "GSE124439_series_matrix.txt.gz"),
    gsm,
    [f"{r[0]}_{k}" for k, r in enumerate(rows)],
    {"sample group": [r[1] for r in rows], "cns subregion": [r[2] for r in rows], "subject id": [r[0] for r in rows]},
)

# ---------------- ROSMAP clinical: all processed and harmonized individuals, with traits ----------------
clin_p = glob.glob(os.path.join(root, "ampad", "rosmap_meta", "ROSMAP_clinical.csv"))[0]
clin = pd.read_csv(clin_p, dtype=str)
pbm = os.path.join(root, "processed_by_cohort", "ROSMAP", "transcriptomics_metadata.csv")
known = dict(zip(clin.individualID, clin.cogdx))
if os.path.exists(pbm):
    m = pd.read_csv(pbm, dtype=str)
    if "cogdx" in m.columns:
        for i, c in zip(m.iloc[:, 0], m["cogdx"]):
            known.setdefault(str(i), c)
tp = pd.read_csv(os.path.join(root, "processed_by_cohort", "ROSMAP", "transcriptomics_processed.csv"), usecols=[0])
for i in tp.iloc[:, 0].astype(str):
    known.setdefault(i, str(rng.choice([1, 2, 4])))
ids = sorted(known)
cog = np.array([int(float(known[i])) if str(known[i]).replace(".", "").isdigit() else 1 for i in ids])
sev = np.select([cog == 1, np.isin(cog, [2, 3])], [0, 1], 2).astype(float)
clin = pd.DataFrame(
    {
        "projid": [str(10100000 + k) for k in range(len(ids))],
        "individualID": ids,
        "cogdx": cog,
        "braaksc": np.clip(np.round(sev * 2 + rng.normal(1.5, 1, len(ids))), 0, 6).astype(int),
        "ceradsc": np.clip(4 - np.round(sev + rng.normal(1, 0.7, len(ids))), 1, 4).astype(int),
        "age_death": np.where(rng.random(len(ids)) < 0.1, "90+", rng.uniform(70, 89, len(ids)).round(1).astype(str)),
        "msex": rng.integers(0, 2, len(ids)),
        "pmi": rng.uniform(2, 20, len(ids)).round(1),
    }
)
clin.to_csv(clin_p, index=False)
os.makedirs(os.path.join(root, "ampad", "copy2"), exist_ok=True)  # a second copy of the clinical file
clin.to_csv(os.path.join(root, "ampad", "copy2", "rosmap_clinical.csv"), index=False)

# ---------------- MSBB: traits for regional dose-response ----------------
mp = os.path.join(root, "ampad", "msbb_meta", "MSBB_individual_metadata.csv")
m = pd.read_csv(mp)
m["ageDeath"] = np.where(rng.random(len(m)) < 0.15, "90+", rng.uniform(65, 89, len(m)).round().astype(int).astype(str))
m["sex"] = rng.choice(["male", "female"], len(m))
m["pmi"] = rng.uniform(100, 1500, len(m)).round()
m["plaqueMean"] = (m["CDR"] * 4 + rng.gamma(2, 2, len(m))).round(2)
m.to_csv(mp, index=False)

# ---------------- single-nucleus pseudobulk (ROSMAP individuals by projid) ----------------
sn = os.path.join(root, "snrna", "pseudobulk")
os.makedirs(sn, exist_ok=True)
pick = clin.sample(110, random_state=3)
ann = []
for name, cls in (
    ("Exc", "excitatory"),
    ("Inh", "inhibitory"),
    ("Ast", "astrocyte"),
    ("Oli", "oligodendrocyte"),
    ("OPC", "opc"),
    ("Mic", "microglia"),
):
    dis = (pick.cogdx.values >= 2).astype(float)
    X, _ = simulate(len(pick), dis, 0.5, mean=4.0)
    cnt = pd.DataFrame(np.round(2**X * 5).astype(int), index=pick.projid.values, columns=sym)
    cnt.index.name = "projid"
    if name == "Mic":  # one class written genes x individuals
        cnt.T.to_csv(os.path.join(sn, f"pseudobulk_{name}.tsv.gz"), sep="\t", compression="gzip")
    else:
        cnt.to_csv(os.path.join(sn, f"pseudobulk_{name}.csv.gz"), compression="gzip")
    ncell = rng.integers(30, 120, len(pick))
    ann.append(pd.DataFrame({"projid": np.repeat(pick.projid.values, ncell), "cell_type": name}))
cnt.to_csv(os.path.join(sn, "pseudobulk__Vascular_niche.csv.gz"), compression="gzip")  # pooled file, left out
pd.concat(ann).to_csv(os.path.join(root, "snrna", "cell_annotation.csv"), index=False)
print("extension fixture written to", root)

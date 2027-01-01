"""Synthetic SEA-AD-like inputs for testing run_seaad.py.

Run tests/make_fixture.py <folder> first, then
    python tests/make_seaad_fixture.py <folder>

Writes <folder>/seaad_mirror, laid out like the S3 bucket:
  PFC/RNAseq/donors_objects/<donor>_SEAAD_DFC_RNAseq_final-nuclei.<date>.h5ad   one file per donor
      (two releases for some donors; count matrices as CSR, CSC, dense or raw/X; X log-normalised)
  PFC/RNAseq/previous_objects/...                                                ignored
  MTG/RNAseq/SEAAD_MTG_RNAseq_final-nuclei.<date>.h5ad                           all donors in one file
  meta/donor.xlsx, meta/cps.xlsx                                                 donor and CPS sheets
and <folder>/seaad_expected.npz with the exact pseudobulk sums of three DFC donors.
"""

import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix

root = sys.argv[1]
rng = np.random.default_rng(23)
hg = pd.read_csv(os.path.join(root, "resources", "hgnc_complete_set.txt"), sep="\t", dtype=str)
sym = hg["symbol"].tolist()
ens = hg["ensembl_gene_id"].tolist()
G = len(sym)
names = list(sym)
names[5] = names[4]  # a duplicated gene name
names[7] = ""  # a feature without a name (Ensembl ID used)
var = pd.DataFrame({"gene_name": names, "ensembl_id": ens}, index=pd.Index(ens, name="ensembl_id_index"))
base = rng.normal(0, 1.0, G)
load = rng.normal(0, 0.5, G)
SUB = {
    ("Neuronal: Glutamatergic", "L2/3 IT"): 90,
    ("Neuronal: Glutamatergic", "L5 IT"): 40,
    ("Neuronal: GABAergic", "Sst"): 45,
    ("Neuronal: GABAergic", "Pvalb"): 40,
    ("Non-neuronal and Non-neural", "Astrocyte"): 70,
    ("Non-neuronal and Non-neural", "Oligodendrocyte"): 90,
    ("Non-neuronal and Non-neural", "OPC"): 60,
    ("Non-neuronal and Non-neural", "Microglia-PVM"): 60,
    ("Non-neuronal and Non-neural", "Endothelial"): 20,
    ("Non-neuronal and Non-neural", "VLMC"): 15,
    ("Non-neuronal and Non-neural", "T Cell"): 8,
}
N_D = 64
donors = [f"H{20 + k // 40}.33.{k % 40:03d}" for k in range(N_D)]
dem = rng.permutation(np.r_[np.ones(30), np.zeros(N_D - 30)])
adnc = np.where(dem == 1, rng.choice([2, 3, 3], N_D), rng.choice([0, 1, 1, 2, 3], N_D))
braak = np.clip(adnc * 2 + rng.integers(-1, 2, N_D), 0, 6)
cerad = np.clip(adnc + rng.integers(-1, 1, N_D), 0, 3)
thal = np.clip(adnc + rng.integers(0, 3, N_D), 0, 5)
cps = np.clip(adnc / 3 + rng.normal(0, 0.1, N_D), 0, 1)
severe = np.zeros(N_D, int)
severe[np.where(dem == 1)[0][:4]] = 1
ADNC = ["Not AD", "Low", "Intermediate", "High"]
ROM = ["Braak 0", "Braak I", "Braak II", "Braak III", "Braak IV", "Braak V", "Braak VI"]
CER = ["Absent", "Sparse", "Moderate", "Frequent"]


def donor_cells(k, region_shift):
    obs, mats = [], []
    for (cl, sub), n0 in SUB.items():
        n = max(5, int(n0 * rng.uniform(0.6, 1.4)))
        eff = (0.8 if "Neuronal" in cl else 0.1) * dem[k] + rng.normal(0, 0.3)
        mu = np.exp(base + load * eff + region_shift + rng.normal(0, 0.2, G))
        mu = mu / mu.sum()
        depth = rng.integers(800, 2500, n)
        mats.append(rng.poisson(np.outer(depth, mu)).astype(np.float32))
        meth = np.where(rng.random(n) < 0.3, "3' 10x Multiome", "3' 10x v3.1")
        obs.append(pd.DataFrame({"Class": cl, "Subclass": sub, "Supertype": sub + "_1", "Method": meth}))
    obs = pd.concat(obs, ignore_index=True)
    obs["Donor ID"] = donors[k]
    obs["Cognitive Status"] = "Dementia" if dem[k] else "No dementia"
    obs["Overall AD neuropathological Change"] = ADNC[adnc[k]]
    obs["Braak stage"] = ROM[braak[k]]
    obs["CERAD score"] = CER[cerad[k]]
    obs["Age at Death"] = "90+" if k % 7 == 0 else str(70 + k % 20)
    obs["Sex"] = "Male" if k % 2 else "Female"
    obs["PMI"] = 4.0 + (k % 9)
    for c in obs.columns:
        obs[c] = obs[c].astype("category")
    obs.index = [f"{donors[k]}_{i}" for i in range(len(obs))]
    return obs, np.vstack(mats)


def anndata_for(obs, C, layout):
    lib = C.sum(1, keepdims=True)
    Xn = np.log1p(C / np.maximum(lib, 1) * 1e4).astype(np.float32)
    if layout == "raw":
        a = ad.AnnData(X=csr_matrix(Xn), obs=obs, var=var.copy())
        a.raw = ad.AnnData(X=csr_matrix(C), obs=obs, var=var.copy())
        return a
    a = ad.AnnData(X=csr_matrix(Xn), obs=obs, var=var.copy())
    if layout == "csc":
        a.layers["UMIs"] = csc_matrix(C)
    elif layout == "dense":
        a.layers["counts"] = C
    else:
        a.layers["UMIs"] = csr_matrix(C)
    return a


def class_of(cl, sub):
    if "Glutamatergic" in cl:
        return "excitatory"
    if "GABA" in cl:
        return "inhibitory"
    return {
        "Astrocyte": "astrocyte",
        "Oligodendrocyte": "oligodendrocyte",
        "OPC": "opc",
        "Microglia-PVM": "microglia",
        "Endothelial": "vascular",
        "VLMC": "vascular",
    }.get(sub)


mirror = os.path.join(root, "seaad_mirror")
dfc = os.path.join(mirror, "PFC", "RNAseq", "donors_objects")
os.makedirs(dfc, exist_ok=True)
os.makedirs(os.path.join(mirror, "PFC", "RNAseq", "previous_objects", "donor_objects"), exist_ok=True)
expected = {}
for k in range(N_D):
    obs, C = donor_cells(k, 0.0)
    layout = {0: "csc", 1: "dense", 2: "raw"}.get(k, "csr")
    a = anndata_for(obs, C, layout)
    a.write_h5ad(os.path.join(dfc, f"{donors[k]}_SEAAD_DFC_RNAseq_final-nuclei.2026-06-22.h5ad"), compression="gzip")
    if k < 3:
        cls = np.array([class_of(c, s) for c, s in zip(obs.Class, obs.Subclass)], dtype=object)
        for c in set(cls) - {None}:
            expected[f"{donors[k]}|{c}"] = C[cls == c].sum(0)
    if k in (5, 6):  # an older release of the same donor: must be ignored
        a.write_h5ad(os.path.join(dfc, f"{donors[k]}_SEAAD_DFC_RNAseq_final-nuclei.2024-02-13.h5ad"))
a.write_h5ad(
    os.path.join(mirror, "PFC", "RNAseq", "previous_objects", "donor_objects", "H99.99.999_SEAAD_A9_RNAseq_final-nuclei.2024-02-13.h5ad")
)
np.savez(
    os.path.join(root, "seaad_expected.npz"), keys=np.array(list(expected)), sums=np.vstack(list(expected.values())), genes=np.array(names)
)

# MTG: one object for all donors (no per-donor files)
parts = [donor_cells(k, 0.15) for k in range(N_D)]
obs = pd.concat([p[0].astype(str) for p in parts])
for c in obs.columns:
    obs[c] = obs[c].astype("category")
C = np.vstack([p[1] for p in parts])
mtg = os.path.join(mirror, "MTG", "RNAseq")
os.makedirs(mtg, exist_ok=True)
anndata_for(obs, C, "csr").write_h5ad(os.path.join(mtg, "SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad"), compression="gzip")

# donor and CPS spreadsheets (a title row above the header; Thal and the severe flag only here)
meta = os.path.join(mirror, "meta")
os.makedirs(meta, exist_ok=True)
sheet = pd.DataFrame(
    {
        "Donor ID": donors,
        "Thal phase": [f"Thal {t}" for t in thal],
        "Severely Affected Donor": np.where(severe == 1, "Y", "N"),
        "Cognitive Status": np.where(dem == 1, "Dementia", "No dementia"),
    }
)
with pd.ExcelWriter(os.path.join(meta, "donor.xlsx")) as w:
    pd.DataFrame([["SEA-AD donor metadata (synthetic)"]]).to_excel(w, index=False, header=False, startrow=0)
    sheet.to_excel(w, index=False, startrow=2)
pd.DataFrame(
    {
        "Donor ID": donors,
        "Global CPS": cps,
        "MTG CPS": np.clip(cps + rng.normal(0, 0.05, N_D), 0, 1),
        "DFC CPS": np.clip(cps + rng.normal(0, 0.05, N_D), 0, 1),
    }
).to_excel(os.path.join(meta, "cps.xlsx"), index=False)
# ROSMAP-like pathway shifts on the fixture pathways (for the concordance step)
import json  # noqa: E402

rec = json.load(open(os.path.join(root, "recon3D.json")))
pws = sorted({r.get("subsystem") for r in rec["reactions"] if r.get("subsystem")})
rows = []
for cls in ("excitatory", "inhibitory", "astrocyte", "oligodendrocyte", "opc", "microglia"):
    for c in ("AD", "MCI"):
        for pw in pws:
            d = rng.normal(0.05 if cls in ("excitatory", "inhibitory") else 0, 0.05)
            rows.append({"Cohort": f"snRNA_{cls}_{c}", "Pathway": pw, "dCI": d, "sig": bool(abs(d) > 0.06)})
pd.DataFrame(rows).to_csv(os.path.join(root, "rosmap_pathways_fixture.csv.gz"), index=False, compression="gzip")
print("SEA-AD fixture written to", mirror)

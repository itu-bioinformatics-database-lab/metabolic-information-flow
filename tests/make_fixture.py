"""Write a small synthetic dataset in the input formats (for end-to-end tests).

Usage: python tests/make_fixture.py <folder>
"""

import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

root = sys.argv[1]
rng = np.random.default_rng(1)
os.makedirs(root, exist_ok=True)

# ---------------- Recon3D-like model ----------------
n_genes = 160
symbols = [f"GENE{i}" for i in range(n_genes)]
symbols[:10] = ["PCK1", "ADH1A", "LIPE", "ADH1C", "HPD", "SLC12A3", "HSD11B2", "ADH1B", "GPD1", "ALDH6A1"]
entrez = [str(1000 + i) for i in range(n_genes)]
genes = []
for i, (s, e) in enumerate(zip(symbols, entrez)):
    genes.append({"id": f"{e}_AT1", "name": s})
    if i % 7 == 0:
        genes.append({"id": f"{e}_AT2", "name": s})
gid = {g["id"] for g in genes}
subsystems = [f"Pathway {k}" for k in range(12)] + ["Pyrimidine synthesis", "Miscellaneous"]
currency = ["h2o", "h", "atp", "adp", "nad", "nadh", "pi", "co2"]
mets = []
for c in currency:
    for comp in ("c", "m"):
        mets.append({"id": f"{c}_{comp}", "name": c.upper(), "annotation": {}})
for k in range(220):
    for comp in (("c",) if k % 3 else ("c", "m")):
        mets.append(
            {"id": f"met{k}_{comp}", "name": f"metabolite {k}", "annotation": {"hmdb": [f"HMDB{k:05d}"], "kegg.compound": [f"C{k:05d}"]}}
        )
met_ids = [m["id"] for m in mets]
main_mets = [m for m in met_ids if m.startswith("met")]
rxns = []
for r in range(420):
    ss = subsystems[r % len(subsystems)]
    kind = r % 6
    g = rng.choice(n_genes, 3, replace=False)
    t = [f"{entrez[i]}_AT1" for i in g]
    if kind == 0:
        rule = t[0]
    elif kind == 1:
        rule = f"{t[0]} or {t[1]}"
    elif kind == 2:
        rule = f"({t[0]} and {t[1]}) or {t[2]}"
    elif kind == 3:
        alt = f"{entrez[g[0]]}_AT2"
        rule = f"{t[0]} or {alt if alt in gid else t[1]}"
    elif kind == 4:
        rule = f"{t[0]} and {t[1]}"
    else:
        rule = ""
    a, b = rng.choice(len(main_mets), 2, replace=False)
    stoich = {main_mets[a]: -1.0, main_mets[b]: 1.0}
    if r % 2 == 0:
        stoich[f"{currency[r % len(currency)]}_c"] = -1.0
    rxns.append({"id": f"RXN{r}", "name": f"r{r}", "gene_reaction_rule": rule, "subsystem": ss, "metabolites": stoich})
with open(os.path.join(root, "recon3D.json"), "w") as f:
    json.dump({"genes": genes, "reactions": rxns, "metabolites": mets, "id": "Recon3D"}, f)

# ---------------- resources ----------------
res = os.path.join(root, "resources")
os.makedirs(res, exist_ok=True)
hg = []
for i, (s, e) in enumerate(zip(symbols, entrez)):
    hg.append(
        {
            "hgnc_id": f"HGNC:{i}",
            "symbol": s,
            "alias_symbol": f"ALIAS{i}" if i % 5 == 0 else "",
            "prev_symbol": f"OLD{i}" if i % 9 == 0 else "",
            "entrez_id": e,
            "ensembl_gene_id": f"ENSG{100000+i:011d}",
            "uniprot_ids": f"P{10000+i:05d}",
        }
    )
pd.DataFrame(hg).to_csv(os.path.join(res, "hgnc_complete_set.txt"), sep="\t", index=False)


def idrow(acc, name, geneid, ens):
    cols = [acc, name, geneid] + [""] * 15 + [ens] + ["", "", ""]
    return "\t".join(cols) + "\n"


with gzip.open(os.path.join(res, "HUMAN_9606_idmapping_selected.tab.gz"), "wt") as f:
    for i, e in enumerate(entrez):
        ens = f"ENSG{100000+i:011d}"
        f.write(idrow(f"P{10000+i:05d}", f"{symbols[i]}_HUMAN", e, ens))
        # TrEMBL entry WITHOUT GeneID but with an Ensembl gene cross-reference (as in the real ROSMAP/Mayo files)
        f.write(idrow(f"A0A0{i:02d}R{i%10}Z{i%10}", f"A0A0{i:02d}R{i%10}Z{i%10}_HUMAN", "", ens + ".7"))
json.dump({f"metabolite {k}": f"metabolite {k}" for k in range(0, 220, 4)}, open(os.path.join(res, "refmet_cache.json"), "w"))


# ---------------- expression generator ----------------
def make_data(n_d, n_c, genes_cols, mets_cols, linear, effect, seed):
    r = np.random.default_rng(seed)
    n = n_d + n_c
    lab = np.array(["sick"] * n_d + ["control"] * n_c)
    r.shuffle(lab)
    sick = lab == "sick"
    latent = r.normal(size=n) + effect * sick
    G = r.normal(6, 1.5, size=(n, len(genes_cols))) + np.outer(latent, r.normal(0, 0.6, len(genes_cols)))
    if linear:
        G = np.round(2**G, 3)
    Mv = r.normal(0, 1, size=(n, len(mets_cols))) + np.outer(latent, r.normal(0, 0.5, len(mets_cols)))
    return lab, pd.DataFrame(G, columns=genes_cols), pd.DataFrame(Mv, columns=mets_cols)


tdir = os.path.join(root, "datasets", "Transcriptomics_Datasets")
mdir = os.path.join(root, "datasets", "Metabolomics_Datasets")
os.makedirs(tdir, exist_ok=True)
os.makedirs(mdir, exist_ok=True)
gene_cols = [s if i % 5 else (f"ALIAS{i}" if i % 10 == 0 else s) for i, s in enumerate(symbols)] + ["NOTAGENE1", "7SK"]
met_cols = [f"metabolite {k}" for k in range(0, 180)] + ["Metabolite 3 (iso)", "unknown thing", "metabolte 7"]
for j, (ds, nd, nc, lin, eff) in enumerate(
    [
        ("breast", 40, 30, False, 1.5),
        ("ccRCC3", 45, 30, True, 2.0),
        ("ccRCC4", 35, 20, True, 2.0),
        ("coad", 30, 30, False, 1.2),
        ("pdac", 22, 12, False, 1.0),
        ("prostat", 50, 30, False, 0.8),
    ]
):
    lab, G, Mv = make_data(nd, nc, gene_cols, met_cols, lin, eff, 10 + j)
    G.insert(0, "Factors", lab)
    Mv.insert(0, "Factors", lab)
    G.to_csv(os.path.join(tdir, f"geneData_{ds}.csv"), index=False)
    Mv.to_csv(os.path.join(mdir, f"metabData_{ds}.csv"), index=False)
# neuro files in datasets (must be ignored)
G.to_csv(os.path.join(tdir, "geneData_AD.csv"), index=False)
Mv.to_csv(os.path.join(mdir, "metabData_AD.csv"), index=False)

# ---------------- processed_by_cohort ----------------
pb = os.path.join(root, "processed_by_cohort")
uni_cols = (
    [f"A0A0{i:02d}R{i%10}Z{i%10}" for i in range(n_genes) if i % 4]
    + [f"ENSG{100000+i:011d}" for i in range(n_genes) if i % 4 == 0 and i % 8]
    + [f"P{10000+i:05d}" for i in range(0, n_genes, 8)]
    + ["Q99999", "ENSG00000999999"]
)
meta_cols = [
    "index",
    "cohort",
    "cohort_display",
    "individual_id",
    "organ",
    "tissue",
    "brodmann_area",
    "brain_block",
    "tissue_detail",
    "tissue_annotation_source",
]
for study, ids, extra in (
    ("ROSMAP", [f"R{1000000+i}" for i in range(150)], "cogdx"),
    ("MayoRNASeq", [f"Mayo{2000+i}" for i in range(80)], "diagnosis"),
):
    d = os.path.join(pb, study)
    os.makedirs(d, exist_ok=True)
    n = len(ids)
    if extra == "cogdx":
        lab = rng.choice([1, 2, 3, 4, 5, 6], n, p=[0.35, 0.25, 0.05, 0.25, 0.05, 0.05])
        sick = lab >= 2
    else:
        lab = rng.choice(["AD", "Control", "PSP", "Pathologic Aging"], n, p=[0.5, 0.3, 0.1, 0.1])
        sick = lab == "AD"
    latent = rng.normal(size=n) + 0.4 * sick
    Gx = np.round(2 ** (rng.normal(3, 1.5, (n, len(uni_cols))) + np.outer(latent, rng.normal(0, 0.3, len(uni_cols)))), 3)
    T = pd.DataFrame(Gx, columns=uni_cols)
    T.insert(0, "sample_id", ids)
    T.iloc[:-5].to_csv(os.path.join(d, "transcriptomics_processed.csv"), index=False)
    Mv = rng.normal(0, 1, (n, len(met_cols))) + np.outer(latent, rng.normal(0, 0.3, len(met_cols)))
    Mv[rng.random(Mv.shape) < 0.05] = np.nan
    Mv[:, 3] = np.nan
    M = pd.DataFrame(Mv, columns=met_cols)
    M.insert(0, "sample_id", ids)
    M.iloc[3:].to_csv(os.path.join(d, "metabolomics_processed.csv"), index=False)
    for kind in ("transcriptomics", "metabolomics"):
        md = pd.DataFrame({c: [study] * n if c == "cohort" else ([""] * n) for c in meta_cols[1:]})
        md.insert(0, "index", ids)
        md[extra] = lab
        md.to_csv(os.path.join(d, f"{kind}_metadata.csv"), index=False)
print("fixture written to", root)

cfg = {
    "recon_path": f"{root}/recon3D.json",
    "trans_dir": f"{root}/datasets/Transcriptomics_Datasets",
    "metab_dir": f"{root}/datasets/Metabolomics_Datasets",
    "processed_root": f"{root}/processed_by_cohort",
    "hgnc_path": f"{root}/resources/hgnc_complete_set.txt",
    "uniprot_idmapping_path": f"{root}/resources/HUMAN_9606_idmapping_selected.tab.gz",
    "refmet_cache_path": f"{root}/resources/refmet_cache.json",
    "synonym_mapping_path": "",
    "original_mapping_cache_candidates": [],
    "results_dir": f"{root}/out/infoflow_results",
    "zip_path": f"{root}/out/infoflow_results.zip",
    "threads": 4,
    "n_perm_sample_labels": 200,
    "n_perm_gene_labels": 20,
    "n_perm_mi": 100,
    "n_perm_mi_resampling": 50,
    "n_rewired_networks": 4,
    "n_resamples": 5,
    "n_bootstrap": 100,
}
json.dump(cfg, open(os.path.join(root, "config.json"), "w"), indent=1)

"""Synthetic inputs for run_reactions.py, with planted effects whose direction the check script knows.
Needs the other fixtures in the same folder first (make_fixture, make_replication_fixture, make_extension_fixture, make_seaad_fixture).

    python tests/make_canal_fixture.py <folder> prepare     before the other fixtures' analyses: rewrites the toy network
"""

import json
import os
import re
import sys

import numpy as np
import pandas as pd

root = sys.argv[1]
rng = np.random.default_rng(5)
hg = pd.read_csv(os.path.join(root, "resources", "hgnc_complete_set.txt"), sep="\t", dtype=str)
sym, ent, ens = hg.symbol.tolist(), hg.entrez_id.tolist(), hg.ensembl_gene_id.tolist()
hg["location"] = [f"{1 + i % 22}q{11 + i // 22}" for i in range(len(hg))]
hg.to_csv(os.path.join(root, "resources", "hgnc_complete_set.txt"), sep="\t", index=False)
# toy network on the first 60 genes only: the other genes are the matched pool
p = os.path.join(root, "recon3D.json")
r = json.load(open(p))
yml = ["!!omap", "- metaData: !!omap", "- reactions:"]
for x in r["reactions"]:
    x["gene_reaction_rule"] = re.sub(r"(\d+)_AT\d", lambda m: f"{1000 + (int(m.group(1)) - 1000) % 60}_AT1", x["gene_reaction_rule"])
    x["lower_bound"], x["upper_bound"] = 0, 1000
    yml += ["  - !!omap", f"    - id: {x['id']}", "    - metabolites: !!omap"] + [f"      - {m}: {s}" for m, s in x["metabolites"].items()]
    yml += [
        "    - lower_bound: 0",
        "    - upper_bound: 1000",
        "    - gene_reaction_rule: " + re.sub(r"(\d+)_AT1", lambda m: ens[int(m.group(1)) - 1000], x["gene_reaction_rule"]),
        "    - subsystem:",
        f"      - {x['subsystem']}",
    ]
json.dump(r, open(p, "w"))
open(os.path.join(root, "Human-GEM.yml"), "w").write("\n".join(yml + ["- genes:"]) + "\n")
pairs = []
for x in r["reactions"]:
    t = re.findall(r"(\d+)_AT1", x["gene_reaction_rule"])
    if " or " in x["gene_reaction_rule"] and " and " not in x["gene_reaction_rule"] and len(set(t)) == 2:
        pairs.append(tuple(int(q) - 1000 for q in t))
G = len(sym)
mu = rng.uniform(3, 8, G)
# ---- Perturb-seq like: knockdown of a gene raises its isozymes
import anndata as ad  # noqa: E402

rows, names, cells = [], [], []
for k in range(40):
    rows.append(mu + rng.normal(0, 0.12, G))
    names.append(f"{k}_non-targeting_non-targeting_non-targeting")
    cells.append(200)
for i in range(G):
    x = mu + rng.normal(0, 0.12, G)
    x[i] -= 3
    for a, b in pairs:
        if i in (a, b):
            x[b if i == a else a] += 0.5
    rows.append(x)
    names.append(f"{1000 + i}_{sym[i]}_P1P2_{ens[i]}")
    cells.append(150)
os.makedirs(os.path.join(root, "perturb"), exist_ok=True)
a = ad.AnnData(
    X=np.exp2(np.array(rows)).astype("float32") / 100,
    obs=pd.DataFrame({"num_cells_filtered": cells}, index=names),
    var=pd.DataFrame({"gene_name": sym}, index=ens),
)
a.write_h5ad(os.path.join(root, "perturb", "toy.h5ad"))
# ---- DepMap like: weak backup makes a line dependent
n = 420
E = mu + rng.normal(0, 0.8, (n, G))
F = rng.normal(0, 0.15, (n, G)) - 0.2
for a_, b_ in {tuple(sorted(q)) for q in pairs}:
    F[:, a_] += 0.15 * (E[:, b_] - mu[b_])
ids = [f"ACH-{i:06d}" for i in range(n)]
cols = [f"{s} ({e})" for s, e in zip(sym, ent)]
os.makedirs(os.path.join(root, "depmap"), exist_ok=True)
pd.DataFrame(E, index=ids, columns=cols).to_csv(os.path.join(root, "depmap", "expression.csv"))
pd.DataFrame(F, index=pd.Index(ids, name="ModelID"), columns=cols).to_csv(os.path.join(root, "depmap", "effect.csv"))
pd.DataFrame({"ModelID": ids, "OncotreeLineage": rng.choice(["Lung", "Breast", "Skin"], n)}).to_csv(
    os.path.join(root, "depmap", "model.csv"), index=False
)
# ---- raw nuclei in SeuratDisk layout: isozymes exclude each other between nuclei
if len(sys.argv) > 2 and sys.argv[2] == "nuclei":
    import h5py
    import scipy.sparse as sp

    d = os.path.join(root, "h5seurat")
    os.makedirs(d, exist_ok=True)
    an = pd.read_csv(os.path.join(root, "snrna", "cell_annotation.csv"), dtype=str)
    donors = sorted(an.projid.unique())
    A = []
    for name, ct in (("inhibitory", "Inhibitory Neurons"), ("astrocytes", "Astrocyte")):
        X, cells_, ind = [], [], []
        for q, dn in enumerate(donors):
            m = 70
            base = np.exp2(mu + rng.normal(0, 0.3, G))[None, :] * np.exp(rng.normal(0, 0.25, (m, 1)))
            f = np.exp(rng.normal(0, 0.3, (m, G)))
            for a_, b_ in pairs[:15]:
                s = np.exp(rng.normal(0, 0.6, m))
                f[:, a_], f[:, b_] = f[:, a_] * s, f[:, b_] / s
            L = base * f
            X.append(rng.poisson(L / L.sum(1, keepdims=True) * 4000))
            cells_ += [f"{name}_{q}_{j}" for j in range(m)]
            ind += [dn] * m
        X = sp.csc_matrix(np.vstack(X).T.astype(float))
        with h5py.File(os.path.join(d, name + ".h5Seurat"), "w") as h:
            g = h.create_group("assays/RNA/counts")
            for k in ("data", "indices", "indptr"):
                g.create_dataset(k, data=getattr(X, k))
            h["assays/RNA"].create_dataset("features", data=np.array(sym, dtype="S"))
            h.create_dataset("cell.names", data=np.array(cells_, dtype="S"))
        A.append(pd.DataFrame({"cell": cells_, "individualID": ind, "cell.type": ct, "state": rng.choice(["s1", "s2"], len(cells_))}))
    pd.concat(A).to_csv(os.path.join(d, "cell-annotation.csv"), index=False)
print("canal fixture written to", root)

"""Checks of a run_seaad.py run on the synthetic SEA-AD fixture (tests/make_seaad_fixture.py).

Usage: python tests/check_seaad_selftest.py <fixture folder>   (exit code 0 = passed)
"""

import json
import os
import sys

import numpy as np
import pandas as pd

st = sys.argv[1]
res = os.path.join(st, "seaad_results")
err = json.load(open(os.path.join(res, "00_run", "errors.json")))["errors"]
assert not err, err

# 1. pseudobulk sums equal the sums of the simulated counts (CSC, dense and raw/X donors included)
e = np.load(os.path.join(st, "seaad_expected.npz"))
for k, s in zip(e["keys"].astype(str), e["sums"]):
    d, c = k.split("|")
    z = np.load(os.path.join(st, "seaad_data", "pb", "DFC", f"{d}.npz"))
    g = list(z["groups"].astype(str)).index(k)
    assert np.array_equal(z["S"][g], s), f"pseudobulk sums differ for {k}"

# 2. file selection: newest per-donor release in DFC, the all-donor object in MTG, previous_objects ignored
f = json.load(open(os.path.join(res, "01_data", "seaad_fetch.json")))
assert f["regions"]["DFC"]["mode"] == "donors" and f["regions"]["DFC"]["n_files"] == 64, f["regions"]["DFC"]
assert f["regions"]["MTG"]["mode"] == "full" and f["regions"]["MTG"]["n_files"] == 1, f["regions"]["MTG"]
assert not f["files"]["errors"], f["files"]["errors"]
assert all(k.split("|")[0] in ("None", "nan") for k in f["regions"]["DFC"]["nuclei_by_class_and_subclass"] if k.endswith("|T Cell"))

# 3. metadata: objects first, Thal and the severe flag from the donor sheet, CPS from the regional column
c = json.load(open(os.path.join(res, "01_data", "seaad_construction.json")))
for r in ("DFC", "MTG"):
    src = c[r]["metadata_sources"]
    assert src["thal"].startswith("donor sheet") and src["severe"].startswith("donor sheet"), src
    assert src["cps"] == f"CPS sheet ({r} CPS)", src
    assert c[r]["trait_coverage"]["dementia"] == 1.0

# 4. analyses: case-control, depth-adjusted, traits, concordance, pre-specified read-out
s = pd.read_csv(os.path.join(res, "02_celltype", "seaad_celltype_summary.csv"))
for r in ("DFC", "MTG"):
    for cls in ("excitatory", "inhibitory"):
        for con in ("Dementia", "ADNC", "Dementia_noSevere"):
            assert f"SEAAD_{r}_{cls}_{con}" in set(s.key), (r, cls, con)
assert s.filter(like="adj_median_beta_adj").notna().all().all()
t = pd.read_csv(os.path.join(res, "03_traits", "seaad_trait_associations.csv"))
assert {"adnc", "braak", "cerad", "thal", "cps"} <= set(t.trait), set(t.trait)
assert t.q.notna().all()
k = pd.read_csv(os.path.join(res, "04_concordance", "concordance_with_rosmap.csv"))
assert len(k) >= 8, len(k)
tests = json.load(open(os.path.join(res, "08_tests", "tests.json")))
pre = tests["prespecified_neurons_primary"]
assert all(f"SEAAD_{r}_{cls}_Dementia" in pre for r in ("DFC", "MTG") for cls in ("inhibitory", "excitatory"))
# the simulated neuronal shift is recovered, glia are not shifted as strongly
neu = s[s.key.str.contains("(?:excitatory|inhibitory)_Dementia$")].median_dCI
gli = s[s.key.str.contains("(?:astrocyte|oligodendrocyte)_Dementia$")].median_dCI
assert neu.min() > 0 and neu.min() > gli.max(), (neu.tolist(), gli.tolist())
print(
    "SEA-AD self-test: exact pseudobulk sums, file selection, metadata, %d case-control and %d trait rows, %d concordance rows"
    % (len(s), len(t), len(k))
)

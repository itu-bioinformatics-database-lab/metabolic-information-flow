"""Check that V0 equals a direct per-pathway implementation of the reference
procedure, and that the MI routines equal sklearn.metrics.mutual_info_score.

Usage: python tests/test_equivalence.py <config.json>
"""

import sys, json
import numpy as np, pandas as pd
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scipy.stats import entropy, ttest_ind
from sklearn.metrics import mutual_info_score
from infoflow.utils import load_config
from infoflow.recon import Recon
from infoflow.cohorts import load_cancer
from infoflow.mapping import GeneResolver, MetaboliteResolver
from infoflow.prepare import prepare_cohort
from infoflow import module_a as A, module_b as B

cfg = load_config(sys.argv[1])
cfg["n_perm_sample_labels"] = 0
recon = Recon(cfg["recon_path"])
gres = GeneResolver(recon, cfg["hgnc_path"], cfg["uniprot_idmapping_path"])
mres = MetaboliteResolver(recon, json.load(open(cfg["refmet_cache_path"])))
c = load_cancer("ccRCC3", cfg["trans_dir"], cfg["metab_dir"], cfg)
p = prepare_cohort(c, recon, gres, mres, cfg)


# ---------------- direct implementation of the procedure ----------------
class GPRContinuousEvaluator:
    def __init__(self, expression_dict):
        self.exp = expression_dict

    def evaluate(self, rule_str):
        if not rule_str or pd.isna(rule_str):
            return 0.0
        tokens = rule_str.replace("(", " ( ").replace(")", " ) ").split()
        parsed = []
        for token in tokens:
            t = token.lower()
            if t == "and":
                parsed.append("&")
            elif t == "or":
                parsed.append("|")
            elif token in ["(", ")"]:
                parsed.append(token)
            else:
                parsed.append(f"CNum({self.exp.get(token, 0.0)})")

        class CNum:
            def __init__(self, v):
                self.val = float(v)

            def __and__(self, o):
                return CNum(min(self.val, o.val))

            def __or__(self, o):
                return CNum(self.val + o.val)

        try:
            r = eval(" ".join(parsed))
            return r.val if isinstance(r, CNum) else float(r)
        except Exception:
            return 0.0


def calc_shannon(series, bins=20):
    series = series.dropna()
    if len(series) < 2:
        return 0.0
    counts, _ = np.histogram(series, bins=bins, density=True)
    return entropy(counts[counts > 0])


def calculate_pvalue(a, b):
    if len(a) < 2 or len(b) < 2:
        return 1.0
    s, pv = ttest_ind(a, b, equal_var=False)
    return pv if not pd.isna(pv) else 1.0


T_mat = p.Tid.reset_index(drop=True)
M_mat = p.M.reset_index(drop=True)
healthy = pd.Series(p.healthy)
sick = ~healthy
ras = [
    {rid: GPRContinuousEvaluator(row.to_dict()).evaluate(recon.rxn_gpr[rid]) if recon.rxn_gpr[rid] else 0.0 for rid in recon.rxn_ids}
    for _, row in T_mat.iterrows()
]
R_mat = pd.DataFrame(ras)
orig = {}
for pw, rx in recon.pathway_rxns.items():
    pw_rxns = [r for r in rx if r in R_mat.columns]
    g, m = [], []
    for r in pw_rxns:
        g += [x for x in recon.rxn_genes[r] if x in T_mat.columns]
        m += [x for x in recon.rxn_mets[r] if x in M_mat.columns]
    g, m = list(set(g)), list(set(m))
    if not g or not pw_rxns or not m:
        continue
    HT = T_mat[g].apply(calc_shannon, axis=1)
    HR = R_mat[pw_rxns].apply(calc_shannon, axis=1)
    CR = HR / (HT + 1e-9)
    CI = 1 - (R_mat[pw_rxns].var(axis=1) / (T_mat[g].var(axis=1) + 1e-9))
    orig[pw] = (
        CR[sick].mean() - CR[healthy].mean(),
        CI[sick].mean() - CI[healthy].mean(),
        calculate_pvalue(CR[sick], CR[healthy]),
        calculate_pvalue(CI[sick], CI[healthy]),
    )

new, _, _ = A.run_variant(p, "V0_original", cfg, np.random.default_rng(0), with_perm=False)
new = new.set_index("Pathway")
assert set(new.index) == set(orig), set(new.index) ^ set(orig)
mx = 0
for pw, (a, b, pc, pi) in orig.items():
    r = new.loc[pw]
    for x, y in ((a, r.dCR), (b, r.dCI), (pc, r.p_CR_welch), (pi, r.p_CI_welch)):
        mx = max(mx, abs(x - y) / (abs(x) + 1e-12) if abs(x) > 1e-12 else abs(x - y))
print(f"V0 vs direct implementation: {len(orig)} pathways, max relative difference = {mx:.2e}")
assert mx < 1e-8

# MI equivalence
rng = np.random.default_rng(3)
for _ in range(200):
    a = B.qcodes(rng.normal(size=60), 5)
    b = B.qcodes(rng.normal(size=60) + a, 5)
    assert abs(B.mi_codes(a, b) - mutual_info_score(a, b)) < 1e-10
    perm = np.vstack([rng.permutation(60) for _ in range(5)])
    nl = B.mi_null(a, b[perm])
    for k in range(5):
        assert abs(nl[k] - mutual_info_score(a, b[perm[k]])) < 1e-10
q1 = pd.qcut(pd.Series(rng.normal(size=50)), q=5, duplicates="drop").cat.codes.values
print("MI (incl. permutation null) == sklearn mutual_info_score: OK")
print("ALL EQUIVALENCE TESTS PASSED")

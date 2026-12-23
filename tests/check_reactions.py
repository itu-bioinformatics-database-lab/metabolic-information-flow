"""Every stage ran and the planted effects have the right sign."""

import json
import os
import sys

import pandas as pd

r = sys.argv[1]
bad = []


def need(name, ok, val=""):
    print(("ok      " if ok else "FAILED  ") + name, val)
    if not ok:
        bad.append(name)


st = json.load(open(os.path.join(r, "00_run", "status.json")))
for k, v in st.items():
    need("stage " + k, v["status"] == "ok", v.get("error", "")[-300:])
rd = lambda *a: pd.read_csv(os.path.join(r, *a))  # noqa: E731
s = rd("04_perturb", "summary.csv")
x = s[s.relation == "isozyme"].iloc[0]
need("knockdown raises isozymes (planted)", x.difference > 0.1 and x.p_signflip < 0.01, f"{x.difference:.3f} p={x.p_signflip:.2g}")
d = json.load(open(os.path.join(r, "05_depmap", "summary.json")))["Recon3D"]
need(
    "backup protects (planted)",
    d["n_fdr"] >= 5 and d["frac_t_above_2"] > 3 * d["frac_pseudo_t_above_2"],
    f"n_fdr={d['n_fdr']} t>2: {d['frac_t_above_2']:.2f} vs pseudo {d['frac_pseudo_t_above_2']:.2f}",
)
n = rd("06_nuclei", "cell_noise_coordination.csv")
y = n[n.dataset == "ROSMAP"]
need(
    "isozymes exclude each other between nuclei (planted)",
    len(y) > 0 and (y.coordination_control < y.pseudo_control).mean() > 0.5,
    y[["coordination_control", "pseudo_control"]].round(4).values.tolist()[:3],
)
b = rd("06_nuclei", "split_half_budget.csv")
need("split-half budget", len(b) > 0 and b.coordination.notna().any(), len(b))
c = rd("02_cohorts", "summary.csv")
need("cohorts analysed", (c.status == "ok").sum() >= 10, int((c.status == "ok").sum()))
e = json.load(open(os.path.join(r, "02_cohorts", "run_info.json")))["errors"]
need("no cohort errors", not e, str(e)[:500])
need("single-nucleus cohorts", (rd("03_celltypes", "summary.csv").status == "ok").sum() >= 4)
sys.exit(1 if bad else 0)

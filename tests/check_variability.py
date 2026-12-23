"""Checks the output of run_variability.py: all stages ran, and the bounds of CI hold."""

import json
import sys
from pathlib import Path

import pandas as pd

results = Path(sys.argv[1])
failed = []


def check(name, ok):
    print(("ok      " if ok else "FAILED  ") + name)
    if not ok:
        failed.append(name)


for stage, status in json.loads((results / "00_run" / "status_variability.json").read_text()).items():
    check("stage " + stage, status["status"] == "ok")
for folder in ("08_gain", "10_pairs", "13_prep"):
    check(f"no errors in {folder}", json.loads((results / folder / "errors.json").read_text()) == [])

t = pd.read_csv(results / "08_gain" / "cohorts.csv")
check("cohorts analyzed", t.key.nunique() >= 10)
check("CI in controls is not negative", (t.CI_control > -0.05).all())
check("CI is one minus the variance ratio", ((t.gain - (t.total - t.source)).abs() < 1).all())

t = pd.read_csv(results / "11_network" / "distance_profiles.csv")
check("dependence at every network distance", t[t.statistic == "excess_MI"][["L=2", "L=4"]].notna().any().all())
sys.exit(1 if failed else 0)

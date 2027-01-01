#!/usr/bin/env python
"""AD1 and MCI in the enlarged ROSMAP cohorts (datasets/geneData_AD.csv and geneData_MCI.csv; Supplementary Note S4, Table S26).

  1 pairing   These tables carry no identifiers and are paired by row. Every metabolome row is recognised in the ROSMAP file with
              identifiers; the transcriptome of the same row is then tested against that individual: (a) recorded sex against XIST
              and Y-linked genes, (b) where its RNA-seq is also available with an identifier: is it the most similar profile?
  2 analyses  Only if the pairing holds: input variability, CI and gain, dependence by network distance and long-range pairs.

Writes aggregate tables only.

  python run_enlarged_rosmap.py --config enlarged_rosmap.json
"""

import argparse
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_reactions as RC  # noqa: E402
import run_variability as R2  # noqa: E402
import run_extension as RE  # noqa: E402
import run_pipeline as PL  # noqa: E402
from infoflow import module_b as MB  # noqa: E402
from infoflow import replication as RP  # noqa: E402
from infoflow.cohorts import _numeric, _read_indexed, classify_string, load_cancer, load_neuro, read_metadata  # noqa: E402
from infoflow.mapping import MetaboliteResolver, load_original_cache  # noqa: E402
from infoflow.prepare import prepare_cohort  # noqa: E402
from infoflow.recon import build_graph  # noqa: E402
from infoflow.utils import LOG, setup_logging, write_json  # noqa: E402

FILES = {"AD1": ("AD", "ad1", "AD1"), "MCI": ("MCI", "mci")}
YG = {
    "RPS4Y1": "ENSG00000129824",
    "DDX3Y": "ENSG00000067048",
    "EIF1AY": "ENSG00000198692",
    "KDM5D": "ENSG00000012817",
    "UTY": "ENSG00000183878",
    "USP9Y": "ENSG00000114374",
}
XIST = {"XIST": "ENSG00000229807"}


def marker(T, X, names):
    """Sex-linked genes by symbol or Ensembl identifier, from the mapped or the raw matrix."""
    raw, o = {re.split(r"[.|_]", str(c))[0].upper(): c for c in T.columns}, {}
    for g, e in names.items():
        v = X[g] if g in X else T[raw[g]] if g in raw else T[raw[e]] if e in raw else None
        if v is not None and v.std() > 0:
            o[g] = v
    return o


def zrank(x):
    r = x.fillna(x.median()).rank(axis=1).to_numpy(float)
    s = r.std(0)
    r = (r - r.mean(0)) / np.where(s > 0, s, 1)
    r[:, s == 0] = 0
    return r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)


def similar(a, b):
    sh = sorted(set(a.columns) & set(b.columns))
    return (zrank(a[sh]) @ zrank(b[sh]).T, len(sh)) if len(sh) >= 50 else (None, len(sh))


def plain(d):
    d = d.loc[:, d.notna().mean() > 0.8]
    d.columns = [str(c).strip().upper() for c in d.columns]
    return d.loc[:, ~d.columns.duplicated()]


def large(key, co):
    for t in FILES[key]:
        if os.path.exists(os.path.join(co["trans_dir"], f"geneData_{t}.csv")):
            c = load_cancer(t, co["trans_dir"], co["metab_dir"], co)
            c.key, c.regime = key, "Neuro"
            return c
    raise FileNotFoundError(f"geneData file of {key} in {co['trans_dir']}")


def pairing(cohorts, co, res):
    """Tests the row pairing of the large files. Returns one summary per cohort."""
    f = os.path.join(co["processed_root"], "ROSMAP")
    T, M = _numeric(_read_indexed(os.path.join(f, "transcriptomics_processed.csv"))), _numeric(
        _read_indexed(os.path.join(f, "metabolomics_processed.csv"))
    )
    T, M = T[~T.index.duplicated()], M[~M.index.duplicated()]
    meta, S0 = read_metadata(f), RP.to_symbols(T, res)
    rep, both = {}, set(T.index) & set(M.index)
    who = {}
    for k, c in cohorts.items():
        X = RP.to_symbols(c.T, res)
        r = {
            "rows": len(X),
            "disease": int((~c.healthy).sum()),
            "control": int(c.healthy.sum()),
            "gene_features": c.T.shape[1],
            "gene_symbols": X.shape[1],
            "metabolite_features": c.M.shape[1],
        }
        s, r["metabolites_shared"] = similar(plain(c.M), plain(M))
        o = np.sort(s, axis=1)
        ok = (o[:, -1] > 0.5) & (o[:, -1] - o[:, -2] > 0.15)
        p = np.where(ok, np.array(M.index, object)[s.argmax(1)], None)
        who[k] = p
        r["metabolome_recognised"], r["different_persons"] = int(ok.sum()), len(set(p[ok]))
        dx = pd.Series(
            [
                classify_string(str(v).strip().lower()) if q is not None and pd.notna(v) else None
                for q, v in zip(p, [meta["diagnosis"].get(q) if q is not None else None for q in p])
            ]
        )
        r["label_against_diagnosis"] = {
            f"{a} | {b}": int(n)
            for (a, b), n in pd.Series(
                1, index=pd.MultiIndex.from_arrays([np.where(c.healthy, "control", "disease"), dx.fillna("unknown")])
            )
            .groupby(level=[0, 1])
            .sum()
            .items()
        }
        # (a) sex
        y, xi = marker(c.T, X, YG), marker(c.T, X, XIST)
        if y and xi and "sex" in meta:
            z = lambda v: (v.rank() - v.rank().mean()) / v.rank().std()  # noqa: E731
            sc = (sum(z(v) for v in y.values()) / len(y) - z(xi["XIST"])).values
            sex = np.array([str(meta["sex"].get(q)).strip().lower()[:1] if q is not None else "" for q in p])
            sex = np.where(np.isin(sex, ["m", "1"]), 1, np.where(np.isin(sex, ["f", "0", "2"]), 0, -1))
            u = sex >= 0
            if u.sum() >= 20 and 0 < sex[u].mean() < 1:
                srt = np.sort(sc)
                gap = srt[1:] - srt[:-1]
                lo, hi = int(0.1 * len(srt)), int(0.9 * len(srt))
                cut = lo + int(np.argmax(gap[lo:hi]))
                male = sc > (srt[cut] + srt[cut + 1]) / 2
                r.update(
                    sex_tested=int(u.sum()),
                    sex_agree=int((male[u] == (sex[u] == 1)).sum()),
                    sex_agree_if_random=round(
                        float(u.sum() * (male[u].mean() * sex[u].mean() + (1 - male[u].mean()) * (1 - sex[u].mean()))), 1
                    ),
                    sex_genes=list(y) + ["XIST"],
                )
        # (b) the same person's transcriptome in the other file
        s, r["genes_shared"] = similar(X, S0)
        if s is not None:
            pos = {q: i for i, q in enumerate(S0.index)}
            j = [(i, pos[q]) for i, q in enumerate(p) if q is not None and q in pos]
            r["rna_tested"] = len(j)
            if j:
                r["rna_best_match_is_same_person"] = int(sum(s[i].argmax() == q for i, q in j))
                r["similarity_same_person_median"] = round(float(np.median([s[i, q] for i, q in j])), 3)
                r["similarity_other_persons_median"] = round(float(np.median([np.delete(s[i], q).max() for i, q in j])), 3)
        q = {x for x in p if x is not None}
        r["persons_in_article_paired_set"], r["persons_with_rna_in_processed"] = len(q & both), len(q & set(T.index))
        t = []
        if r.get("sex_tested", 0) >= 20:
            t.append(r["sex_agree"] / r["sex_tested"] >= 0.95)
        if r.get("rna_tested", 0) >= 20:
            t.append(r["rna_best_match_is_same_person"] / r["rna_tested"] >= 0.95)
        r["pairing"] = "not testable" if not t else "correct" if all(t) else "WRONG"
        rep[k] = r
    c1, c2 = ({x for x, h in zip(who[k], cohorts[k].healthy) if h and x is not None} if k in who else set() for k in ("AD1", "MCI"))
    rep["controls_shared_by_AD1_and_MCI"] = len(c1 & c2)
    return rep


def longrange(cohorts, cfg, co, mres):
    preps = {k: prepare_cohort(c, R2.G["recon"], R2.G["resolver"], mres, co) for k, c in cohorts.items()}
    PL.STATE.update(
        cfg={**co, "threads": cfg["threads"]}, preps=preps, recon=R2.G["recon"], graphs={"original": build_graph(R2.G["recon"])}
    )
    P = [r[3] for r in PL.pmap("pairs", [(k, m, "original") for k in preps for m in ("pooled", "disease", "control")])]
    t, _ = MB.longrange_pairs(pd.concat([p for p in P if not p.empty], ignore_index=True))
    t.to_csv(RC.out(cfg, "14_rosmap_large", "longrange_pairs.csv"), index=False)
    if PL.ERRORS:
        raise RuntimeError(json.dumps(PL.ERRORS)[:1500])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = {**RC.DEFAULTS, **R2.DEF, **json.load(open(a.config))}
    for d in (cfg["results_dir"], cfg["data_dir"], cfg["state_dir"]):
        os.makedirs(d, exist_ok=True)
    setup_logging(RC.out(cfg, "00_run", "rosmap.log"))
    RC.init(cfg)
    co, res, st, rc = R2.G["orig"], R2.G["resolver"], {}, 0
    big = {k: large(k, co) for k in FILES}
    rep = pairing(big, co, res)
    write_json(rep, RC.out(cfg, "14_rosmap_large", "pairing.json"))
    print(json.dumps(rep, indent=1), flush=True)
    good = all(rep[k]["pairing"] == "correct" for k in FILES)
    print("Row pairing:", {k: rep[k]["pairing"] for k in FILES}, flush=True)
    if good or cfg.get("force"):
        jl = lambda p: json.load(open(p, encoding="utf-8")) if p and os.path.exists(p) else {}  # noqa: E731
        _, mc, _ = (
            load_original_cache(co.get("original_mapping_cache_candidates", []))
            if co.get("use_original_mapping_cache", True)
            else ({}, {}, None)
        )
        mres = MetaboliteResolver(R2.G["recon"], jl(co.get("refmet_cache_path")), jl(co.get("synonym_mapping_path")), mc)
        R2.G["E2"] = [
            RE.entry(
                "cc",
                {"key": k, "regime": "Neuro", "study": k, "tissue": "DLPFC", "set": "discovery", "block": "ROSMAP_paired"},
                None,
                RP.to_symbols(c.T, res),
                c.healthy,
            )
            for k, c in big.items()
        ]
        ad2 = {"AD2": load_neuro("AD2", co["processed_root"], co)}
        R2.load_all = lambda _: ({**big, **ad2}, {})
        for n, f in (
            ("gain", lambda: R2.stage_gain(cfg)),
            ("network", lambda: R2.stage_network(cfg)),
            ("longrange", lambda: longrange(big, cfg, co, mres)),
        ):
            t0 = time.time()
            LOG.info("==== %s", n)
            try:
                f()
                e = json.load(open(RC.out(cfg, "08_gain", "errors.json"))) if n == "gain" else []
                st[n] = {"status": "failed" if e else "ok", "minutes": round((time.time() - t0) / 60, 1), **({"error": e} if e else {})}
                rc |= bool(e)
            except Exception:  # noqa: BLE001
                LOG.error("%s failed:\n%s", n, traceback.format_exc())
                st[n], rc = {"status": "failed", "error": traceback.format_exc()[-1500:]}, 1
            write_json(st, RC.out(cfg, "00_run", "status_rosmap.json"))
            RC.package(cfg)
    else:
        st["analyses"] = {"status": "not run: the row pairing did not hold"}
    write_json(st, RC.out(cfg, "00_run", "status_rosmap.json"))
    RC.package(cfg)
    print("STATUS:", {k: v["status"] for k, v in st.items()}, flush=True)
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())

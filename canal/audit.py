"""Audit of the within-sample index 1 - var(reactions) / var(genes), with the dispersion taken across the
features of a pathway within one sample. Each step changes one choice:

  P0  initial definition: reactions without a rule and unmeasured rule tokens count as 0; isozymes summed on the log2 scale
  P1  unmeasured genes dropped from rules; reactions without a measured gene left out
  P2  P1, every distinct rule counted once per pathway
  P3  P2, capacities summed on the linear scale, then log2
  GD  no rules at all: minus the shift of mean^2/variance of the pathway's genes

For each: the median shift over pathways, its label-permutation p, and its position among pathways whose genes
are replaced by expression-matched non-metabolic genes (is the shift specific to metabolism?).
"""

import numpy as np

from . import rules as R
from . import stats as S

ZERO = "__ZERO__"


def _raw(node, key, measured):
    if node is None or node == "MALFORMED":
        return ("g", ZERO)
    if node[0] == "g":
        s = key(node[1])
        return ("g", s if s in measured else ZERO)
    return (node[0], [_raw(c, key, measured) for c in node[1]])


def _first_token_key(net):
    """The initial definition gave a gene's value to the first Recon3D identifier of its symbol only."""
    first = {}
    for r in net.rx.values():
        if r["tree"] in (None, "MALFORMED"):
            continue
        for g in sorted(R._leafset(r["tree"])):
            s = net.key(g)
            if s is not None and (s not in first or g < first[s]):
                first[s] = g
    keep = set(first.values())
    return lambda g: net.key(g) if g in keep else None


class Audit:
    def __init__(self, net, genes, min_features=3):
        self.genes = list(genes)
        measured = set(self.genes)
        k0 = _first_token_key(net)
        by = {}
        for rid, r in net.rx.items():
            if r["subsystem"]:
                by.setdefault(r["subsystem"], []).append(rid)
        rows = {"P0": [], "P1": [], "P2": []}
        simp = {rid: R.simplify(r["tree"], net.key, measured) for rid, r in net.rx.items()}
        self.path, self.gidx = [], []
        pos = {g: i for i, g in enumerate(self.genes)}
        for pw, rids in sorted(by.items()):
            ok = [x for x in rids if simp[x] is not None]
            uniq = {R.canon(simp[x]): simp[x] for x in ok}
            gs = sorted(set().union(*[R._leafset(simp[x]) for x in ok])) if ok else []
            if len(gs) < min_features or len(uniq) < min_features:
                continue
            i = len(self.path)
            self.path.append(pw)
            self.gidx.append(np.array([pos[g] for g in gs]))
            rows["P0"] += [(i, _raw(net.rx[x]["tree"], k0, measured)) for x in rids]
            rows["P1"] += [(i, simp[x]) for x in ok]
            rows["P2"] += [(i, t) for t in uniq.values()]
        g2 = self.genes + [ZERO]
        self.comp = {k: R.Compiled([{"tree": t} for _, t in v], g2) for k, v in rows.items()}
        self.pidx = {k: [np.where(np.array([i for i, _ in v]) == j)[0] for j in range(len(self.path))] for k, v in rows.items()}
        self.zero_fraction = float(np.mean([t == ("g", ZERO) for _, t in rows["P0"]])) if rows["P0"] else np.nan

    def per_sample(self, X):
        """{variant: pathways x samples}"""
        Z = np.vstack([X, np.zeros((1, X.shape[1]))])
        L = np.vstack([S.to_linear(X), np.zeros((1, X.shape[1]))])
        RR = {"P0": self.comp["P0"].activity(Z), "P1": self.comp["P1"].activity(Z), "P2": self.comp["P2"].activity(Z)}
        RR["P3"] = np.log2(self.comp["P2"].activity(L) + 1)
        out = {}
        vT = np.array([X[g].var(0, ddof=1) for g in self.gidx])
        for k, M in RR.items():
            ix = self.pidx["P2" if k == "P3" else k]
            vR = np.array([M[j].var(0, ddof=1) for j in ix])
            out[k] = 1 - vR / (vT + 1e-9)
        mu = np.array([X[g].mean(0) for g in self.gidx])
        out["GD"] = -(mu**2) / (vT + 1e-9)
        return out

    def run(self, X, d, rng, n_perm=1000, Xall=None, maps=None):
        obs = self.per_sample(X)
        i1, i0 = d == 1, d == 0

        def med(M, a, b):
            return np.median(M[:, a].mean(1) - M[:, b].mean(1))

        res = {}
        for k, M in obs.items():
            m = med(M, i1, i0)
            null = []
            for _ in range(n_perm):
                p = rng.permutation(i1)
                null.append(med(M, p, ~p))
            res[k] = {
                "median_shift": float(m),
                "p_label": float((np.sum(np.abs(null) >= abs(m)) + 1) / (n_perm + 1)),
                "median_level_control": float(np.median(M[:, i0].mean(1))),
            }
        if maps is not None and len(maps):
            nl = {k: [] for k in obs}
            for mp in maps:
                for k, M in self.per_sample(Xall[mp]).items():
                    nl[k].append(med(M, i1, i0))
            for k in obs:
                res[k]["pseudo_median"] = float(np.median(nl[k]))
                res[k]["pseudo_lo"], res[k]["pseudo_hi"] = (float(x) for x in np.percentile(nl[k], [2.5, 97.5]))
                res[k]["p_pseudo"] = S.two_sided_rank(res[k]["median_shift"], nl[k])
        shifts = {k: M[:, i1].mean(1) - M[:, i0].mean(1) for k, M in obs.items()}
        return res, shifts

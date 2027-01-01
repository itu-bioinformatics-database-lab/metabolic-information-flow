"""Calibration on simulated cohorts that use the real GPR rules: false positives under changes that are not
canalization, and power under planted compensation loss and planted route collapse."""

import numpy as np

from . import stats as S

SCENARIOS = ("null", "unbalanced", "variance_up", "mean_spread", "covariate", "depth_down", "plant_coordination", "plant_route")


def simulate(comp, rng, scenario, n1=100, n0=100, frac=0.2, n_pool=3000, thin=True):
    G = comp.G + n_pool  # rule genes first, then genes outside the network
    if scenario == "unbalanced":
        n1, n0 = 150, 35
    n = n1 + n0
    d = np.r_[np.ones(n1), np.zeros(n0)]
    mu, sd = rng.gamma(4, 1.2, G), rng.gamma(6, 0.09, G)
    F = rng.normal(size=(3, n))
    B = rng.normal(size=(G, 3)) * 0.35
    E = B @ F + rng.normal(size=(G, n)) * 0.8
    E /= E.std(1, keepdims=True)
    planted = np.zeros(len(comp.rules), bool)
    ors = [i for i in comp.or_rules if comp.rules[i]["kind"] == "isozymes" and 2 <= len(comp.rules[i]["genes"]) <= 4]
    shift = np.zeros(G)
    if scenario.startswith("plant"):
        used = set()
        for i in rng.permutation(ors):
            g = [comp.gidx[x] for x in comp.rules[i]["genes"]]
            if used & set(g) or planted.sum() >= frac * len(ors):
                continue
            used |= set(g)
            planted[i] = True
            mu[g] = rng.uniform(4, 6) + rng.normal(0, 0.2, len(g))
            sd[g] = 0.7
            if scenario == "plant_coordination":  # controls: anticorrelated isozymes; disease: independent
                c = rng.normal(size=n0)
                for j, x in enumerate(g):
                    E[x, d == 0] = (1 if j % 2 else -1) * 0.75 * c + 0.66 * rng.normal(size=n0)
            else:  # disease: one isozyme takes over, total capacity unchanged
                L = 2 ** mu[g]
                w = L / L.sum()
                w2 = w * 0.55
                w2[0] += 0.45
                shift[g] = np.log2(w2 / w)
    X = mu[:, None] + sd[:, None] * E
    X[:, d == 1] += shift[:, None]
    if scenario == "variance_up":
        X[:, d == 1] = mu[:, None] + 1.5 * (X[:, d == 1] - mu[:, None])
    if scenario == "mean_spread":  # genes move away from the profile mean, as when the shape of the expression distribution changes
        X[:, d == 1] += 0.15 * (mu - mu.mean())[:, None]
    Z = None
    if scenario == "covariate":  # a confounder (e.g. tissue composition) that differs between groups and moves half of the genes
        z = rng.normal(size=n) + 0.8 * d
        X += np.outer(rng.normal(size=G) * (rng.random(G) < 0.5) * 0.4, z)
        Z = S.clean_covariates(z[:, None])
    if scenario == "depth_down":  # counts of 2e6 (controls) and 1e6 (disease) reads
        P = np.exp2(np.maximum(X, 0)) - 1
        P /= P.sum(0)
        N = np.where(d == 1, 1e5, 2e5)
        C = rng.poisson(P * N * 2)
        C, _ = S.thin(C, C.sum(0), 2e5, rng) if thin else (C, None)
        X = np.log2(C / C.sum(0) * 1e6 / 50 + 1)
    return np.maximum(X, 0), d, Z, planted


def one(comp, aud, seed, scenario, n_perm=400, n_maps=60):
    rng = np.random.default_rng(seed)
    Xall, d, Z, planted = simulate(comp, rng, scenario)
    G = comp.G
    X = Xall[:G]
    ok = testable(comp, X, d)
    Xar = S.remove_covariates(Xall, d, Z)
    Xr = Xar[:G]
    maps = S.pseudo_maps(Xall.mean(1), Xall.std(1), np.arange(G), np.arange(G, len(Xall)), None, n_maps, rng)
    k = S.coordination_test(comp, Xr, d, rng, n_perm, ok)
    H = np.full((len(comp.rules), X.shape[1]), np.nan)
    H[comp.or_rules] = comp.route_entropy(comp.values(S.to_linear(X)))[0]
    okh = ok & np.isfinite(H).all(1) & (np.nanstd(H, axis=1) > 1e-9)
    h = S.group_test(np.nan_to_num(H), d, Z, rng, n_perm, okh)
    i1, i0 = np.where(d == 1)[0], np.where(d == 0)[0]
    pk, ph = [], []
    for m in maps:
        pk.append(np.median(S._coord_stat(comp, Xar[m], i1, i0)[ok]))
        hh = comp.route_entropy(comp.values(S.to_linear(Xall[m])))[0]
        ph.append(np.nanmedian(S.group_test(np.nan_to_num(hh), d, Z, rng, 0)["beta"][okh[comp.or_rules]]))
    a, _ = aud.run(X, d, rng, n_perm, Xall, maps[:30])
    r = {
        "scenario": scenario,
        "seed": seed,
        "p_global_coordination": k["p_median"],
        "p_global_route": h["p_median"],
        "ps_coordination": S.two_sided_rank(float(np.median(S._coord_stat(comp, Xr, i1, i0)[ok])), pk),
        "ps_route": S.two_sided_rank(h["median_beta"], ph),
        "median_dK": k["median"],
        "median_dH": h["median_beta"],
    }
    for v in a:
        r[f"p_{v}"] = a[v]["p_label"]
        r[f"ps_{v}"] = a[v].get("p_pseudo")
        r[f"shift_{v}"] = a[v]["median_shift"]
    nl = ok & ~planted
    if planted.any():  # rules sharing a gene with a planted rule are neither true nor null
        pg = set().union(*[set(comp.rules[i]["genes"]) for i in np.where(planted)[0]])
        nl &= np.array([not (set(x["genes"]) & pg) for x in comp.rules])
    r["fp_rule_coordination"] = float(np.mean(k["p"][nl] < 0.05))
    r["fp_rule_route"] = float(np.mean(h["p"][nl & okh] < 0.05))
    if planted.any():
        q, t = (k["q"], planted & ok) if scenario == "plant_coordination" else (h["q"], planted & okh)
        hit = q < 0.05
        r["power"] = float(np.mean(hit[t]))
        r["fdr"] = float(np.sum(hit & nl) / max(np.sum(hit & (nl | t)), 1))
    return r


def testable(comp, X, d, min_activity=1.0, min_share=0.02):
    """Rules whose capacity is above `min_activity` (linear scale) in both groups and in which a second gene matters."""
    V = comp.values(S.to_linear(X))
    act = np.minimum(V[comp.root][:, d == 1].mean(1), V[comp.root][:, d == 0].mean(1))
    ok = act >= min_activity
    m = V[comp.route_child].mean(1)
    T = np.add.reduceat(m, comp.route_start)
    share = m / np.maximum(np.repeat(T, comp.route_size), 1e-300)
    n_eff = np.add.reduceat((share >= min_share).astype(int), comp.route_start)
    bad = comp.or_rules[n_eff < 2]
    ok[bad] = False
    return ok

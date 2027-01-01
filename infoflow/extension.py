"""Extension analyses of Module A.

* pathway_features      per-sample CI, a GPR-free gene-dispersion baseline (GD) and
                        mean expression (ME) for every pathway
* gpr_added_value       does CI carry disease information beyond GD and ME?
* survival_project      canalization score and overall / progression-free survival
* trait_association     canalization score against continuous disease stage
* propagation           does a pathway's canalization shift predict the shift in the
                        dispersion of its measured metabolites?
* meta_random           DerSimonian-Laird random-effects meta-analysis
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, rankdata, spearmanr
from scipy.stats import t as tdist

from .module_a import build_pathways, per_sample_stats, welch_p
from .recon import compute_ras
from .utils import bh_adjust

warnings.filterwarnings("ignore", category=RuntimeWarning)


# --------------------------------------------------------------------------- features
def pathway_features(prep, cfg, min_features=3):
    """Per-sample matrices (samples x pathways) under variant V4 (no metabolite requirement):
    CI, CR, GD = var/(mean^2 + var) of the pathway's gene values (GPR-free; monotone in the
    squared coefficient of variation) and ME = mean of the pathway's gene values."""
    T = prep.Tid
    X = T.values.astype(float)
    leaves = {c: T[c].values.astype(float) for c in T.columns}
    ras = compute_ras(prep.recon, X.shape[0], leaves, mode="original", rule="minsum")
    pws = build_pathways(prep.recon, list(T.columns), list(prep.M.columns), ras, "original", False, 1)
    st = per_sample_stats(X, ras, pws, cfg["entropy_bins"])
    P = len(pws)
    GD = np.full((X.shape[0], P), np.nan)
    ME = np.full((X.shape[0], P), np.nan)
    for k, (_, _, gidx, _) in enumerate(pws):
        x = X[:, gidx]
        mu = np.nanmean(x, axis=1)
        ME[:, k] = mu
        if len(gidx) > 1:
            v = np.nanvar(x, axis=1, ddof=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                GD[:, k] = v / (mu**2 + v)
    big = np.array([len(r) >= min_features and len(g) >= min_features for _, r, g, _ in pws])
    return {
        "pws": pws,
        "names": [p[0] for p in pws],
        "CI": st["CI"],
        "CR": st["CR"],
        "GD": GD,
        "ME": ME,
        "big": big,
        "samples": list(T.index),
    }


def int_transform(A):
    """Rank-based inverse normal transform of each column (NaN kept)."""
    out = np.full(A.shape, np.nan)
    for j in range(A.shape[1]):
        x = A[:, j]
        ok = np.isfinite(x)
        if ok.sum() >= 5 and np.nanstd(x[ok]) > 0:
            out[ok, j] = norm.ppf((rankdata(x[ok]) - 0.5) / ok.sum())
    return out


def score(A, cols):
    """Mean of rank-normalised pathway values over the selected pathways."""
    Z = int_transform(A[:, cols])
    return np.nanmean(Z, axis=1)


# --------------------------------------------------------------------------- GPR added value
def _ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = res @ res / dof
    try:
        se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(X.T @ X)), 1e-300, None))
    except np.linalg.LinAlgError:
        return beta, np.full(len(beta), np.nan), dof
    return beta, beta / se, dof


def cv_auc(F, y, seed, n_rep=5, n_fold=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    F = np.where(np.isfinite(F), F, 0.0)
    if min(np.bincount(y)) < n_fold:
        return np.nan
    aucs = []
    for r in range(n_rep):
        skf = StratifiedKFold(n_splits=n_fold, shuffle=True, random_state=seed + r)
        pred = np.zeros(len(y))
        for tr, te in skf.split(F, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
            m.fit(F[tr], y[tr])
            pred[te] = m.predict_proba(F[te])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def gpr_added_value(feats, healthy, seed):
    """Cohort-level comparison of CI with the GPR-free baseline."""
    b = feats["big"]
    y = (~np.asarray(healthy, bool)).astype(int)
    CI, GD, ME = (int_transform(feats[k][:, b]) for k in ("CI", "GD", "ME"))
    out = {"n_pathways_big": int(b.sum())}
    for name, F in (
        ("CI", CI),
        ("GD", GD),
        ("ME", ME),
        ("CI+ME", np.hstack([CI, ME])),
        ("GD+ME", np.hstack([GD, ME])),
        ("GD+ME+CI", np.hstack([GD, ME, CI])),
    ):
        out[f"auc_{name}"] = cv_auc(F, y, seed)
    # per pathway: disease effect on CI, and on CI adjusted for GD and ME
    rows = []
    names = [n for n, k in zip(feats["names"], b) if k]
    for j, pw in enumerate(names):
        ci, gd, me = CI[:, j], GD[:, j], ME[:, j]
        ok = np.isfinite(ci) & np.isfinite(gd) & np.isfinite(me)
        if ok.sum() < 10 or y[ok].sum() < 3 or (1 - y[ok]).sum() < 3:
            continue
        X0 = np.column_stack([np.ones(ok.sum()), y[ok]])
        X1 = np.column_stack([X0, gd[ok], me[ok]])
        _, t0, d0 = _ols(ci[ok], X0)
        b1, t1, d1 = _ols(ci[ok], X1)
        rows.append(
            {
                "Pathway": pw,
                "t_CI": t0[1],
                "p_CI": 2 * tdist.sf(abs(t0[1]), d0),
                "t_CI_adj_GD_ME": t1[1],
                "p_CI_adj_GD_ME": 2 * tdist.sf(abs(t1[1]), d1),
                "p_GD": welch_p(gd[ok][y[ok] == 1], gd[ok][y[ok] == 0]),
                "rho_CI_GD": spearmanr(ci[ok], gd[ok]).correlation,
            }
        )
    pt = pd.DataFrame(rows)
    if len(pt):
        for c in ("p_CI", "p_CI_adj_GD_ME", "p_GD"):
            pt[c.replace("p_", "q_")] = bh_adjust(pt[c].values)
        out["n_sig_CI"] = int((pt.q_CI < 0.05).sum())
        out["n_sig_CI_beyond_GD_ME"] = int((pt.q_CI_adj_GD_ME < 0.05).sum())
        out["n_sig_GD"] = int((pt.q_GD < 0.05).sum())
        out["n_sig_CI_not_GD"] = int(((pt.q_CI < 0.05) & (pt.q_GD >= 0.05)).sum())
        out["median_rho_CI_GD"] = float(pt.rho_CI_GD.median())
    return out, pt


# --------------------------------------------------------------------------- survival
def cox(df, time, event, covs):
    import statsmodels.api as sm

    d = df[[time, event] + covs].dropna()
    d = d[d[time] > 0]
    if len(d) < 30 or d[event].sum() < 10:
        return None
    X = d[covs].astype(float)
    X = (X - X.mean()) / X.std(ddof=0).replace(0, np.nan)
    X = X.dropna(axis=1)
    if X.shape[1] == 0:
        return None
    try:
        m = sm.PHReg(d[time].astype(float), X, status=d[event].astype(int), ties="efron").fit(disp=0)
    except Exception:  # noqa: BLE001
        return None
    return {
        "params": pd.Series(m.params, index=X.columns),
        "bse": pd.Series(m.bse, index=X.columns),
        "llf": float(m.llf),
        "n": int(len(d)),
        "events": int(d[event].sum()),
    }


def survival_project(key, feats, clin, purity, min_events=10):
    """clin: indexed like feats['samples'] with OS, OS.time, (PFI, PFI.time), age, stage."""
    b = feats["big"]
    d = clin.copy()
    d["CS"] = score(feats["CI"], b)
    d["GS"] = score(feats["GD"], b)
    d["purity"] = -purity if purity is not None else np.nan  # ESTIMATE score is inverse purity
    covs = ["age"]
    if d["stage"].notna().mean() >= 0.5:
        covs.append("stage")
    if d["purity"].notna().mean() >= 0.9:
        covs.append("purity")
    rows, prow = [], []
    for ep in ("OS", "PFI"):
        if ep not in d or f"{ep}.time" not in d:
            continue
        if d[ep].sum() < min_events:
            continue
        r = {
            "Project": key,
            "endpoint": ep,
            "n": int(d[[ep, f"{ep}.time"]].dropna().shape[0]),
            "events": int(d[ep].sum()),
            "covariates": "+".join(covs),
        }
        for name, terms in (
            ("CS", ["CS"]),
            ("GS", ["GS"]),
            ("CS_adj", ["CS"] + covs),
            ("GS_adj", ["GS"] + covs),
            ("CS_GS_adj", ["CS", "GS"] + covs),
        ):
            m = cox(d, f"{ep}.time", ep, terms)
            if m is None:
                continue
            r[f"logHR_{name}"] = float(m["params"].iloc[0])
            r[f"se_{name}"] = float(m["bse"].iloc[0])
            r[f"llf_{name}"] = m["llf"]
        base = cox(d, f"{ep}.time", ep, ["GS"] + covs)
        full = cox(d, f"{ep}.time", ep, ["GS", "CS"] + covs)
        if base and full and base["n"] == full["n"]:
            lr = 2 * (full["llf"] - base["llf"])
            r["LR_CS_given_GS"] = lr
            r["p_LR_CS_given_GS"] = float(chi2.sf(max(lr, 0), 1))
        rows.append(r)
        # pathway level
        Z = int_transform(feats["CI"][:, b])
        names = [n for n, k in zip(feats["names"], b) if k]
        for j, pw in enumerate(names):
            dd = d.assign(z=Z[:, j])
            m = cox(dd, f"{ep}.time", ep, ["z"] + [c for c in covs if c != "purity"])
            if m is not None:
                prow.append(
                    {"Project": key, "endpoint": ep, "Pathway": pw, "logHR": float(m["params"].iloc[0]), "se": float(m["bse"].iloc[0])}
                )
    return rows, prow


def meta_random(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    est, se = est[ok], se[ok]
    k = len(est)
    if k < 2:
        return {"k": k}
    w = 1 / se**2
    fe = np.sum(w * est) / w.sum()
    Q = np.sum(w * (est - fe) ** 2)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w**2) / w.sum()))
    wr = 1 / (se**2 + tau2)
    re = np.sum(wr * est) / wr.sum()
    sre = np.sqrt(1 / wr.sum())
    z = re / sre
    return {
        "k": k,
        "logHR": float(re),
        "se": float(sre),
        "HR": float(np.exp(re)),
        "ci_lo": float(np.exp(re - 1.96 * sre)),
        "ci_hi": float(np.exp(re + 1.96 * sre)),
        "p": float(2 * norm.sf(abs(z))),
        "tau2": float(tau2),
        "I2": float(max(0.0, (Q - (k - 1)) / Q)) if Q > 0 else 0.0,
        "n_positive": int(np.sum(est > 0)),
    }


# --------------------------------------------------------------------------- traits
def trait_association(key, feats, traits, covars, extra_covars=None):
    """Spearman and covariate-adjusted association of the canalization score with each trait."""
    b = feats["big"]
    d = traits.copy()
    d["CS"] = score(feats["CI"], b)
    d["GS"] = score(feats["GD"], b)
    rows = []
    for tr in [c for c in traits.columns if c.startswith("trait_")]:
        for sc in ("CS", "GS"):
            for adj, cv in (("none", []), ("covariates", covars), ("covariates+composition", covars + (extra_covars or []))):
                if adj != "none" and not cv:
                    continue
                if adj == "covariates+composition" and not extra_covars:
                    continue
                cols = [sc, tr] + cv
                x = d[cols].apply(pd.to_numeric, errors="coerce").dropna()
                if len(x) < 20 or x[tr].nunique() < 3:
                    continue
                if adj == "none":
                    rho, p = spearmanr(x[sc], x[tr])
                    rows.append(
                        {
                            "Cohort": key,
                            "trait": tr[6:],
                            "score": sc,
                            "adjustment": adj,
                            "n": len(x),
                            "estimate": rho,
                            "p": p,
                            "statistic": "spearman_rho",
                        }
                    )
                else:
                    Xm = np.column_stack([np.ones(len(x)), rankdata(x[tr]) / len(x)] + [x[c].values for c in cv])
                    yv = rankdata(x[sc]) / len(x)
                    beta, t, dof = _ols(yv, Xm)
                    rows.append(
                        {
                            "Cohort": key,
                            "trait": tr[6:],
                            "score": sc,
                            "adjustment": adj,
                            "n": len(x),
                            "estimate": beta[1],
                            "p": 2 * tdist.sf(abs(t[1]), dof),
                            "statistic": "rank_regression_beta",
                        }
                    )
    # pathway level, unadjusted Spearman of CI with each trait
    prow = []
    names = [n for n, k in zip(feats["names"], b) if k]
    CIb = feats["CI"][:, b]
    for tr in [c for c in traits.columns if c.startswith("trait_")]:
        t = pd.to_numeric(d[tr], errors="coerce").values
        for j, pw in enumerate(names):
            ok = np.isfinite(t) & np.isfinite(CIb[:, j])
            if ok.sum() >= 20 and len(np.unique(t[ok])) >= 3:
                r, p = spearmanr(CIb[ok, j], t[ok])
                prow.append({"Cohort": key, "trait": tr[6:], "Pathway": pw, "rho": r, "p": p})
    pt = pd.DataFrame(prow)
    if len(pt):
        pt["q"] = pt.groupby("trait")["p"].transform(lambda v: pd.Series(bh_adjust(v.values), index=v.index))
    return pd.DataFrame(rows), pt


# --------------------------------------------------------------------------- propagation
def propagation(key, feats, M, healthy, rng, n_null=1000, min_mets=3):
    """Pathway-level shift in metabolite dispersion versus the canalization shift."""
    healthy = np.asarray(healthy, bool)
    if M is None or M.shape[1] < 10:
        return None, None
    Mv = M.values.astype(float)
    mu, sd = np.nanmean(Mv[healthy], 0), np.nanstd(Mv[healthy], 0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = np.nan
    Z = (Mv - mu) / sd
    col = {c: i for i, c in enumerate(M.columns)}
    rows = []
    for k, (pw, _, _, mets) in enumerate(feats["pws"]):
        idx = [col[m] for m in mets if m in col and np.isfinite(sd[col[m]])]
        if len(idx) < min_mets:
            continue
        DM = np.nanvar(Z[:, idx], axis=1, ddof=1)
        ci, gd = feats["CI"][:, k], feats["GD"][:, k]
        rows.append(
            {
                "Pathway": pw,
                "n_mets": len(idx),
                "dCI": np.nanmean(ci[~healthy]) - np.nanmean(ci[healthy]),
                "dGD": np.nanmean(gd[~healthy]) - np.nanmean(gd[healthy]),
                "dDM": np.nanmean(DM[~healthy]) - np.nanmean(DM[healthy]),
                "rho_sample_CI_DM": spearmanr(ci, DM, nan_policy="omit").correlation,
                "rho_sample_GD_DM": spearmanr(gd, DM, nan_policy="omit").correlation,
                "idx": idx,
            }
        )
    rows = [r for r in rows if np.isfinite(r["dCI"]) and np.isfinite(r["dDM"])]
    if len(rows) < 8:
        return None, None
    t = pd.DataFrame(rows)
    obs = spearmanr(t.dCI, t.dDM).correlation
    obs_gd = spearmanr(t.dGD, t.dDM).correlation
    pool = sorted({i for r in rows for i in r["idx"]})
    null = []
    for _ in range(n_null):
        dDM = []
        for r in rows:
            idx = rng.choice(pool, len(r["idx"]), replace=False)
            DM = np.nanvar(Z[:, idx], axis=1, ddof=1)
            dDM.append(np.nanmean(DM[~healthy]) - np.nanmean(DM[healthy]))
        null.append(spearmanr(t.dCI, dDM, nan_policy="omit").correlation)
    null = np.asarray(null)
    summ = {
        "Cohort": key,
        "n_pathways": len(t),
        "rho_dCI_dDM": obs,
        "rho_dGD_dDM": obs_gd,
        "p_null_one_sided": (
            float((np.sum(null[np.isfinite(null)] >= obs) + 1) / (np.isfinite(null).sum() + 1))
            if np.isfinite(obs) and np.isfinite(null).sum() >= 100
            else np.nan
        ),
        "null_mean": float(np.nanmean(null)),
        "null_sd": float(np.nanstd(null)),
        "median_rho_sample_CI_DM": float(t.rho_sample_CI_DM.median()),
        "median_rho_sample_GD_DM": float(t.rho_sample_GD_DM.median()),
    }
    t.insert(0, "Cohort", key)
    return summ, t.drop(columns="idx")


# --------------------------------------------------------------------------- covariate-adjusted shifts
def adjusted_effects(feats, healthy, Z):
    """Per pathway (>= 3 genes and reactions): OLS of the rank-normalised CI on disease status,
    without and with the covariates in Z (samples x covariates). Coefficients are in SD units."""
    b = feats["big"]
    y = (~np.asarray(healthy, bool)).astype(float)
    CI = int_transform(feats["CI"][:, b])
    names = [n for n, k in zip(feats["names"], b) if k]
    Zv = np.asarray(Z, float)
    ok_s = np.all(np.isfinite(Zv), axis=1)
    rows = []
    for j, pw in enumerate(names):
        ok = ok_s & np.isfinite(CI[:, j])
        if ok.sum() < 20 or y[ok].sum() < 5 or (1 - y[ok]).sum() < 5:
            continue
        Zs = (Zv[ok] - Zv[ok].mean(0)) / np.where(Zv[ok].std(0) > 0, Zv[ok].std(0), 1)
        X0 = np.column_stack([np.ones(ok.sum()), y[ok]])
        b0, t0, d0 = _ols(CI[ok, j], X0)
        b1, t1, d1 = _ols(CI[ok, j], np.column_stack([X0, Zs]))
        rows.append(
            {"Pathway": pw, "beta": b0[1], "p": 2 * tdist.sf(abs(t0[1]), d0), "beta_adj": b1[1], "p_adj": 2 * tdist.sf(abs(t1[1]), d1)}
        )
    pt = pd.DataFrame(rows)
    if not len(pt):
        return {}, pt
    pt["q"], pt["q_adj"] = bh_adjust(pt.p.values), bh_adjust(pt.p_adj.values)
    summ = {
        "n_pathways": int(len(pt)),
        "median_beta": float(pt.beta.median()),
        "median_beta_adj": float(pt.beta_adj.median()),
        "n_sig": int((pt.q < 0.05).sum()),
        "n_sig_adj": int((pt.q_adj < 0.05).sum()),
        "n_positive": int((pt.beta > 0).sum()),
        "n_positive_adj": int((pt.beta_adj > 0).sum()),
        "frac_same_sign": float(np.mean(np.sign(pt.beta) == np.sign(pt.beta_adj))),
        "p_sign_adj": float(__import__("scipy.stats", fromlist=["binomtest"]).binomtest(int((pt.beta_adj > 0).sum()), len(pt), 0.5).pvalue),
    }
    return summ, pt

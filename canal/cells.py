"""Raw nuclei, read once as a stream. Two products per donor and cell class:

halves  counts summed over two random disjoint halves of the nuclei (all genes). Covariances between halves are free
        of the noise of sampling nuclei and molecules, so budgets no longer depend on depth.
noise   the cell-to-cell law for isozymes. With u = counts / library and a = sum of the isozymes,
            CV^2(a) = [ sum_i Var(u_i) + sum_{i != j} Cov(u_i, u_j) ] / mean(a)^2
        the second term is the coordination of isozymes between single nuclei. Molecule sampling does not bias a
        covariance of two different genes except for the small multinomial term, which is added back.
        Computed within donor x class x subtype, for real reactions and for expression-matched pseudo-reactions.
"""

import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import stats as S

SCALE = 1e4


class Plan:
    """Rules (gene index lists) and pseudo maps of one gene list; maps are matched on class mean expression."""

    def __init__(self, genes, rules, exclude, class_mean, n_maps, seed, max_genes=40):
        self.genes = np.array(genes)
        pos = {}
        for i, g in enumerate(genes):
            pos.setdefault(g, i)
        self.rules = [
            r["rule"] for r in rules if r["kind"] == "isozymes" and len(r["genes"]) <= max_genes and all(g in pos for g in r["genes"])
        ]
        rg = [[pos[g] for g in r["genes"]] for r in rules if r["rule"] in set(self.rules)]
        flat = np.array(sorted({x for r in rg for x in r}), int)
        back = {g: k for k, g in enumerate(flat)}
        pool = np.array([i for i, g in enumerate(genes) if g not in exclude], int)
        self.masks = {}
        for c, mean in class_mean.items():
            rng = np.random.default_rng([seed, sum(map(ord, c))])
            p = pool[mean[pool] > 0]
            maps = [flat]
            if len(p) > 50:
                maps += list(S.pseudo_maps(mean, mean, flat, p, None, n_maps, rng, k=min(60, len(p))))
            sets = [np.array([m[back[g]] for g in r]) for m in maps for r in rg]
            use = np.unique(np.concatenate(sets))
            at = {g: k for k, g in enumerate(use)}
            rows = np.concatenate([[at[g] for g in s] for s in sets])
            cols = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
            self.masks[c] = (use, sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(use), len(sets))), len(maps))


def chunk_moments(C, lib, cls, stratum, plan):
    """C cells x genes (CSR counts). Additive sums per stratum: {class: (stratum ids, dict of arrays)}."""
    out = {}
    for c in pd.unique(cls):
        if c not in plan.masks:
            continue
        ix = np.where((cls == c) & (lib > 0))[0]
        if not len(ix):
            continue
        use, mask, _ = plan.masks[c]
        U = C[ix][:, use].astype(np.float64)
        w = 1.0 / lib[ix]
        U = sp.diags(w * SCALE) @ U
        A = (U @ mask).tocsr()
        st, code = np.unique(stratum[ix], return_inverse=True)
        G = sp.csr_matrix((np.ones(len(ix)), (code, np.arange(len(ix)))), shape=(len(st), len(ix)))
        U2, A2 = U.copy(), A.copy()
        U2.data **= 2
        A2.data **= 2
        out[c] = (
            st,
            {
                "n": np.asarray(G.sum(1)).ravel(),
                "sa": (G @ A).toarray().astype(np.float64),
                "saa": (G @ A2).toarray().astype(np.float64),
                "sg": (G @ U).toarray().astype(np.float64),
                "sg2": (G @ U2).toarray().astype(np.float64),
                "inv": np.asarray(G @ w).ravel(),
            },
        )
    return out


class Accumulator:
    def __init__(self):
        self.d = {}

    def add(self, part):
        for c, (st, m) in part.items():
            for i, s in enumerate(st):
                k = (c, s)
                if k in self.d:
                    for f in m:
                        self.d[k][f] = self.d[k][f] + m[f][i]
                else:
                    self.d[k] = {f: np.array(m[f][i], copy=True) for f in m}

    def coordination(self, plan, min_cells=30, min_mean=0.02):
        """Per (class, donor): df-weighted mean over strata of the coordination and own-noise terms, rules x maps."""
        acc = {}
        for (c, s), m in self.d.items():
            n = float(m["n"])
            if n < min_cells:
                continue
            _, mask, nm = plan.masks[c]
            mu = m["sa"] / n
            va = (m["saa"] - n * mu**2) / (n - 1)
            mg = m["sg"] / n
            vg = (m["sg2"] - n * mg**2) / (n - 1)
            vs = np.asarray(mask.T @ vg).ravel()
            pp = mu**2 - np.asarray(mask.T @ (mg**2)).ravel()
            cross = va - vs + pp * (m["inv"] / n)  # multinomial correction: + sum_{i!=j} p_i p_j E[1/library]
            own = vs - mu * SCALE * (m["inv"] / n)  # Poisson part of the own variances removed
            ok = mu >= min_mean
            with np.errstate(invalid="ignore", divide="ignore"):
                x, y = np.where(ok, cross / mu**2, np.nan), np.where(ok, own / mu**2, np.nan)
            donor = s.split("||")[0]
            a = acc.setdefault((c, donor), [np.zeros(len(mu)), np.zeros(len(mu)), np.zeros(len(mu)), 0.0])
            f = np.isfinite(x)
            a[0][f] += (n - 1) * x[f]
            a[1][f] += (n - 1) * y[f]
            a[2][f] += n - 1
            a[3] += n
        out = {}
        for (c, donor), (x, y, w, n) in acc.items():
            nm = plan.masks[c][2]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[(c, donor)] = ((x / np.where(w > 0, w, np.nan)).reshape(nm, -1), (y / np.where(w > 0, w, np.nan)).reshape(nm, -1), n)
        return out


# ------------------------------------------------------------------ readers
def _dec(a):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])


class H5Seurat:
    """ROSMAP objects (SeuratDisk layout; counts are genes x cells, compressed by cell)."""

    def __init__(self, path):
        import h5py

        self.path = path
        with h5py.File(path, "r") as h:
            self.g = next(c for c in ("assays/RNA/counts", "assays/RNA/layers/counts", "assays/RNA/data") if c in h and "indptr" in h[c])
            self.genes = _dec(
                next(h[c] for c in ("assays/RNA/features", self.g + "/features", "assays/RNA/meta.features/_index") if c in h)[:]
            )
            self.cells = _dec(next(h[c] for c in ("cell.names", "meta.data/_index") if c in h)[:])
            self.indptr = h[self.g + "/indptr"][:].astype(np.int64)
        if len(self.indptr) != len(self.cells) + 1:
            raise ValueError("count matrix is not compressed by cell")

    def read(self, a, b):
        import h5py

        with h5py.File(self.path, "r") as h:
            s, e = self.indptr[a], self.indptr[b]
            return sp.csr_matrix(
                (h[self.g + "/data"][s:e].astype(np.float64), h[self.g + "/indices"][s:e].astype(np.int64), self.indptr[a : b + 1] - s),
                shape=(b - a, len(self.genes)),
            )


class H5ad:
    """SEA-AD objects (cells x genes, any AnnData layout)."""

    def __init__(self, path):
        import h5py
        from infoflow import seaad as SA

        self.path = path
        with h5py.File(path, "r") as f:
            self.loc, _ = SA.counts_location(f)
            self.genes = np.array(SA.gene_names(f, self.loc)[0])
            self.obs, _ = SA.obs_frame(f)
            node = f[self.loc]
            self.dense = isinstance(node, h5py.Dataset)
            self.shape = SA._shape(node)
            enc = "" if self.dense else SA._str(node.attrs.get("encoding-type", "csr_matrix"))
            self.full = None
            if self.dense:
                self.full = sp.csr_matrix(np.asarray(node[...], float))
            elif "csc" in enc:
                self.full = sp.csc_matrix(
                    (node["data"][...].astype(float), node["indices"][...], node["indptr"][...]), shape=self.shape
                ).tocsr()
            else:
                self.indptr = node["indptr"][:].astype(np.int64)
        self.cells = np.arange(self.shape[0]).astype(str)

    def read(self, a, b):
        if self.full is not None:
            return self.full[a:b]
        import h5py

        with h5py.File(self.path, "r") as f:
            node, s, e = f[self.loc], self.indptr[a], self.indptr[b]
            return sp.csr_matrix(
                (node["data"][s:e].astype(np.float64), node["indices"][s:e].astype(np.int64), self.indptr[a : b + 1] - s),
                shape=(b - a, self.shape[1]),
            )


# ------------------------------------------------------------------ one file
def class_means(reader, cls, chunk=2000, n_chunks=12):
    """Mean normalized expression per class from evenly spaced blocks."""
    n = len(cls)
    starts = np.unique(np.linspace(0, max(0, n - chunk), n_chunks).astype(int))
    tot, cnt = {}, {}
    done = 0
    for a in starts:
        a = max(a, done)
        b = min(n, a + chunk)
        if b <= a:
            continue
        done = b
        C = reader.read(a, b)
        lib = np.asarray(C.sum(1)).ravel()
        for c in pd.unique(cls[a:b]):
            if c is None:
                continue
            ix = np.where((cls[a:b] == c) & (lib > 0))[0]
            if len(ix):
                tot[c] = tot.get(c, 0) + np.asarray((sp.diags(SCALE / lib[ix]) @ C[ix]).sum(0)).ravel()
                cnt[c] = cnt.get(c, 0) + len(ix)
    return {c: tot[c] / cnt[c] for c in tot}


_CTX = {}


def _chunk(ab):
    r, cls, donor, strat, half, plan, groups = (_CTX[k] for k in ("reader", "cls", "donor", "strat", "half", "plan", "groups"))
    a, b = ab
    C = r.read(a, b)
    lib = np.asarray(C.sum(1)).ravel()
    c = cls[a:b]
    keep = np.array([x is not None for x in c])
    code = groups[a:b]
    G = sp.csr_matrix((np.ones(keep.sum()), (code[keep] * 2 + half[a:b][keep], np.where(keep)[0])), shape=(_CTX["n_groups"] * 2, b - a))
    H = (G @ C).tocsr()
    n = np.asarray(G.sum(1)).ravel()
    return H, n, chunk_moments(C, lib, c, strat[a:b], plan)


def process(reader, cls, donor, subtype, rules, exclude, sym, out_npz, seed, workers=1, chunk=4000, n_maps=5):
    """cls: class per cell or None; donor: str per cell; subtype: str per cell (or None)."""
    import multiprocessing as mp

    genes = [sym(g) or str(g).upper() for g in reader.genes]
    rng = np.random.default_rng(seed)
    n = len(cls)
    strat = np.array([f"{d}||{s}" for d, s in zip(donor, subtype if subtype is not None else ["all"] * n)], dtype=object)
    plan = Plan(genes, rules, exclude, class_means(reader, cls), n_maps, seed)
    key = pd.Series([f"{d}|{c}" for d, c in zip(donor, cls)])
    groups, names = pd.factorize(key)
    _CTX.update(
        reader=reader,
        cls=cls,
        donor=donor,
        strat=strat.astype(str),
        half=rng.integers(0, 2, n),
        plan=plan,
        groups=groups,
        n_groups=len(names),
    )
    jobs = [(a, min(n, a + chunk)) for a in range(0, n, chunk)]
    H, cnt, acc = None, 0, Accumulator()
    it = map(_chunk, jobs)
    pool = None
    if workers > 1 and len(jobs) > 1:
        pool = mp.get_context("fork").Pool(min(workers, len(jobs)))
        it = pool.imap_unordered(_chunk, jobs)
    for h, k, m in it:
        H = h if H is None else H + h
        cnt = cnt + k
        acc.add(m)
    if pool:
        pool.close()
        pool.join()
    H = H.tocsr()
    good = np.array([not x.endswith("|None") for x in names])
    gi = np.where(good)[0]
    co = acc.coordination(plan)
    keys = sorted(co)
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    tmp = out_npz[:-4] + ".tmp.npz"
    np.savez_compressed(
        tmp,
        genes=np.array(genes, dtype=str),
        groups=np.array(names[good], dtype=str),
        A=H[gi * 2].toarray().astype(np.float32),
        B=H[gi * 2 + 1].toarray().astype(np.float32),
        nA=np.asarray(cnt)[gi * 2],
        nB=np.asarray(cnt)[gi * 2 + 1],
        rules=np.array(plan.rules, dtype=str),
        ckeys=np.array([f"{d}|{c}" for c, d in keys], dtype=str),
        coord=np.array([_pad(co[k][0], n_maps + 1) for k in keys], np.float32),
        own=np.array([_pad(co[k][1], n_maps + 1) for k in keys], np.float32),
        cn=np.array([co[k][2] for k in keys], float),
    )
    os.replace(tmp, out_npz)
    return {"n_cells": n, "n_used": int(sum(c is not None for c in cls)), "n_groups": int(good.sum()), "n_rules": len(plan.rules)}


def _pad(x, k):
    return x if x.shape[0] == k else np.vstack([x, np.full((k - x.shape[0], x.shape[1]), np.nan)])


# ------------------------------------------------------------------ collect and test
def load(paths):
    """Halves {class: (A, B, nuclei)} (donors x genes) and per-rule coordination {class: donors -> values}, files pooled."""
    parts, coord = {}, {}
    for p in paths:
        z = np.load(p, allow_pickle=False)
        genes = pd.Index(z["genes"].astype(str))
        rules, C, O, cn = z["rules"].astype(str), z["coord"], z["own"], z["cn"]
        for i, k in enumerate(z["ckeys"].astype(str)):
            d, c = k.rsplit("|", 1)
            coord.setdefault(c, {}).setdefault(d, []).append((rules, C[i], O[i], float(cn[i])))
        lab = pd.MultiIndex.from_tuples([tuple(g.rsplit("|", 1)) for g in z["groups"].astype(str)], names=["donor", "cls"])
        for h in "AB":
            df = pd.DataFrame(z[h], index=lab, columns=genes)
            if genes.has_duplicates:
                df = df.T.groupby(level=0).sum().T
            n = pd.Series(z["n" + h], index=lab)
            for c in sorted(set(lab.get_level_values("cls"))):
                parts.setdefault((c, h), []).append((df.xs(c, level="cls"), n.xs(c, level="cls")))
    out = {}
    for (c, h), lst in parts.items():
        X = lst[0][0] if len(lst) == 1 else pd.concat([x for x, _ in lst]).fillna(0)
        n = pd.concat([x for _, x in lst])
        out.setdefault(c, {})[h] = X.groupby(level=0).sum().astype("float64")
        out[c]["n" + h] = n.groupby(level=0).sum()
    return out, coord


def coord_matrix(dd):
    """donors x rules x maps, weighted over files by nuclei."""
    rules = sorted({r for lst in dd.values() for x in lst for r in x[0]})
    at = {r: i for i, r in enumerate(rules)}
    k = next(iter(dd.values()))[0][1].shape[0]
    donors = sorted(dd)
    C, O = np.full((len(donors), len(rules), k), np.nan), np.full((len(donors), len(rules), k), np.nan)
    for i, d in enumerate(donors):
        s, o, w = np.zeros((len(rules), k)), np.zeros((len(rules), k)), np.zeros((len(rules), k))
        for rl, c, ow, n in dd[d]:
            ix = np.array([at[r] for r in rl], int)
            f = np.isfinite(c.T)
            s[ix] += np.where(f, c.T, 0) * n
            o[ix] += np.where(f, ow.T, 0) * n
            w[ix] += f * n
        with np.errstate(invalid="ignore", divide="ignore"):
            C[i], O[i] = s / np.where(w > 0, w, np.nan), o / np.where(w > 0, w, np.nan)
    return donors, rules, C, O

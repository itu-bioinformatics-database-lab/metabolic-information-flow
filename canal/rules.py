"""GPR rules on gene symbols: parsing, logical simplification, compiled evaluation."""

import re
from collections import defaultdict

import numpy as np

from infoflow.recon import parse_gpr


# ------------------------------------------------------------------ simplification
def _leafset(n):
    return frozenset([n[1]]) if n[0] == "g" else frozenset().union(*[_leafset(c) for c in n[1]])


def _simple(n, op):
    """n is a leaf, or op(leaf, leaf, ...)"""
    return n[0] == "g" or (n[0] == op and all(c[0] == "g" for c in n[1]))


def canon(n):
    return n[1] if n[0] == "g" else n[0] + "(" + ",".join(sorted(canon(c) for c in n[1])) + ")"


def simplify(node, key, measured):
    """Leaves -> gene symbols; unmeasured genes dropped; nested equal operators flattened; duplicated
    branches removed; absorption, A or (A and B) = A and A and (A or B) = A."""
    if node is None or node == "MALFORMED":
        return None
    if node[0] == "g":
        s = key(node[1])
        return ("g", s) if s is not None and s in measured else None
    op = node[0]
    kids, seen = [], set()
    for c in node[1]:
        c = simplify(c, key, measured)
        if c is None:
            continue
        for d in (c[1] if c[0] == op else [c]):
            k = canon(d)
            if k not in seen:
                seen.add(k)
                kids.append(d)
    inner = "and" if op == "or" else "or"
    if len(kids) > 1:
        ls = [_leafset(k) if _simple(k, inner) else None for k in kids]
        kids = [
            k
            for i, k in enumerate(kids)
            if ls[i] is None or not any(j != i and ls[j] is not None and ls[j] < ls[i] for j in range(len(kids)))
        ]
    if not kids:
        return None
    return kids[0] if len(kids) == 1 else (op, kids)


def kind(n):
    if n[0] == "g":
        return "single"
    if all(c[0] == "g" for c in n[1]):
        return "isozymes" if n[0] == "or" else "complex"
    return "isozymes_of_complexes" if n[0] == "or" else "complex_with_isozymes"


# ------------------------------------------------------------------ networks
class Network:
    """reactions: {rid: dict(tree over raw ids, subsystem, mets {id: stoich})}; key: raw id -> symbol or None"""

    def __init__(self, name, reactions, key, currency_base=(), base=lambda m: m):
        self.name, self.rx, self.key = name, reactions, key
        self.currency, self.base = set(currency_base), base

    def rules(self, measured):
        by = {}
        for rid, r in self.rx.items():
            t = simplify(r["tree"], self.key, measured)
            if t is None:
                continue
            by.setdefault(canon(t), [t, []])[1].append(rid)
        out = []
        for k in sorted(by):
            t, rids = by[k]
            subs = [self.rx[r]["subsystem"] for r in rids if self.rx[r]["subsystem"]]
            out.append(
                {
                    "rule": k,
                    "tree": t,
                    "kind": kind(t),
                    "genes": sorted(_leafset(t)),
                    "rxns": rids,
                    "subsystem": max(sorted(set(subs)), key=subs.count) if subs else "",
                }
            )
        return out

    def topology(self):
        """Per reaction: is it the only producer or the only consumer of a (non-currency) metabolite,
        and the smallest number of reactions that share one of its metabolites."""
        prod, cons, deg = defaultdict(set), defaultdict(set), defaultdict(set)
        for rid, r in self.rx.items():
            rev = r.get("rev", False)
            for m, s in r["mets"].items():
                if self.base(m) in self.currency:
                    continue
                deg[m].add(rid)
                if s > 0 or rev:
                    prod[m].add(rid)
                if s < 0 or rev:
                    cons[m].add(rid)
        out = {}
        for rid, r in self.rx.items():
            ms = [m for m in r["mets"] if self.base(m) not in self.currency]
            choke = any((r["mets"][m] > 0 and prod[m] == {rid}) or (r["mets"][m] < 0 and cons[m] == {rid}) for m in ms)
            out[rid] = {"choke": bool(choke), "min_deg": min((len(deg[m]) for m in ms), default=0), "n_mets": len(ms)}
        return out


def from_recon(recon, resolver=None):
    from infoflow.recon import CURRENCY_BASE_IDS, metab_base

    ez2sym = {v: k for k, v in getattr(resolver, "sym_entrez", {}).items()} if resolver else {}
    memo = {}

    def key(gid):
        if gid not in memo:
            s = recon.gene_symbol.get(gid, gid.split("_")[0].upper())
            m = re.match(r"^(\d+)", gid)
            if m and m.group(1) in ez2sym:
                s = ez2sym[m.group(1)]
            elif resolver is not None and s not in resolver.approved:
                s = resolver.alias.get(s, s)
            memo[gid] = s
        return memo[gid]

    lb = {str(r["id"]): (r.get("lower_bound", 0) or 0, r.get("upper_bound", 0) or 0) for r in recon.reactions}
    rx = {
        rid: {
            "tree": recon.parsed_gpr(rid),
            "subsystem": recon.rxn_subsystem[rid],
            "mets": recon.rxn_mets[rid],
            "rev": lb[rid][0] < 0 < lb[rid][1],
        }
        for rid in recon.rxn_ids
    }
    return Network("Recon3D", rx, key, CURRENCY_BASE_IDS, metab_base)


HUMAN1_CURRENCY = {
    "MAM02040",
    "MAM02039",
    "MAM01371",
    "MAM01285",
    "MAM01334",
    "MAM02552",
    "MAM02553",
    "MAM02554",
    "MAM02555",
    "MAM01596",
    "MAM02630",
    "MAM02751",
    "MAM02759",
    "MAM01597",
    "MAM02579",
    "MAM02519",
    "MAM02200",
    "MAM01802",
    "MAM01803",
    "MAM02026",
    "MAM01948",
}


def from_human_gem(path, ens2sym=None):
    """Minimal reader of the reactions block of Human-GEM.yml (its layout is fixed, one field per line)."""
    rx, cur, mode = {}, None, None
    inside = False
    for line in open(path, encoding="utf-8"):
        if line.startswith("- "):
            inside = line.startswith("- reactions")
            continue
        if not inside:
            continue
        s = line.rstrip("\n")
        if s.startswith("  - !!omap"):
            cur, mode = {"gpr": "", "subsystem": "", "mets": {}, "lb": 0.0, "ub": 0.0}, None
            continue
        if cur is None:
            continue
        m = re.match(r"^    - (\w+):\s*(.*)$", s)
        if m:
            k, v = m.group(1), m.group(2).strip().strip('"')
            mode = k
            if k == "id":
                rx[v] = cur
            elif k == "gene_reaction_rule":
                cur["gpr"] = v
            elif k in ("lower_bound", "upper_bound"):
                cur["lb" if k[0] == "l" else "ub"] = float(v)
            elif k == "subsystem" and v:
                cur["subsystem"] = v
            continue
        m = re.match(r"^      - (.+)$", s)
        if m and mode == "metabolites":
            a, b = m.group(1).rsplit(":", 1)
            cur["mets"][a.strip()] = float(b)
        elif m and mode == "subsystem" and not cur["subsystem"]:
            cur["subsystem"] = m.group(1).strip().strip('"')
        elif mode == "gene_reaction_rule" and s.startswith("       "):
            cur["gpr"] += " " + s.strip().strip('"')
    for r in rx.values():
        try:
            r["tree"] = parse_gpr(r["gpr"])
        except ValueError:
            r["tree"] = None
        r["rev"] = r["lb"] < 0 < r["ub"]
    key = (lambda g: ens2sym.get(g.upper())) if ens2sym else (lambda g: g)
    return Network("Human-GEM", rx, key, HUMAN1_CURRENCY, lambda m: m[:-1])


# ------------------------------------------------------------------ compiled evaluation
class Compiled:
    """Evaluates every rule at once. Rows 0..G-1 of the value matrix are genes, later rows internal nodes."""

    def __init__(self, rules, genes):
        self.rules, self.genes = rules, list(genes)
        self.gidx = {g: i for i, g in enumerate(self.genes)}
        G = len(self.genes)
        nodes = []  # (height, op, children ids, rule)

        def add(n, r):
            if n[0] == "g":
                return self.gidx[n[1]], 0
            ch = [add(c, r) for c in n[1]]
            h = 1 + max(x[1] for x in ch)
            nodes.append([h, n[0], [x[0] for x in ch], r])
            return ("n", len(nodes) - 1), h

        roots = [add(r["tree"], i)[0] for i, r in enumerate(rules)]
        order = sorted(range(len(nodes)), key=lambda i: (nodes[i][0], nodes[i][1], i))
        new = {old: G + k for k, old in enumerate(order)}

        def fix(x):
            return new[x[1]] if isinstance(x, tuple) else x

        self.G, self.N = G, G + len(nodes)
        self.root = np.array([fix(x) for x in roots], int)
        self.blocks = []
        self.node_rule = np.zeros(len(nodes), int)
        groups = defaultdict(list)
        for old in order:
            groups[(nodes[old][0], nodes[old][1])].append(old)
        for h, op in sorted(groups):
            olds = groups[(h, op)]
            ch = [[fix(c) for c in nodes[o][2]] for o in olds]
            size = np.array([len(c) for c in ch])
            self.blocks.append(
                {
                    "op": op,
                    "first": new[olds[0]],
                    "n": len(olds),
                    "child": np.concatenate([np.array(c, int) for c in ch]),
                    "start": np.concatenate([[0], np.cumsum(size)[:-1]]).astype(int),
                    "size": size,
                }
            )
            for o in olds:
                self.node_rule[new[o] - G] = nodes[o][3]
        # routes: children of a root 'or'
        self.or_root = np.array([r["tree"][0] == "or" for r in rules])
        pos = {}
        for b in self.blocks:
            if b["op"] == "or":
                for k in range(b["n"]):
                    pos[b["first"] + k] = b["child"][b["start"][k] : b["start"][k] + b["size"][k]]
        self.or_rules = np.where(self.or_root)[0]
        routes = [pos[self.root[i]] for i in self.or_rules]
        self.route_child = np.concatenate(routes) if routes else np.zeros(0, int)
        self.route_size = np.array([len(x) for x in routes], int)
        self.route_start = np.concatenate([[0], np.cumsum(self.route_size)[:-1]]).astype(int) if routes else np.zeros(0, int)
        self.route_rule = np.repeat(self.or_rules, self.route_size)

    def values(self, L, and_rule="min"):
        """L: genes x samples, linear capacity -> all node values (N x samples)."""
        V = np.empty((self.N, L.shape[1]))
        V[: self.G] = L
        for b in self.blocks:
            X = V[b["child"]]
            if b["op"] == "or":
                Y = np.add.reduceat(X, b["start"], axis=0)
            elif and_rule == "min":
                Y = np.minimum.reduceat(X, b["start"], axis=0)
            else:  # geometric mean of (x + 1), minus 1
                Y = np.exp(np.add.reduceat(np.log1p(X), b["start"], axis=0) / b["size"][:, None]) - 1
            V[b["first"] : b["first"] + b["n"]] = Y
        return V

    def activity(self, L, and_rule="min"):
        return self.values(L, and_rule)[self.root]

    def leaf_variance(self, m, s2):
        """Capacity-weighted mean of gene quantities s2 per rule. m: node means (N,); s2: (G,).
        Weights go down the tree: by capacity share under 'or', equally under 'and'."""
        W = np.zeros(self.N)
        out = np.zeros(len(self.rules))
        internal = self.root >= self.G
        W[self.root[internal]] = 1.0
        out[~internal] = s2[self.root[~internal]]
        for b in reversed(self.blocks):
            par = np.repeat(np.arange(b["first"], b["first"] + b["n"]), b["size"])
            if b["op"] == "or":
                den = np.add.reduceat(m[b["child"]], b["start"])
                share = np.where(
                    np.repeat(den, b["size"]) > 0,
                    m[b["child"]] / np.maximum(np.repeat(den, b["size"]), 1e-300),
                    1 / np.repeat(b["size"], b["size"]),
                )
            else:
                share = 1.0 / np.repeat(b["size"], b["size"])
            w = W[par] * share
            leaf = b["child"] < self.G
            np.add.at(out, self.node_rule[par[leaf] - self.G], w[leaf] * s2[b["child"][leaf]])
            W[b["child"][~leaf]] = w[~leaf]
        return out

    def route_entropy(self, V):
        """Entropy (bits) of capacity shares over routes for the rules in self.or_rules (rows) and each sample;
        also the total capacity and the largest share."""
        X = V[self.route_child]
        T = np.add.reduceat(X, self.route_start, axis=0)
        P = X / np.maximum(np.repeat(T, self.route_size, axis=0), 1e-300)
        H = -np.add.reduceat(np.where(P > 0, P * np.log2(np.maximum(P, 1e-300)), 0.0), self.route_start, axis=0)
        H = np.where(T > 0, H, np.nan)
        return H, T, np.maximum.reduceat(P, self.route_start, axis=0)

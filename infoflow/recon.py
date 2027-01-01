"""Recon3D JSON parsing, GPR parsing/evaluation and network construction.

Recon3D is read directly from its JSON export (no cobrapy or solver needed);
reactions, GPR rules, genes, metabolites and subsystems are identical to the
COBRA representation.
"""

import json
import re
from collections import defaultdict

import networkx as nx
import numpy as np

from .utils import LOG

CURRENCY_BASE_IDS = [
    "h2o",
    "h",
    "atp",
    "adp",
    "amp",
    "nad",
    "nadh",
    "nadp",
    "nadph",
    "co2",
    "o2",
    "pi",
    "ppi",
    "coa",
    "nh4",
    "na1",
    "k",
    "cl",
    "fad",
    "fadh2",
    "gtp",
    "gdp",
    "utp",
    "udp",
    "ctp",
    "cdp",
    "h2o2",
    "hco3",
    "so4",
    "fe2",
    "fe3",
    "ca2",
    "mg2",
    "zn2",
    "cu2",
    "i",
    "o2s",
]


def metab_base(mid):
    return mid.rsplit("_", 1)[0] if "_" in mid else mid


class Recon:
    """Lightweight Recon3D model."""

    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.path = path
        self.genes = data.get("genes", [])
        self.reactions = data.get("reactions", [])
        self.metabolites = data.get("metabolites", [])
        LOG.info("Recon3D: %d genes, %d reactions, %d metabolites", len(self.genes), len(self.reactions), len(self.metabolites))

        # ---- genes ---------------------------------------------------------
        self.gene_ids = [str(g.get("id", "")) for g in self.genes]
        self.gene_symbol = {}  # recon gene id -> SYMBOL
        self.symbol_first_id = {}  # SYMBOL -> first recon gene id
        self.symbol_all_ids = defaultdict(list)
        self.entrez_to_symbol = {}
        for g in self.genes:
            gid = str(g.get("id", ""))
            gname = str(g.get("name", "") or "")
            sym = gname.strip().upper() if gname.strip() else gid.split("_")[0].upper()
            if not sym or sym == "NONE":
                sym = gid.split("_")[0].upper()
            self.gene_symbol[gid] = sym
            self.symbol_first_id.setdefault(sym, gid)
            self.symbol_all_ids[sym].append(gid)
            m = re.match(r"^(\d+)", gid)
            if m:
                self.entrez_to_symbol.setdefault(m.group(1), sym)
        self.recon_symbols = set(self.symbol_first_id)

        # ---- reactions -----------------------------------------------------
        self.rxn_ids = []
        self.rxn_gpr = {}
        self.rxn_subsystem = {}
        self.rxn_mets = {}
        self.rxn_genes = {}
        for r in self.reactions:
            rid = str(r["id"])
            self.rxn_ids.append(rid)
            gpr = r.get("gene_reaction_rule", "") or ""
            self.rxn_gpr[rid] = gpr
            ss = r.get("subsystem", "")
            if isinstance(ss, list):
                ss = ss[0] if ss else ""
            self.rxn_subsystem[rid] = str(ss).strip() if ss else ""
            self.rxn_mets[rid] = {str(k): float(v) for k, v in (r.get("metabolites") or {}).items()}
            self.rxn_genes[rid] = gpr_tokens(gpr)
        self.rxn_index = {r: i for i, r in enumerate(self.rxn_ids)}

        # ---- metabolites ---------------------------------------------------
        self.met_ids = [str(m["id"]) for m in self.metabolites]
        self.met_set = set(self.met_ids)
        self.met_name = {str(m["id"]): str(m.get("name", "") or "") for m in self.metabolites}
        self.met_rxns = defaultdict(list)
        for rid, mets in self.rxn_mets.items():
            for mid in mets:
                self.met_rxns[mid].append(rid)
        # name.lower().strip() -> id (last occurrence wins)
        self.met_name_lookup = {}
        for m in self.metabolites:
            nm = str(m.get("name", "") or "").lower().strip()
            if nm:
                self.met_name_lookup[nm] = str(m["id"])
        self.annotation_lookup = {}
        for m in self.metabolites:
            base = metab_base(str(m["id"]))
            ann = m.get("annotation") or {}
            items = []
            if isinstance(ann, dict):
                items = list(ann.items())
            elif isinstance(ann, list):
                items = [tuple(x) for x in ann if isinstance(x, (list, tuple)) and len(x) == 2]
            for db, ids in items:
                ids = ids if isinstance(ids, list) else [ids]
                for i in ids:
                    s = str(i).strip().lower()
                    if s:
                        self.annotation_lookup[s] = base
                        if ":" in s:
                            self.annotation_lookup[s.split(":")[-1].strip()] = base
        self.base_compartments = defaultdict(list)
        for mid in self.met_ids:
            if "_" in mid:
                b, c = mid.rsplit("_", 1)
                self.base_compartments[b].append("_" + c)
            else:
                self.base_compartments[mid].append("")

        # ---- pathways: Recon3D subsystems ----
        self.pathway_rxns = defaultdict(list)
        for rid in self.rxn_ids:
            ss = self.rxn_subsystem[rid]
            if ss:
                self.pathway_rxns[ss].append(rid)
        LOG.info("Recon3D: %d gene symbols, %d subsystems", len(self.recon_symbols), len(self.pathway_rxns))

        self._parsed = {}

    def best_compartment(self, base_id):
        """Preferred compartment for a metabolite name."""
        avail = self.base_compartments.get(base_id, [])
        for p in ["_c", "_m", "_l", "_r", "_e", "_x", "_n", "_g"]:
            if p in avail:
                return f"{base_id}{p}"
        return f"{base_id}{avail[0]}" if avail else base_id

    def parsed_gpr(self, rid):
        if rid not in self._parsed:
            try:
                self._parsed[rid] = parse_gpr(self.rxn_gpr[rid])
            except ValueError:
                LOG.warning("Malformed GPR for %s: %r", rid, self.rxn_gpr[rid])
                self._parsed[rid] = "MALFORMED"
        return self._parsed[rid]

    def gene_key(self, gid):
        """Gene-level key of a recon gene id (all transcripts of a gene share it)."""
        return self.gene_symbol.get(gid, gid.split("_")[0].upper())


# ---------------------------------------------------------------------------
# GPR parsing
# ---------------------------------------------------------------------------
def gpr_tokens(rule):
    if not rule:
        return []
    toks = rule.replace("(", " ( ").replace(")", " ) ").split()
    return sorted({t for t in toks if t.lower() not in ("and", "or", "(", ")")})


def parse_gpr(rule):
    """Parse a GPR string into a tree. AND binds tighter than OR (as Python &/|
    in the reference evaluator). Returns None for an empty rule."""
    if not rule or not str(rule).strip():
        return None
    toks = str(rule).replace("(", " ( ").replace(")", " ) ").split()
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        t = toks[pos[0]]
        pos[0] += 1
        return t

    def expr():
        children = [term()]
        while peek() is not None and peek().lower() == "or":
            take()
            children.append(term())
        return children[0] if len(children) == 1 else ("or", children)

    def term():
        children = [factor()]
        while peek() is not None and peek().lower() == "and":
            take()
            children.append(factor())
        return children[0] if len(children) == 1 else ("and", children)

    def factor():
        t = peek()
        if t is None:
            raise ValueError("unexpected end")
        if t == "(":
            take()
            node = expr()
            if peek() != ")":
                raise ValueError("missing )")
            take()
            return node
        if t == ")" or t.lower() in ("and", "or"):
            raise ValueError(f"unexpected token {t}")
        take()
        return ("g", t)

    tree = expr()
    if pos[0] != len(toks):
        raise ValueError("trailing tokens")
    return tree


AGGREGATORS = {
    "min": lambda a: np.min(a, axis=0),
    "sum": lambda a: np.sum(a, axis=0),
    "mean": lambda a: np.mean(a, axis=0),
    "max": lambda a: np.max(a, axis=0),
    "geomean": lambda a: np.exp(np.mean(np.log(np.clip(a, 1e-12, None)), axis=0)),
}
RULES = {
    "minsum": ("min", "sum"),  # V0: AND=min, OR=sum
    "meanmax": ("mean", "max"),
    "geomeanmean": ("geomean", "mean"),
}


def _canon(node):
    if node[0] == "g":
        return node[1]
    return node[0] + "(" + ",".join(sorted(_canon(c) for c in node[1])) + ")"


def compute_ras(recon, n_samples, leaf_values, mode="original", rule="minsum"):
    """Reaction Activity Score matrix (n_samples x n_reactions).

    mode="original": exact replication of GPRContinuousEvaluator: each GPR
        token is looked up by recon gene id in `leaf_values`; missing tokens
        contribute 0.0; empty or malformed rules give 0.0.
    mode="gene_level": tokens are collapsed to their gene (all transcripts of
        a gene receive its expression); unmeasured genes are dropped from the
        rule; identical OR branches are de-duplicated; reactions with no
        measured gene are NaN (excluded downstream).
    `leaf_values`: dict key -> 1-D float array (length n_samples). For
        "original" keys are recon gene ids; for "gene_level" keys are symbols.
    """
    and_name, or_name = RULES[rule]
    f_and, f_or = AGGREGATORS[and_name], AGGREGATORS[or_name]
    zeros = np.zeros(n_samples)
    out = np.zeros((n_samples, len(recon.rxn_ids)), dtype=float)

    if mode == "original":

        def ev(node):
            if node[0] == "g":
                return leaf_values.get(node[1], zeros)
            vals = np.vstack([ev(c) for c in node[1]])
            return f_and(vals) if node[0] == "and" else f_or(vals)

        for j, rid in enumerate(recon.rxn_ids):
            tree = recon.parsed_gpr(rid)
            if tree is None or tree == "MALFORMED":
                continue
            out[:, j] = ev(tree)
        return out

    if mode != "gene_level":
        raise ValueError(mode)

    def evg(node):
        if node[0] == "g":
            return leaf_values.get(recon.gene_key(node[1]))
        kids = node[1]
        if node[0] == "or":
            seen, uniq = set(), []
            for c in kids:
                key = _canon(c) if c[0] != "g" else recon.gene_key(c[1])
                if key not in seen:
                    seen.add(key)
                    uniq.append(c)
            kids = uniq
        vals = [v for v in (evg(c) for c in kids) if v is not None]
        if not vals:
            return None
        arr = np.vstack(vals)
        return f_and(arr) if node[0] == "and" else f_or(arr)

    for j, rid in enumerate(recon.rxn_ids):
        tree = recon.parsed_gpr(rid)
        if tree is None or tree == "MALFORMED":
            out[:, j] = np.nan
            continue
        v = evg(tree)
        out[:, j] = np.nan if v is None else v
    return out


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
def build_graph(recon, remove_currency=False):
    """Undirected gene-reaction-metabolite graph (reference setting:
    gene--reaction and reaction--metabolite edges, compartments kept).
    Node names are prefixed G:/R:/M: to avoid id collisions.
    If remove_currency, currency metabolites are removed (they are still
    reachable as *targets* via distance_to_targets)."""
    G = nx.Graph()
    currency = set(CURRENCY_BASE_IDS)
    for rid in recon.rxn_ids:
        rn = "R:" + rid
        G.add_node(rn)
        for gid in recon.rxn_genes[rid]:
            G.add_edge("G:" + gid, rn)
        for mid in recon.rxn_mets[rid]:
            if remove_currency and metab_base(mid) in currency:
                continue
            G.add_edge(rn, "M:" + mid)
    return G


def distances_from_gene(G, recon, gene_id, targets, remove_currency=False):
    """Shortest-path length from a gene to each target metabolite id.
    Returns dict metab_id -> L (absent if unreachable)."""
    src = "G:" + gene_id
    if src not in G:
        return {}
    d = nx.single_source_shortest_path_length(G, src)
    out = {}
    currency = set(CURRENCY_BASE_IDS)
    for m in targets:
        node = "M:" + m
        if node in d:
            out[m] = d[node]
        elif remove_currency and metab_base(m) in currency:
            best = None
            for rid in recon.met_rxns.get(m, []):
                dr = d.get("R:" + rid)
                if dr is not None and (best is None or dr + 1 < best):
                    best = dr + 1
            if best is not None:
                out[m] = best
    return out

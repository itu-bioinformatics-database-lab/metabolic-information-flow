"""Feature identifier mapping to Recon3D.

Genes: offline and deterministic (HGNC + UniProt id-mapping tables downloaded
at setup). An optional cached mapping (Mapping_Cache.json) is used first
when present, so that earlier mappings are reproduced exactly.

Metabolites: cascade (synonym JSON ->
direct id -> RefMet-standardized name via Recon3D annotations / exact names
-> rapidfuzz WRatio >=95 (Medium) / >=85 (Low)). RefMet answers are cached at
setup time, because compute nodes may have no internet access.
"""

import gzip
import json
import os
import re

import pandas as pd

from .recon import metab_base
from .utils import LOG

try:
    from rapidfuzz import fuzz, process

    HAVE_RAPIDFUZZ = True
except ImportError:  # pragma: no cover
    import difflib

    HAVE_RAPIDFUZZ = False

UNIPROT_RE = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})(-\d+)?$")


def clean_gene_token(tok):
    if tok is None or (isinstance(tok, float) and pd.isna(tok)):
        return ""
    t = str(tok).strip()
    if t.upper().startswith("ENSG"):
        t = t.split(".")[0]
    return t.upper()


def clear_metabolite_name(name):
    """Normalize a metabolite name for matching."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    name = str(name).strip()
    name = re.sub(r"\s*[\[\(].*?[\]\)]", "", name)
    name = name.replace("'", "").replace('"', "").replace("_", " ")
    name = re.sub(r"(?i)(_pos|_neg|_id| - ion| ion)$", "", name)
    return " ".join(name.lower().split())


class GeneResolver:
    def __init__(self, recon, hgnc_path=None, uniprot_path=None, original_cache=None):
        self.recon = recon
        self.alias = {}
        self.approved = set()
        self.sym_entrez = {}
        self.ens2sym = {}
        self.uni2sym = {}
        self.uni2entrez = {}
        self.uni2ens = {}
        self.uni2name = {}
        self.original = {}
        if original_cache:
            for k, rid in original_cache.items():
                sym = recon.gene_symbol.get(rid)
                if sym:
                    self.original[str(k)] = sym
            LOG.info("Transcriptomics mapping cache: %d entries", len(self.original))
        if hgnc_path and os.path.exists(hgnc_path):
            self._load_hgnc(hgnc_path)
        else:
            LOG.warning("HGNC table not found (%s); alias/Ensembl mapping disabled", hgnc_path)
        if uniprot_path and os.path.exists(uniprot_path):
            self._load_uniprot(uniprot_path)
        else:
            LOG.warning("UniProt id-mapping not found (%s); UniProt TrEMBL mapping disabled", uniprot_path)

    def _load_hgnc(self, path):
        df = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
        alias_count = {}
        for _, r in df.iterrows():
            sym = str(r.get("symbol", "")).upper()
            if not sym or sym == "NAN":
                continue
            self.approved.add(sym)
            ez = r.get("entrez_id")
            if isinstance(ez, str) and ez:
                self.sym_entrez[sym] = ez.split(".")[0]
            ens = r.get("ensembl_gene_id")
            if isinstance(ens, str) and ens:
                self.ens2sym[ens.upper()] = sym
            for col in ("uniprot_ids",):
                v = r.get(col)
                if isinstance(v, str) and v:
                    for u in v.replace('"', "").split("|"):
                        if u:
                            self.uni2sym[u.strip().upper()] = sym
            for col in ("alias_symbol", "prev_symbol"):
                v = r.get(col)
                if isinstance(v, str) and v:
                    for a in v.replace('"', "").split("|"):
                        a = a.strip().upper()
                        if a:
                            alias_count[a] = alias_count.get(a, set()) | {sym}
        for a, syms in alias_count.items():
            if len(syms) == 1 and a not in self.approved:
                self.alias[a] = next(iter(syms))
        LOG.info(
            "HGNC: %d approved symbols, %d unambiguous aliases, %d UniProt, %d Ensembl",
            len(self.approved),
            len(self.alias),
            len(self.uni2sym),
            len(self.ens2sym),
        )

    def _load_uniprot(self, path):
        opener = gzip.open if path.endswith(".gz") else open
        n = 0
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                acc, geneids = parts[0].upper(), parts[2]
                if geneids:
                    self.uni2entrez[acc] = [g.strip() for g in geneids.split(";") if g.strip()]
                    n += 1
                if len(parts) > 18 and parts[18]:
                    self.uni2ens[acc] = [e.strip().split(".")[0].upper() for e in parts[18].split(";") if e.strip()]
                if parts[1] and parts[1].upper().endswith("_HUMAN"):
                    self.uni2name[acc] = parts[1].upper()[:-6]
        LOG.info(
            "UniProt id-mapping: %d accessions with Entrez GeneID, %d with Ensembl gene, %d entry names",
            n,
            len(self.uni2ens),
            len(self.uni2name),
        )

    def _to_recon(self, sym):
        if not sym:
            return None
        if sym in self.recon.recon_symbols:
            return sym
        ez = self.sym_entrez.get(sym)
        if ez and ez in self.recon.entrez_to_symbol:
            return self.recon.entrez_to_symbol[ez]
        return None

    def resolve(self, raw):
        """Return (recon_symbol or None, source)."""
        if str(raw) in self.original:
            return self.original[str(raw)], "original_cache"
        t = clean_gene_token(raw)
        if not t:
            return None, "empty"
        if t in self.recon.recon_symbols:
            return t, "direct_symbol"
        if t.startswith("ENSG"):
            s = self._to_recon(self.ens2sym.get(t))
            return (s, "hgnc_ensembl") if s else (None, "unmapped")
        if UNIPROT_RE.match(t):
            acc = t.split("-")[0]
            for ez in self.uni2entrez.get(acc, []) + self.uni2entrez.get(t, []):
                if ez in self.recon.entrez_to_symbol:
                    return self.recon.entrez_to_symbol[ez], "uniprot_idmapping"
            s = self._to_recon(self.uni2sym.get(acc))
            if s:
                return s, "hgnc_uniprot"
            for ens in self.uni2ens.get(acc, []):
                s = self._to_recon(self.ens2sym.get(ens))
                if s:
                    return s, "uniprot_ensembl_hgnc"
            nm = self.uni2name.get(acc)
            if nm:
                s = self._to_recon(nm if nm in self.recon.recon_symbols or nm in self.approved else self.alias.get(nm))
                if s:
                    return s, "uniprot_entry_name"
            return None, "unmapped"
        if t.isdigit() and t in self.recon.entrez_to_symbol:
            return self.recon.entrez_to_symbol[t], "entrez"
        if t in self.alias:
            s = self._to_recon(self.alias[t])
            if s:
                return s, "hgnc_alias"
        s = self._to_recon(t if t in self.approved else None)
        if s:
            return s, "hgnc_entrez"
        base = t.split("_")[0]
        if base != t and base in self.recon.recon_symbols:
            return base, "token_prefix"
        return None, "unmapped"


class MetaboliteResolver:
    def __init__(self, recon, refmet_cache=None, synonym_map=None, original_cache=None):
        self.recon = recon
        self.refmet = refmet_cache or {}
        self.syn = {}
        for k, v in (synonym_map or {}).items():
            self.syn[str(k).strip().lower()] = str(v).strip()
            self.syn[clear_metabolite_name(str(k))] = str(v).strip()
        self.original = {str(k): v for k, v in (original_cache or {}).items()}
        self.name_keys = list(recon.met_name_lookup.keys())
        LOG.info(
            "Metabolite resolver: %d RefMet names cached, %d synonyms, %d cached entries",
            len(self.refmet),
            len(self.syn),
            len(self.original),
        )

    def resolve(self, raw):
        """Return (recon metabolite id with compartment or None, source, confidence)."""
        recon = self.recon
        if str(raw) in self.original and self.original[str(raw)] in recon.met_set:
            return self.original[str(raw)], "original_cache", "High"
        clean = clear_metabolite_name(raw)
        low = str(raw).strip().lower()
        mapped, source, conf = None, "None", "None"
        if low in self.syn:
            mapped, source, conf = self.syn[low], "Synonym_JSON_Raw", "High"
        elif clean in self.syn:
            mapped, source, conf = self.syn[clean], "Synonym_JSON_Clean", "High"
        elif str(raw) in recon.met_set:
            mapped, source, conf = metab_base(str(raw)), "Direct_Recon3D_ID", "High"
        if not mapped:
            ref = self.refmet.get(clean)
            terms = [clean]
            if ref and str(ref).lower() != clean:
                terms.insert(0, str(ref).lower())
            for term in terms:
                tag = "RefMet" if (ref and term == str(ref).lower()) else "Clean"
                if term in recon.annotation_lookup:
                    mapped, source, conf = recon.annotation_lookup[term], f"Recon3D_Annotation_{tag}", "High"
                    break
                if ":" in term and term.split(":")[-1].strip() in recon.annotation_lookup:
                    mapped, source, conf = recon.annotation_lookup[term.split(":")[-1].strip()], f"Recon3D_Annotation_{tag}", "High"
                    break
                if term in recon.met_name_lookup:
                    mapped, source, conf = metab_base(recon.met_name_lookup[term]), f"Recon3D_ExactName_{tag}", "High"
                    break
        if not mapped and clean and self.name_keys:
            if HAVE_RAPIDFUZZ:
                m = process.extractOne(clean, self.name_keys, scorer=fuzz.WRatio)
                if m:
                    name, score = m[0], m[1]
                    if score >= 95:
                        mapped, source, conf = metab_base(recon.met_name_lookup[name]), "Recon3D_FuzzyName", "Medium"
                    elif score >= 85:
                        mapped, source, conf = metab_base(recon.met_name_lookup[name]), "Recon3D_FuzzyName_Low", "Low"
            else:  # pragma: no cover
                hi = difflib.get_close_matches(clean, self.name_keys, n=1, cutoff=0.95)
                lo = difflib.get_close_matches(clean, self.name_keys, n=1, cutoff=0.85)
                if hi:
                    mapped, source, conf = metab_base(recon.met_name_lookup[hi[0]]), "Recon3D_FuzzyName", "Medium"
                elif lo:
                    mapped, source, conf = metab_base(recon.met_name_lookup[lo[0]]), "Recon3D_FuzzyName_Low", "Low"
        if mapped:
            best = recon.best_compartment(mapped)
            if best in recon.met_set:
                return best, source, conf
        return None, source, conf


def load_original_cache(paths):
    for p in paths:
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            LOG.info("Using mapping cache: %s", p)
            return d.get("Transcriptomics", {}), d.get("Metabolomics", {}), p
    return {}, {}, None


def map_matrix(df, resolver, kind):
    """Rename columns to Recon3D ids, average duplicate columns.
    Returns (mapped_df, mapping_records)."""
    rec, rename = [], {}
    for c in df.columns:
        if kind == "gene":
            s, src = resolver.resolve(c)
            conf = "High" if s else "None"
        else:
            s, src, conf = resolver.resolve(c)
        rec.append({"Original_Feature": c, "Mapped_ID": s, "Source": src, "Confidence": conf})
        if s:
            rename[c] = s
    sub = df[list(rename)].copy()
    sub.columns = [rename[c] for c in sub.columns]
    sub = sub.T.groupby(level=0).mean().T
    return sub, pd.DataFrame(rec, columns=["Original_Feature", "Mapped_ID", "Source", "Confidence"])

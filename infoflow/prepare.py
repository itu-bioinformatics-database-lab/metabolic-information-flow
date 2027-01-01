"""Map every cohort to Recon3D and build the matrices used downstream."""

import numpy as np

from .mapping import map_matrix
from .utils import LOG


class Prepared:
    """Mapped matrices of one cohort.

    Tsym  : samples x Recon3D gene symbols (duplicates averaged)
    Tid   : samples x first Recon3D gene id per symbol (V0 leaves)
    M     : samples x Recon3D metabolite ids
    """

    def __init__(self, cohort, Tsym, M, recon, gene_records, met_records, linear_scale):
        self.key = cohort.key
        self.regime = cohort.regime
        self.healthy = cohort.healthy
        self.Tsym = Tsym
        self.M = M
        self.recon = recon
        self.gene_records = gene_records
        self.met_records = met_records
        self.linear_scale = linear_scale
        self.Tid = Tsym.rename(columns=recon.symbol_first_id)
        self.n_raw_genes = cohort.T.shape[1]
        self.n_raw_mets = cohort.M.shape[1]

    def leaves_original(self, T=None):
        T = self.Tid if T is None else T
        return {c: T[c].values.astype(float) for c in T.columns}

    def leaves_gene(self, Tsym=None):
        T = self.Tsym if Tsym is None else Tsym
        return {c: T[c].values.astype(float) for c in T.columns}


def is_linear_scale(T, threshold):
    v = T.values.astype(float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return False
    return bool(np.percentile(v, 99.9) > threshold and np.nanmin(v) >= 0)


def prepare_cohort(cohort, recon, gene_resolver, met_resolver, cfg):
    Tsym, grec = map_matrix(cohort.T, gene_resolver, "gene")
    M, mrec = map_matrix(cohort.M, met_resolver, "metabolite")
    Tsym = Tsym.astype(float)
    M = M.astype(float)
    lin = is_linear_scale(Tsym, cfg["linear_scale_p999_threshold"])
    LOG.info(
        "%s: mapped %d/%d gene features -> %d Recon3D genes; %d/%d metabolites -> %d Recon3D metabolites; linear-scale=%s",
        cohort.key,
        grec["Mapped_ID"].notna().sum(),
        len(grec),
        Tsym.shape[1],
        mrec["Mapped_ID"].notna().sum(),
        len(mrec),
        M.shape[1],
        lin,
    )
    grec.insert(0, "Cohort", cohort.key)
    mrec.insert(0, "Cohort", cohort.key)
    return Prepared(cohort, Tsym, M, recon, grec, mrec, lin)


def coverage_row(p, recon):
    n_recon_genes = len(recon.genes)
    n_recon_symbols = len(recon.recon_symbols)
    return {
        "Cohort": p.key,
        "Regime": p.regime,
        "n_disease": int((~p.healthy).sum()),
        "n_control": int(p.healthy.sum()),
        "raw_gene_features": p.n_raw_genes,
        "mapped_genes": p.Tsym.shape[1],
        "pct_of_recon_gene_entries": round(100 * p.Tsym.shape[1] / n_recon_genes, 2),
        "pct_of_recon_symbols": round(100 * p.Tsym.shape[1] / n_recon_symbols, 2),
        "raw_metabolite_features": p.n_raw_mets,
        "mapped_metabolites": p.M.shape[1],
        "pct_metabolites_mapped": round(100 * p.M.shape[1] / max(p.n_raw_mets, 1), 2),
        "metabolite_low_confidence_mapped": int((p.met_records["Confidence"] == "Low").sum()),
        "transcriptome_linear_scale": p.linear_scale,
    }

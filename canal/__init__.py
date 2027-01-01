"""canal: canalization analysis of gene-protein-reaction (GPR) logic.

Two measurable quantities replace dispersion across the genes of a pathway:

  * route entropy H (per sample, per reaction): how evenly a reaction's capacity is spread over its
    alternative routes (isozymes or complexes), in bits. It uses shares only, so multiplying a whole
    profile by a constant (sequencing depth, RNA content) leaves it unchanged.
  * variability budget (per group, per reaction): the variance across individuals of log2 reaction
    capacity splits exactly into
        log2 V_R = log2 V_G + A + K
    V_G  capacity-weighted variance of the genes              (source)
    A    = log2 V_dec/V_G, V_dec with genes decoupled         (redundancy: passive averaging)
    K    = log2 V_R/V_dec                                     (coordination: K<0 = active compensation)
"""

__version__ = "2.0.0"

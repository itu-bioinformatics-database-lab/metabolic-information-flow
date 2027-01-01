# Analysis plan, written 22 December 2026, before any result of these analyses was seen

Question: does the gene-protein-reaction logic of human metabolism buffer variability in expression, is that
buffering a property of metabolism rather than of any gene set, and does disease change it?

## Quantities
- Route entropy H (bits): per sample and reaction, entropy of the capacity shares of its alternative routes.
- Variability budget: log2 V_R = log2 V_G (source) + A (redundancy, passive averaging) + K (coordination).
  K < 0: isozymes offset each other (active compensation). K > 0: they rise and fall together.
- Capacities are summed on the linear scale. Unmeasured genes are dropped. Reactions without a measured gene are left out.

## Controls that every claim must pass
1. Label permutation (coordination: after gene means and variances are equalized between groups).
2. Pseudo-reactions: same rules, genes replaced by non-metabolic genes matched on mean and SD. A claim about metabolism
   needs p_pseudo < 0.05, not only p_label < 0.05.
3. Covariates: stromal and immune scores (tumors), cell-type markers (bulk brain), nuclei, age, sex, PMI (cell types).
4. Single-nucleus profiles are thinned to a common depth; the split-half budget repeats the test without sampling noise.
5. Two networks: Recon3D (primary) and Human-GEM (replication).

## Hypotheses, primary readout, and what counts as support
| | Hypothesis | File: columns | Supported if |
|---|---|---|---|
| H0 | The published CI shift is specific to metabolism | */audit_published_index.csv: p_pseudo, P0 to P3, GD | p_pseudo < 0.05 with the same sign for P3 in most tumor cohorts |
| H1 | Isozymes are coordinated differently from matched genes in healthy tissue | */summary.csv: K_control_isozyme, _p_pseudo | same sign and p_pseudo < 0.05 in most independent cohorts |
| H2 | Tumors change coordination or route entropy | 02_cohorts/summary.csv: coord_isozyme_*, route_* | adjusted, p_pseudo < 0.05, same sign in at least 10 of 14 TCGA projects |
| H3 | AD neurons change them, and it replicates | 03_celltypes/summary.csv; 07_synthesis correlations | ROSMAP and SEA-AD agree in sign; rule-level rho > 0 across cohorts; confirmed in 06_nuclei/split_half_budget.csv |
| H4 | Tumors and AD neurons share the change | 07_synthesis/between_cohort_correlations.csv.gz | positive rule-level rho between tumors and AD neurons, larger than tumors against AD glia |
| H5 | Knocking down an isozyme raises its partners | 04_perturb/summary.csv: difference, p_signflip | isozyme difference > 0, p < 0.05 in K562 genome-wide, same sign in RPE1 |
| H6 | Weak backup makes cells dependent | 05_depmap/summary.json: median_t_selective, p_pseudo_selective | median t > 0, p_pseudo < 0.05 |
| H7 | Isozymes exclude or accompany each other between single nuclei of one donor | 06_nuclei/cell_noise_coordination.csv | real differs from pseudo in both ROSMAP and SEA-AD |
| H8 | Buffering depends on network position | 07_synthesis/topology.csv | choke-point effect with one sign across independent cohorts |

Primary contrasts: tumor against normal (14 TCGA projects); AD against NCI in ROSMAP inhibitory and excitatory neurons;
dementia against none in the same SEA-AD classes. Everything else is secondary.

## If a hypothesis fails
- H0 fails: the published index is reported as a property of the global expression distribution, and the canalization claims rest on K and H only.
- H2 or H3 fail while H1, H5 or H6 hold: the paper is about how metabolic buffering works in human tissue, and disease is the stress test.
- H5 and H6 fail as well: no claim of active compensation or of vulnerability is made.
- Nulls are reported with their intervals.

## Known limits
- Cohorts that share donors or controls (AD1 with MCI; neuron classes of one donor; ROSMAP bulk and nuclei) are not independent; count them once.
- Stouffer z of the AD-neuron family combines classes of the same donors and overstates significance: use it to rank, not to test.
- DepMap is release 24Q4 (Figshare, CC BY 4.0). Gene-gene buffering from DepMap is published (BaCoN, doi 10.1038/s44320-025-00103-7); the new part is reaction logic.
- CRISPRi and DepMap use cancer or immortalized cells and do not test neurons.

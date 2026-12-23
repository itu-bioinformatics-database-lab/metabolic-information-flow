# Aggregate results

Output tables of the published analysis. They contain cohort-, pathway-, reaction- and gene-level statistics and no
individual-level data. The scripts in [`article/`](../article/) turn them into the figures and tables of the article.

Cohort keys: `breast`, `ccRCC3`, `ccRCC4`, `coad`, `pdac`, `prostat` (paired tumor cohorts), `AD1`, `MCI` (ROSMAP), `AD2`
(MayoRNAseq), `TCGA_*`, `MSBB_*`, `ROSMAP_tx_*`, `MayoRNASeq_tx_*`, `GSE*` (transcriptome-only cohorts), `snRNA_*` and
`SEAAD_*` (single-nucleus pseudobulk of ROSMAP and SEA-AD). Contrasts that contain `noSevere` or end in `ADNC` are sensitivity
analyses.

## `paired_cohorts/` (run_pipeline.py)

| File | Content | Article |
|---|---|---|
| `cohorts/coverage.csv` | sample sizes and mapping to Recon3D | Tables II, S1 |
| `module_a/pathway_shifts_V0.csv` | within-sample index per pathway and cohort | Fig. S1a |
| `module_b/longrange_pairs_counts_fractions.csv` | long-range pairs per definition, sample set and cohort | Fig. 5c, Table S10 |
| `module_b/matched_resampling_summary.csv` | equal sample numbers and equal metabolite coverage | Fig. 5d, Table S11 |
| `module_b/hub_genes_*.csv` | hub genes of the pooled samples and their difference between tumor and normal tissue | Table S12 |
| `module_b/` (others) | decay fits for the most variable features, rewired networks, currency metabolites | |
| `validation/` | inferred reaction activity against measured metabolites | Table S13 |

## `reactions/` (run_reactions.py and run_variability.py)

| Folder | Content | Article |
|---|---|---|
| `01_calibration/` | simulated cohorts on the real GPR rules | Fig. S1b, Table S24 |
| `02_cohorts/` | bulk cohorts: coordination, route entropy, within-sample index; `rules.csv.gz` per reaction rule | Figs. 6a,b, S1c, S2; Tables S15, S17, S18, S25 |
| `03_celltypes/` | the same for brain cell classes | Section III-I |
| `04_perturb/` | response of partner genes to CRISPRi knockdown | Table S22 |
| `05_depmap/` | dependency on a gene and capacity of its partner isozymes | Fig. 6d, Tables S20, S21 |
| `06_nuclei/` | split-half budgets and coordination between single nuclei | Note S5 |
| `07_synthesis/` | correlation of effects between cohorts, position in the network | Note S5 |
| `08_gain/` | CI, input variability and gain per cohort, pathway and rule | Figs. 2–4, Tables S2, S3, S5–S7 |
| `09_switch/` | agreement of route-entropy effects between cohorts, with matched genes | Fig. 6c, Tables S18, S19 |
| `10_pairs/` | co-expression of isozyme pairs | Table S16 |
| `11_network/` | dependence by network distance, direct pairs | Fig. 5a,b, Tables S8, S9, S14 |
| `12_tests/` | tumors against neurodegeneration over independent study units | Table S4 |
| `13_prep/` | hidden factors and benchmark with planted effects | Tables III, S23 |

Columns ending in `_pseudo` refer to matched non-metabolic genes, `_lo` and `_hi` to 95% bootstrap limits. `source` is the
input variability, `total` the variability of the reactions and `gain` their difference on the log2 scale. The variant
`adjusted` removes known covariates (used in the article); `conditioned` also removes hidden factors (sensitivity analysis).
`P0` and `P3` denote the within-sample index with isozymes summed on the log and on the linear scale.

## `enlarged_rosmap/` (run_enlarged_rosmap.py)

AD1 and MCI in the enlarged ROSMAP cohorts: `14_rosmap_large/pairing.json` holds the test of the row pairing, the other files
have the same format as above (Supplementary Note S4, Table S26).

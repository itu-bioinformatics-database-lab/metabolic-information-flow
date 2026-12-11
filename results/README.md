# Summary results

Cohort- and pathway-level tables of the published analysis, as written by `run_pipeline.py`
(seed 20261209). They contain no individual-level data. Per-sample values and gene–metabolite MI
for every pair are produced by the pipeline but are not distributed here, because the underlying
AMP-AD data are under controlled access.

Cohort keys: `breast`, `ccRCC3`, `ccRCC4`, `coad`, `pdac`, `prostat` (tumor regime, `Cancer`) and
`AD1`, `AD2`, `MCI` (neurodegenerative regime, `Neuro`). `dis`/`sick` = disease group, `ctrl` = control group.

| File | Content | Article |
|---|---|---|
| `cohorts/coverage.csv` | paired specimens and Recon3D mapping coverage per cohort | Table 1, Table S1 |
| `module_a/pathway_shifts_V0.csv` | per pathway and cohort: group means of CR, CI, entropies and variances, shifts, Welch / Mann–Whitney / permutation p-values and BH q-values | Figs. 2–3, Table S4b |
| `module_a/robustness_variants.csv` | sign preservation and correlation of significant shifts under each mapping variant | Table S9, Fig. S5a |
| `module_a/gene_label_permutation_summary.csv` | observed vs. gene-label-permuted shift magnitudes | Table S9b, Fig. S5b |
| `regime/significance_counts.csv` | significant pathway–cohort pairs under each significance definition | Table S4b |
| `regime/quadrants.csv`, `regime/fisher_q1.csv` | quadrant shares and Q1 enrichment test | Table S4, Fig. 3c |
| `regime/one_sample.csv` | shifts against the healthy reference (median, bootstrap CI, Wilcoxon, t-test) | Table S3 |
| `regime/between_regime.csv` | Cliff's δ, Hodges–Lehmann difference, nested-bootstrap CIs, cohort-level permutation | Table S2 |
| `regime/burden.csv`, `regime/burden_permutation.json` | Global Shift Burden per cohort and its permutation test | Fig. S10a |
| `regime/pca_scaled.csv`, `regime/pca_loadings.csv` | cohort PCA scores and leading loadings | Fig. S10b |
| `regime/penetrance.csv` | number of cohorts with a significant shift per pathway | Table S8, Fig. S7b |
| `regime/drivers_all_pathways.csv` | mean shift magnitude per pathway and regime (the article restricts the ranking to pathways with ≥3 genes and reactions) | Table S7 |
| `module_b/decay_summary_by_cohort.csv` | mean, null and excess MI per distance layer, slopes and decay fits, per cohort, sample set and graph | Fig. S11, Table S5, Fig. S1 |
| `module_b/decay_regime_comparison.csv` | regime comparison of decay parameters (cohort-level permutation) | Table S5 |
| `module_b/rewired_network_null.csv` | observed vs. rewired-network MI–distance slopes | Table S14, Fig. S6 |
| `module_b/matched_resampling_summary.csv` | sample-size- and coverage-matched resampling | Table S13, Fig. S11d |
| `module_b/longrange_pairs_counts_fractions.csv` | long-range (L ≥ 4) pairs under each definition, as counts and fractions of eligible pairs | Fig. S3 |
| `module_b/hub_genes_all_definitions.csv` | degree of every gene in the long-range networks and hub calls | Table S6, Fig. S8 |
| `module_b/hub_genes_tumor_vs_normal_effect.csv` | tumor vs. normal Cohen's d of hub genes | Table S6, Fig. S8b |
| `module_b/currency_metabolites.csv` | currency metabolites removed in the sensitivity graph | Table S10 |
| `validation/concordance_summary.csv` | metabolite-level concordance with net reaction activity vs. random-reaction null | Table S12, Fig. S4a |
| `validation/pathway_level_concordance_summary.csv` | pathway-level concordance of RAS and metabolite shifts | Table S12, Fig. S4b |
| `validation/method_comparison.csv` | overlap with mean-RAS and pathway-expression analyses | Table S11 |
| `replication/cohort_summary.csv` | per cohort (discovery under V4, replication, extension): sizes, FDR counts, median ΔCI with bootstrap CI, separation index, composition-adjusted effects, purity strata, paired tumor–normal results, Eq. 6 agreement | Table S15, Fig. S9 |
| `replication/pathway_shifts_V4.csv.gz` | per pathway and cohort: shifts and tests under variant V4 | Section III-J |
| `replication/composition_adjusted_shifts.csv.gz` | per pathway and cohort: disease effect on per-sample CI without/with composition covariates, purity-tertile shifts | Fig. S9c |
| `replication/mapping_relation.csv.gz` | per pathway and cohort: observed ΔCI and the shift predicted by Eq. 6 | Fig. S9b |
| `replication/regime_tests.json` | sign tests, Cliff's δ with block bootstrap, unit-level permutation, calibration, composition and paired summaries | Section III-J |
| `replication/cohort_construction.csv` | how each replication cohort was built and why some contrasts were skipped | Note S2 |

Replication files come from `run_replication.py` (seed 20261210). Per-sample composition scores are
produced by the pipeline but not distributed here.

## Extension analyses (`extension/`)

| File | Content | Manuscript |
|---|---|---|
| `extension/cohort_summary.csv` | per cohort (discovery under V4, replication incl. TCGA-BLCA and five GEO cohorts, extension, single-nucleus cell types): sizes, FDR counts, median ΔCI with bootstrap CI, composition, GPR-free baseline and depth-adjusted cell-type summaries | Tables S16, S17; Fig. 4a,b |
| `extension/pathway_shifts_V4.csv.gz` | per pathway and cohort: shifts and tests under variant V4 | Sections III-J, III-K |
| `extension/celltype_summary.csv`, `celltype_adjusted_pathways.csv.gz` | cell-type shifts; per pathway disease effect on rank-normalized CI without/with library size, nucleus number, age, sex and PMI | Table S17 |
| `extension/trait_associations.csv`, `trait_pathways.csv.gz` | canalization score versus Braak, CERAD, CDR, plaques, diagnosis and Vonsattel grade (bulk and cell types), with BH q | Table S18; Fig. 4c |
| `extension/gpr_added_value_by_cohort.csv`, `gpr_pathways.csv.gz` | CI versus the GPR-free dispersion score: cross-validated AUCs and per-pathway adjusted effects | Table S19a |
| `extension/survival_by_project.csv`, `survival_meta.csv`, `survival_pathway_meta.csv` | Cox models per TCGA project and random-effects meta-analysis (OS, PFI) | Table S19b |
| `extension/propagation_by_cohort.csv`, `propagation_pathways.csv` | pathway ΔCI versus shift in metabolite dispersion, random-set null | Table S19c |
| `extension/tests.json` | regime tests over all cohorts and AD/MCI only, calibration, summaries | Section III-J |

Extension files come from `run_extension.py` (seed 20261211); no per-sample or per-donor values are distributed.

## `seaad/` — independent single-nucleus cohort (run_seaad.py)

| File | Content | Article |
|---|---|---|
| `seaad_celltype_summary.csv` | per region, cell class and contrast: median ΔCI with bootstrap CI, FDR counts, depth-adjusted effects, GPR baseline | Table S20a, Fig. 4b |
| `seaad_pathways.csv.gz`, `seaad_adjusted_pathways.csv.gz` | pathway-level shifts, unadjusted and adjusted | Fig. S12 |
| `seaad_trait_associations.csv`, `seaad_trait_pathways.csv.gz` | dose-response of the canalization score (ADNC, Braak, CERAD, Thal) | Table S20b |
| `concordance_with_rosmap.csv` | Spearman correlation and sign agreement of pathway ΔCI with ROSMAP | Table S20a, Fig. S12 |
| `seaad_construction.json`, `seaad_fetch.json`, `tests.json` | donor counts per group, metadata sources, files read, test summary | Note S3 |

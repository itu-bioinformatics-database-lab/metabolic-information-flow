# metabolic-information-flow

[![tests](https://github.com/itu-bioinformatics-database-lab/metabolic-information-flow/actions/workflows/tests.yml/badge.svg)](https://github.com/itu-bioinformatics-database-lab/metabolic-information-flow/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)

Code and summary results for

> K. Kara and A. Cakmak, **"Topological Signatures of Biological Information Flow in Diseases."**
> *IEEE Transactions on Computational Biology and Bioinformatics* (under review).

The pipeline asks how variability in the transcriptome is carried into metabolism, and whether this differs
between disease classes. Expression profiles are mapped onto the Recon3D human metabolic network through
gene–protein–reaction (GPR) rules, the entropy and dispersion of genes and of the resulting reaction activities are
compared pathway by pathway, and transcripts are related to measured metabolites as a function of their
distance in the network. Every quantity is evaluated against an explicit baseline: the cohort's own healthy
controls, permutation nulls, degree-preserving rewired networks, alternative mapping rules and matched
resampling. Replication modules extend the analysis to TCGA, AMP-AD and GEO cohorts, to single-nucleus
pseudobulk profiles of individual brain cell types, to neuropathology dose–response, to a GPR-free baseline and
to pan-cancer survival.

<p align="center">
  <img src="docs/workflow.png" width="820" alt="Overview of the analysis">
</p>

## What the pipeline computes

**Module A – cross-layer information shift**

- Reaction Activity Scores from GPR rules (AND = min, OR = sum); no optimization or steady-state assumption.
- For every sample and pathway, across the pathway's genes and reactions:
  - Compression Ratio `CR = H(reactions) / H(genes)`: Shannon entropy of a 20-bin histogram, in nats.
  - Canalization Index `CI = 1 − var(reactions) / var(genes)`.
- Shifts `ΔCR` and `ΔCI`: disease mean minus control mean within each cohort. Tested across patients with Welch's t-test, with Benjamini–Hochberg FDR within each cohort.
- State-space quadrants, shift magnitude, penetrance across cohorts, Ward clustering, PCA and the Global Shift Burden (a cohort's mean displacement from its healthy reference).
- Robustness and controls:
  - Six one-factor variants: alternative AND/OR rules, gene-level GPR leaves, no measured-metabolite requirement, log₂ harmonization, and a minimum of three genes and three reactions per pathway.
  - Sample-label and gene-label permutations.
  - Direct between-regime tests: Cliff's δ, Hodges–Lehmann differences with nested bootstrap, and an exact cohort-level permutation test.

**Module B – distance-resolved gene–metabolite dependence**

- Shortest-path distance `L` between each gene and measured metabolite in the gene–reaction–metabolite graph of Recon3D, with and without currency metabolites.
- Mutual information (plug-in estimator on five quantile bins), computed in three sample sets: disease and control samples pooled, disease samples only, and control samples only.
- Per-pair permutation nulls (1,000 permutations), excess MI, and decay slopes and fits.
- Comparison with 100 degree-preserving rewired networks.
- Null-based long-range pairs (`L ≥ 4`, FDR < 0.05) and hub genes.
- Sample-size- and coverage-matched resampling.

**Module C – validation**

- Concordance of measured metabolite levels with the net activity of the reactions that produce or consume them, against a random-reaction null; also tested at the pathway level.
- Comparison with mean-based analyses: mean RAS, in the style of MaREA, and pathway-level expression.

## Installation

```bash
git clone https://github.com/itu-bioinformatics-database-lab/metabolic-information-flow.git
cd metabolic-information-flow

# with pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# or with conda
conda env create -f environment.yml && conda activate infoflow
```

Tested with Python 3.11 on Linux. No solver or COBRA installation is needed; Recon3D is read from its JSON export.

## Quick start on synthetic data

The repository includes a generator for a small synthetic dataset in the same file formats as the real cohorts.
It runs the complete pipeline in about two minutes on four cores.

```bash
python tests/make_fixture.py /tmp/infoflow_demo
python tests/test_equivalence.py /tmp/infoflow_demo/config.json
python run_pipeline.py --config /tmp/infoflow_demo/config.json --threads 4
```

`test_equivalence.py` checks that the reference variant (V0) equals a direct, pathway-by-pathway implementation
of the published procedure. It also checks that the vectorized MI routines, including the permutation null, equal
`sklearn.metrics.mutual_info_score`.

## Running on the study data

### Input data

| Data | Source | Access |
|---|---|---|
| Recon3D (`Recon3D.json`) | [Virtual Metabolic Human](https://www.vmh.life/) / [BiGG](http://bigg.ucsd.edu/models/Recon3D) | public |
| Breast, ccRCC3, ccRCC4, COAD, PDAC, Prostate | multimodal tumor metabolism atlas (Benedetti *et al.*, *Nat. Commun.* 2023) and the original studies | public / on request |
| ROSMAP (AD1, MCI) and MayoRNAseq (AD2) | [AMP-AD Knowledge Portal](https://doi.org/10.7303/syn2580853) | controlled access |

Expected layout under the data root:

```
<data-root>/
├── datasets/
│   ├── Transcriptomics_Datasets/geneData_<cohort>.csv     # breast, ccRCC3, ccRCC4, coad, pdac, prostat
│   └── Metabolomics_Datasets/metabData_<cohort>.csv       # same specimens, same row order
└── processed_by_cohort/
    ├── ROSMAP/      transcriptomics_processed.csv, metabolomics_processed.csv, *_metadata.csv
    └── MayoRNASeq/  transcriptomics_processed.csv, metabolomics_processed.csv, *_metadata.csv
```

In the tumor tables, the n-th row of the transcriptome and the metabolome files is the same specimen, and the
label columns are checked for agreement. ROSMAP and MayoRNAseq specimens are paired by identifier, and diagnoses
are read from the metadata files. Only specimens labelled AD, MCI or cognitively normal are used.

### Steps

```bash
# 1. write the configuration (paths, permutation counts, seed)
python write_config.py --data-root /path/to/data --project /path/to/work --recon /path/to/Recon3D.json

# 2. download HGNC and UniProt mapping tables and cache RefMet names
#    (run where internet is available; compute nodes can then work offline)
python fetch_resources.py --config /path/to/work/config.json

# 3. check pairing, labels and identifier mapping before the long run
python run_pipeline.py --config /path/to/work/config.json --preflight

# 4. run everything
python run_pipeline.py --config /path/to/work/config.json --threads 32
```

The published analysis ran in about six minutes on a 128-core node. For Slurm clusters, see
[`slurm/run_pipeline.sbatch`](slurm/run_pipeline.sbatch). An example configuration with every setting is in
[`config/config.example.json`](config/config.example.json). Values placed in
`<work>/config_overrides.json` are merged into the configuration by `write_config.py`.

### Main settings

| Key | Default | Meaning |
|---|---|---|
| `entropy_bins` | 20 | histogram bins for per-sample entropy |
| `mi_quantile_bins` | 5 | equal-frequency bins for MI |
| `top_variance_quantile` | 0.95 | genes and metabolites above this variance quantile enter Module B |
| `n_perm_sample_labels` | 10,000 | disease/control label permutations per cohort |
| `n_perm_gene_labels` | 200 | gene-label permutations |
| `n_perm_mi` | 1,000 | permutations per gene–metabolite pair |
| `n_rewired_networks` | 100 | degree-preserving rewired graphs (10 swaps per edge) |
| `n_resamples` | 100 | matched-resampling replicates |
| `n_bootstrap` | 2,000 | bootstrap replicates for confidence intervals |
| `min_group_n_for_mi` | 15 | minimum group size for control-only MI |
| `seed` | 20261209 | master random seed |

## Outputs

A run writes `results/infoflow_results/` and a zip archive of it:

```
00_run/         configuration used, package versions, input checksums, log, stage errors
01_cohorts/     pairing and label summary, mapping coverage, gene and metabolite mapping records
02_moduleA/     pathway tables for every variant, per-sample CR/CI, robustness, gene-label permutation
03_regime/      significance counts, quadrants, one-sample and between-regime tests, burden, drivers,
                penetrance, PCA, Ward clustering
04_moduleB/     MI for every gene–metabolite pair, decay summaries, rewired-network null, long-range pairs,
                hub genes, matched resampling
05_validation/  reactionome–metabolome concordance, pathway-level concordance, method comparison
06_figures/     diagnostic figures
SUMMARY.md      overview of all results
```

## Replication in transcriptome-only cohorts

`run_replication.py` repeats Module A (variant V4, which needs no metabolome) in cohorts that
were not used for discovery, and adds three checks on the pathway shifts:

* **Cohorts.** TCGA projects with at least 20 solid-tissue normals (GDC open access, STAR counts,
  log2(TPM + 1); all normals, all tumours with a matched normal, other tumours up to 150);
  ROSMAP and MayoRNAseq individuals in `processed_by_cohort/` who are not in the paired
  AD1, MCI or AD2 sets; MSBB harmonized RNA-seq (four regions; AD by CDR, Braak and CERAD).
  Purified microglia (FreshMicro), blood (MCSA), organoids (ACOM) and proteomes are analysed as an
  extension set and kept out of the regime tests.
* **Composition.** Per-sample ssGSEA scores of the ESTIMATE stromal and immune signatures for
  tumours, and of neuron, astrocyte, microglia and oligodendrocyte markers for brain. The disease
  effect on per-sample CI is estimated with and without these scores as covariates (rank
  regression), and tumour shifts are recomputed within purity tertiles.
* **Mapping.** Observed ΔCI against the shift predicted from Eq. 6, −var(k)·Δ(μ²/σ²).
* **Calibration and pairing.** Median ΔCI against the transcriptome-wide separation of disease and
  control (median |Cohen's d|), and patient-matched tumour–normal differences in TCGA.

Regime-level tests permute regime labels over independent units (studies that share individuals
or controls form one unit).

```bash
pip install -r requirements.txt -r requirements-replication.txt
python run_replication.py --config replication_config.json --stage fetch     # downloads (internet)
python run_replication.py --config replication_config.json --stage analyze --threads 32
```

`replication_config.json` points to the main `config.json` (`orig_config`) and sets `tcga_dir`,
`estimate_json`, `ampad_roots` and `results_dir`. Missing MSBB files are fetched from Synapse when
`SYNAPSE_AUTH_TOKEN` is set. `tests/make_replication_fixture.py` builds a synthetic version of all
inputs for a test run without network access.

## Extension analyses

`run_extension.py` builds on the replication set-up and adds six analyses:

* **E1 Cell types.** Module A on single-nucleus pseudobulk profiles of ROSMAP DLPFC (excitatory and
  inhibitory neurons, astrocytes, oligodendrocytes, OPCs, microglia); AD and MCI against NCI per
  cell class, and the canalization score against Braak, CERAD and clinical diagnosis.
* **E2 Is the GPR mapping needed?** Per-sample CI is compared with a GPR-free baseline from the same
  genes: gene dispersion GD = σ²/(μ² + σ²) and mean expression. Cross-validated AUC of disease status
  (CI, GD, mean, and combinations) and per-pathway disease effects on CI after adjusting for GD and mean.
* **E3 Pan-cancer survival.** Primary tumours of all TCGA projects (up to 500 per project); Cox models
  of the canalization score (mean rank-normalised CI over pathways with ≥ 3 genes and reactions) for
  overall survival and progression-free interval, adjusted for age, stage and ESTIMATE score, with and
  without the GPR-free score; random-effects meta-analysis across projects, also per pathway.
* **E4 Dose–response.** Canalization score against Braak stage, CERAD score, CDR, plaque density and
  Vonsattel grade (ROSMAP, MSBB regions, GSE64810), with age, sex, PMI and the neuronal score as covariates.
* **E5 Propagation to metabolites.** In the nine paired cohorts, pathway-level ΔCI against the shift
  in the dispersion of the pathway's measured metabolites, with a null from random metabolite sets.
* **E6 Further cohorts.** Huntington's (GSE64810, GSE33000), Parkinson's (GSE68719), Alzheimer's
  (GSE33000, GSE132903) and ALS (GSE124439, frontal and motor cortex) from GEO, and TCGA projects with
  at least 15 normals; all enter the regime tests.

```bash
pip install -r requirements.txt -r requirements-replication.txt
python run_extension.py --config extension_config.json --stage fetch      # GDC, TCGA-CDR, GEO (internet)
python run_extension.py --config extension_config.json --stage analyze --threads 64
```

`make_extension_outputs.py` writes Fig. 4 and Supplementary Tables S16--S19 from `results/extension`.
`extension_config.json` names `replication_config`, `tcga_pan_dir`, `tcga_cdr_csv`,
`tcga_api_clin_csv`, `geo_dir`, `snrna_roots` and `results_dir`. `tests/make_extension_fixture.py`
writes synthetic versions of these inputs.

### Independent single-nucleus cohort (SEA-AD)

`run_seaad.py` repeats the cell-type analysis (E1, E4) in the Seattle Alzheimer's Disease Brain Cell
Atlas (SEA-AD; Gabitto et al., Nat. Neurosci. 2024), whose processed single-nucleus RNA-seq objects
are open access on AWS (`s3://sea-ad-single-cell-profiling`, no account needed). For the dorsolateral
frontal cortex (DFC, the ROSMAP region; 80 donors) and the middle temporal gyrus (MTG; 84 donors) it
downloads the per-donor AnnData objects of the newest release one at a time, sums the raw UMI counts
per donor and broad cell class with h5py (no object is loaded whole; each file is deleted once
summed) and then applies the ROSMAP analysis unchanged: log2 CPM of profiles with at least 50 nuclei,
case-control shifts for dementia vs no dementia (prespecified primary contrast), high vs not-AD/low
ADNC and dementia without severely affected donors, depth- and covariate-adjusted pathway effects,
dose-response with ADNC, Braak, CERAD and Thal, and the concordance of pathway-level ΔCI with ROSMAP.
The current SEA-AD taxonomy pools microglia with other immune cells, so microglia are not analysed.
Results: `results/seaad/` (Table S20, Fig. S12 and Fig. 4b of the article).

```bash
python run_seaad.py --config seaad_config.json --stage fetch     # about 70 GB streamed, kept as summed profiles
python run_seaad.py --config seaad_config.json --stage analyze --threads 64
```

`seaad_config.json` names `orig_config` (the configuration of the main analysis), `data_dir` and
`results_dir`. `tests/make_seaad_fixture.py` writes a synthetic mirror of the bucket (per-donor and
all-donor objects, CSR, CSC and dense count matrices, donor sheets) and
`tests/check_seaad_selftest.py` checks a run on it, including exact pseudobulk sums.

## Summary results

The folder [`results/`](results/) contains the cohort- and pathway-level summary tables behind the article.
It holds no individual-level data. [`results/README.md`](results/README.md) maps each file to the
corresponding table or figure.

## Repository layout

```
run_pipeline.py         runs all stages and packages the results
run_replication.py      replication, composition and calibration analyses
run_extension.py        further cohorts, cell types, dose-response, baselines, survival
run_seaad.py            independent single-nucleus cohort (SEA-AD, DFC and MTG)
make_extension_outputs.py  Fig. 4 and Tables S16-S19 from results/extension
write_config.py         writes config.json from the data locations
fetch_resources.py      downloads and caches the identifier-mapping resources
infoflow/
  cohorts.py            loading, pairing and labelling of the cohorts
  mapping.py            gene and metabolite identifier mapping to Recon3D
  recon.py              Recon3D parsing, GPR evaluation, network construction
  prepare.py            cohort matrices on Recon3D identifiers
  module_a.py           CR, CI, shifts, variants and permutation controls
  regime.py             regime-level statistics, burden, penetrance, PCA, clustering
  module_b.py           distance-resolved MI, nulls, rewiring, resampling, hubs
  validation.py         concordance with measured metabolites, method comparison
  sources.py            TCGA (GDC), ESTIMATE gene sets and AMP-AD file handling
  composition.py        ssGSEA composition scores and adjusted shifts
  replication.py        per-cohort replication analyses and regime-level tests
  extension.py          GPR-free baseline, survival, dose-response, propagation
  geo.py, snrna.py      GEO series and single-nucleus pseudobulk loaders
  seaad.py              SEA-AD listing, download and pseudobulk sums from h5ad files
  figures.py, report.py, utils.py
tests/                  synthetic data generators and equivalence test
config/                 example configuration
slurm/                  example batch script
results/                summary tables of the published analysis
docs/                   workflow figure
```

## Data and acknowledgements

The cohort data are not redistributed here. ROSMAP (bulk and single-nucleus), MayoRNAseq and MSBB data
are available from the AD Knowledge Portal (https://adknowledgeportal.org) under its data use terms; TCGA
data and the TCGA Pan-Cancer Clinical Data Resource from the NCI Genomic Data Commons; GEO series
GSE33000, GSE64810, GSE68719, GSE132903 and GSE124439 from NCBI GEO; the paired tumor cohorts from the
multimodal tumor metabolism atlas of Benedetti et al. (Nat. Metab. 2023); and the SEA-AD single-nucleus
data from the Allen Institute for Brain Science (https://portal.brain-map.org/explore/seattle-alzheimers-disease;
open access on AWS, used under the Allen Institute Terms of Use). The data acknowledgement
statements required by the data providers are reproduced in Supplementary Note S4 of the article.

## Citation

If you use this code, please cite the article above. Citation metadata are in [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE).

## Contact

Kaan Kara (karak26@itu.edu.tr) and Ali Cakmak (ali.cakmak@itu.edu.tr),
Istanbul Technical University. Questions and bug reports are welcome through
[GitHub issues](https://github.com/itu-bioinformatics-database-lab/metabolic-information-flow/issues).

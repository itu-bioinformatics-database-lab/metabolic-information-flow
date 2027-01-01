# metabolic-information-flow

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)

Code and aggregate results for

> K. Kara and A. Cakmak, **"Topological Signatures of Biological Information Flow in Diseases,"**
> *IEEE Transactions on Computational Biology and Bioinformatics* (under review).

How is variability between individuals transmitted from the transcriptome to metabolism, and do diseases change it? The
transcriptome is passed through the gene–protein–reaction (GPR) rules of Recon3D and Human-GEM, and four questions are
asked: how much variability enters the network and how much is buffered, how redundant the reactions are, whether the
dependence between genes and metabolites decays with network distance, and how well the inferred reaction layer agrees with
measured metabolites. Every result is compared with an explicit null model.

![Overview of the analysis](docs/workflow.png)

## Contents

- [Installation](#installation)
- [Reproduce the figures and tables](#reproduce-the-figures-and-tables)
- [Test run on synthetic data](#test-run-on-synthetic-data)
- [Running on the study data](#running-on-the-study-data)
- [Quantities](#quantities)
- [Repository layout](#repository-layout)
- [Data availability](#data-availability)
- [Citation](#citation)

## Installation

```bash
git clone https://github.com/itu-bioinformatics-database-lab/metabolic-information-flow.git
cd metabolic-information-flow

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

or `conda env create -f environment.yml && conda activate infoflow`. The code was tested with Python 3.11 on Linux. No
optimization solver is needed.

## Reproduce the figures and tables

Figures 2–6, S1 and S2 and Supplementary Tables S1–S26 are computed from the aggregate results in [`results/`](results/),
without access to any individual-level data and in less than a minute:

```bash
python article/make_figures.py     # writes figures/
python article/make_tables.py      # writes supplementary_tables/
```

`python article/check_kidney_cohorts.py` repeats the comparison of the regimes without the two ccRCC cohorts, whose specimens
include several regions per tumor (Supplementary Note S4). [`results/README.md`](results/README.md) lists which file belongs to which figure and table.

## Test run on synthetic data

```bash
bash tests/run_tests.sh /tmp/infoflow_test 4
```

generates small synthetic versions of all inputs, runs every stage, and checks the results, including planted effects with a
known direction. It needs no network access and takes a few minutes.

## Running on the study data

### 1. Input data

| Data | Source | Access |
|---|---|---|
| Recon3D (`Recon3D.json`) | [BiGG](http://bigg.ucsd.edu/models/Recon3D) | public |
| Human-GEM | [SysBioChalmers/Human-GEM](https://github.com/SysBioChalmers/Human-GEM) | public, downloaded by the code |
| Paired tumor cohorts | Benedetti *et al.*, *Nat. Metab.* 2023, and the original studies | public |
| ROSMAP, MayoRNAseq, MSBB | [AD Knowledge Portal](https://doi.org/10.7303/syn2580853) | controlled access |
| TCGA | [NCI Genomic Data Commons](https://portal.gdc.cancer.gov) | public, downloaded by the code |
| GSE132903, GSE68719, GSE64810 | [NCBI GEO](https://www.ncbi.nlm.nih.gov/geo) | public, downloaded by the code |
| SEA-AD | [AWS Open Data](https://registry.opendata.aws/allen-sea-ad-atlas) | public, downloaded by the code |
| Perturb-seq (Replogle *et al.*, *Cell* 2022), DepMap 24Q4 | Figshare | public, downloaded by the code |

The paired cohorts are expected in this layout:

```
<data>/
├── datasets/
│   ├── Transcriptomics_Datasets/geneData_<cohort>.csv    breast, ccRCC3, ccRCC4, coad, pdac, prostat (and AD, MCI)
│   └── Metabolomics_Datasets/metabData_<cohort>.csv      same specimens in the same order
└── processed_by_cohort/
    ├── ROSMAP/       transcriptomics_processed.csv, metabolomics_processed.csv, *_metadata.csv
    └── MayoRNASeq/   transcriptomics_processed.csv, metabolomics_processed.csv, *_metadata.csv
```

Tumor tables are paired by row, and the labels of both layers are checked for agreement. ROSMAP and MayoRNAseq are paired by
identifier.

### 2. Configuration and downloads

```bash
python write_config.py --data-root <data> --project <work> --recon <path>/Recon3D.json
for f in replication extension seaad reactions enlarged_rosmap; do cp config/$f.example.json <work>/$f.json; done   # edit the paths

python fetch_resources.py --config <work>/config.json                       # HGNC, UniProt and RefMet names
python run_replication.py --config <work>/replication.json --stage fetch    # TCGA, ESTIMATE gene sets, AMP-AD files
python run_extension.py   --config <work>/extension.json   --stage fetch    # GEO series and further TCGA projects
python run_seaad.py       --config <work>/seaad.json       --stage fetch    # about 70 GB streamed, stored as summed profiles
```

### 3. Analyses

```bash
python run_pipeline.py        --config <work>/config.json --threads 64
python run_reactions.py       --config <work>/reactions.json --stage all
python run_variability.py     --config <work>/reactions.json --stage all
python run_enlarged_rosmap.py --config <work>/enlarged_rosmap.json
```

[`slurm/run_all.sbatch`](slurm/run_all.sbatch) contains the same commands for a Slurm cluster. Stages that are complete are
skipped when a script is started again. Random seeds are fixed in the configuration files.

## Quantities

For a reaction with alternative routes (isozymes or complexes), the genes of a rule are combined by the minimum (AND) and the
sum (OR) on the linear scale. All variances are taken across the individuals of one group, on the log2 scale.

| Quantity | Definition | Code |
|---|---|---|
| Input variability | capacity-weighted variance of the genes, `V_in` | `run_variability.py`, stage `gain` |
| Canalization Index | `CI = 1 − V_out / V_in`, with `V_out` the variance of the reaction | stage `gain` |
| Ceiling | CI after shuffling the individuals gene by gene (independent routes) | `canal/stats.py` |
| Gain | `log2(V_out / V_in)` | stage `gain` |
| Coordination `K` | `log2` of `V_out` over its value for independent routes | `canal/stats.py` |
| Route entropy `H` | Shannon entropy of the capacity shares of the routes, per individual | `canal/rules.py` |
| Excess MI | mutual information minus its mean after permutation | stage `network` |
| Attenuation exponent `β` | best power law of excess MI against network distance `L` | `article/common.py` |

**Null models.** *Matched genes*: every gene of every rule is replaced by a non-metabolic gene with a similar mean and SD.
*Labels*: disease labels are permuted. *Network*: genes and metabolites are permuted among nodes of similar degree, and the
network is rewired with preserved degrees. *Simulations*: cohorts with known effects, on the real GPR rules.

Hypotheses and acceptance criteria were written down before the respective results were seen
([`docs/analysis_plan_1.md`](docs/analysis_plan_1.md), [`docs/analysis_plan_2.md`](docs/analysis_plan_2.md)). Their outcome,
including the criteria that were not met, is listed in Supplementary Note S5 of the article.

## Repository layout

```
run_pipeline.py          paired cohorts: mapping, mutual information, long-range pairs, resampling, agreement with metabolites
run_reactions.py         coordination and route entropy (bulk and cell classes), simulations, knockdown, dependency
run_variability.py       input variability, CI and gain, isozyme replication, network distance, tests over study units
run_enlarged_rosmap.py   AD1 and MCI in the enlarged ROSMAP cohorts
run_replication.py       cohort construction and downloads: TCGA and AMP-AD
run_extension.py         cohort construction and downloads: GEO and single-nucleus profiles
run_seaad.py             download and pseudobulk profiles of SEA-AD
write_config.py, fetch_resources.py
infoflow/                loading and pairing of cohorts, identifier mapping, Recon3D graph, mutual information
canal/                   GPR rules, variability budget, coordination, route entropy, matched genes, benchmark
article/                 figures and tables of the article from results/
config/                  example configurations
docs/                    analysis plans and workflow figure
figures/, supplementary_tables/
results/                 aggregate results of the published analysis
slurm/, tests/
```

`run_replication.py`, `run_extension.py` and `run_seaad.py` also contain exploratory analyses (stage `analyze`: survival,
associations with neuropathology) that are not part of the article.

## Data availability

The repository contains aggregate results only. Individual-level data must be requested from the providers listed above. The
acknowledgment statements required by the data providers are given in Supplementary Note S6 of the article.

## Citation

Please cite the article above. Citation metadata are in [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE)

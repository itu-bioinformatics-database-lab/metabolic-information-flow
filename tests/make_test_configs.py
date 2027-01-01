"""Configuration files for the test run on synthetic data.   make_test_configs.py <folder> <threads>"""

import json
import sys

d, threads = sys.argv[1], int(sys.argv[2])


def write(name, config):
    with open(f"{d}/{name}.json", "w") as f:
        json.dump({**config, "threads": threads}, f, indent=1)


write(
    "replication",
    {
        "orig_config": f"{d}/config.json",
        "results_dir": f"{d}/results/replication",
        "zip_path": f"{d}/results/replication.zip",
        "tcga_dir": f"{d}/tcga",
        "estimate_json": f"{d}/estimate_gene_sets.json",
        "ampad_roots": [f"{d}/ampad"],
        "ampad_download_dir": f"{d}/ampad_download",
        "tcga_projects": ["TCGA-AAA", "TCGA-BBB", "TCGA-CCC"],
        "min_group": 15,
    },
)
write(
    "extension",
    {
        "replication_config": f"{d}/replication.json",
        "results_dir": f"{d}/results/extension",
        "zip_path": f"{d}/results/extension.zip",
        "tcga_pan_dir": f"{d}/tcga_pan",
        "tcga_cdr_csv": f"{d}/tcga_cdr.csv",
        "tcga_api_clin_csv": f"{d}/tcga_api_clinical.csv",
        "geo_dir": f"{d}/geo",
        "snrna_roots": [f"{d}/snrna"],
    },
)
write(
    "seaad",
    {
        "orig_config": f"{d}/config.json",
        "results_dir": f"{d}/results/seaad",
        "zip_path": f"{d}/results/seaad.zip",
        "data_dir": f"{d}/seaad_data",
        "source": f"{d}/seaad_mirror",
        "meta_urls": {k: f"{d}/seaad_mirror/meta/{k}.xlsx" for k in ("donor", "cps")},
        "dl_workers": min(threads, 4),
    },
)
write(
    "reactions",
    {
        "orig_config": f"{d}/config.json",
        "extension_config": f"{d}/extension.json",
        "seaad_config": f"{d}/seaad.json",
        "estimate_json": f"{d}/estimate_gene_sets.json",
        "results_dir": f"{d}/results/reactions",
        "zip_path": f"{d}/results/reactions.zip",
        "data_dir": f"{d}/reactions_data",
        "state_dir": f"{d}/state",
        "h5seurat_dirs": [f"{d}/h5seurat"],
        "seaad_source": f"{d}/seaad_mirror",
        "human_gem_url": f"{d}/Human-GEM.yml",
        "figshare_perturb": {"toy": f"{d}/perturb/toy.h5ad"},
        "figshare_depmap": {k: f"{d}/depmap/{k}" for k in ("expression.csv", "effect.csv", "model.csv")},
        "cell_workers": min(threads, 4),
        "dl_workers": min(threads, 4),
        # small numbers of permutations and maps, so that the test takes minutes
        "n_perm": 60,
        "n_boot": 12,
        "n_dec": 6,
        "n_maps": 20,
        "n_maps_level": 5,
        "n_maps_depmap": 30,
        "n_calibration": 1,
        "calibration_perm": 20,
        "min_nuclei": 20,
        "cell_chunk": 1500,
        "cell_maps": 3,
        "max_residual": 0.5,
        "bench_reps": 1,
        "bench_perm": 20,
        "cond_perm": 20,
        "g_maps": 5,
        "g_boot": 10,
        "g_perm": 20,
        "g_dec": 2,
        "sw_maps": 10,
        "sw_maps_tumor": 5,
        "pair_draws": 10,
        "qap": 20,
        "n_rewired": 2,
        "mi_perm": 3,
    },
)

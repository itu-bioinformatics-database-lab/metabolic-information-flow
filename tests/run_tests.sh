#!/bin/bash
# Runs every stage on small synthetic data and checks the results.   tests/run_tests.sh <scratch folder> [threads]
set -euo pipefail
DIR=$1
THREADS=${2:-4}
cd "$(dirname "$0")/.."
rm -rf "$DIR" && mkdir -p "$DIR" && DIR=$(cd "$DIR" && pwd)

python tests/make_fixture.py "$DIR"
python tests/make_canal_fixture.py "$DIR"
python tests/make_replication_fixture.py "$DIR"
echo '{"n_perm_sample_labels": 200, "n_perm_gene_labels": 10, "n_perm_mi": 100, "n_perm_mi_resampling": 20, "n_rewired_networks": 2, "n_resamples": 3, "n_bootstrap": 50}' > "$DIR/config_overrides.json"
python write_config.py --data-root "$DIR" --project "$DIR" --recon "$DIR/recon3D.json" --threads "$THREADS"
python tests/make_extension_fixture.py "$DIR"
python tests/make_canal_fixture.py "$DIR" nuclei
python tests/make_seaad_fixture.py "$DIR"
python tests/make_test_configs.py "$DIR" "$THREADS"

echo "== paired cohorts"
python tests/test_equivalence.py "$DIR/config.json"
python run_pipeline.py --config "$DIR/config.json" --threads "$THREADS" > "$DIR/pipeline.log" 2>&1
echo "== reactions"
python run_seaad.py --config "$DIR/seaad.json" --stage fetch > "$DIR/seaad_fetch.log" 2>&1
python run_reactions.py --config "$DIR/reactions.json" --stage all > "$DIR/reactions.log" 2>&1
python tests/check_reactions.py "$DIR/results/reactions"
echo "== variability, network distance, study units"
python run_variability.py --config "$DIR/reactions.json" --stage all > "$DIR/variability.log" 2>&1
python tests/check_variability.py "$DIR/results/reactions"
echo "== summary over cohorts"
python summarize.py --config "$DIR/reactions.json" > "$DIR/summary.log" 2>&1
test -s "$DIR/results/reactions/14_summary/attenuation_models.csv"
echo "All tests passed."

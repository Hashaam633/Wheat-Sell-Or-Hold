#!/usr/bin/env bash
# The registered U.S. test, start to finish. Inputs: external_us/data/nass_prices_received_{wheat,corn,soybeans}.csv and
# external_us/data/fedfunds.csv (see external_us/README.md). About two to three hours on two processor cores.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-SkylakeX}"            # as in run_all.sh; set OPENBLAS_CORETYPE= to let OpenBLAS choose
mkdir -p external_us/results
sha256sum external_us/data/nass_prices_received*.csv external_us/data/fedfunds.csv | tee external_us/results/input_checksums.txt
python external_us/us_panel.py
python external_us/us_forecast.py
python external_us/us_test.py | tee external_us/results/us_test_output.txt
sha256sum external_us/results/us_*.csv.gz external_us/results/us_results.json > external_us/results/output_checksums.txt

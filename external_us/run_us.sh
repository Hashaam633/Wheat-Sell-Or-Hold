#!/usr/bin/env bash
# The registered U.S. test, start to finish. Inputs: external_us/data/nass_prices_received_{wheat,corn,soybeans}.csv and
# external_us/data/fedfunds.csv (see external_us/README.md). About two to three hours on two processor cores.
set -euo pipefail
cd "$(dirname "$0")/.."
# The test may run only after the protocol is registered. external_us/registration.txt holds the OSF link and the time of filing.
grep -q "osf.io/" external_us/registration.txt 2>/dev/null || { echo "external_us/registration.txt with the OSF link is missing: register the protocol first." >&2; exit 1; }
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-SkylakeX}"            # as in run_all.sh; set OPENBLAS_CORETYPE= to let OpenBLAS choose
mkdir -p external_us/results
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ), code $(git rev-parse HEAD 2>/dev/null || echo unknown)" >> external_us/results/run_times.txt
sha256sum external_us/data/nass_prices_received*.csv external_us/data/fedfunds.csv | tee external_us/results/input_checksums.txt
python external_us/us_panel.py
python external_us/us_forecast.py
python external_us/us_test.py | tee external_us/results/us_test_output.txt
sha256sum external_us/results/us_*.csv.gz external_us/results/us_results.json > external_us/results/output_checksums.txt
echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> external_us/results/run_times.txt

#!/usr/bin/env bash
# The second registered U.S. test, start to finish. Inputs: external_us2/data/nass_prices_received_{sorghum,barley,oats,spring_wheat}.csv (see README.md) and the interest rates of the first test
# (external_us/data/fedfunds.csv). One to two hours on two processor cores.
set -euo pipefail
cd "$(dirname "$0")/.."
# The test may run only after the protocol is registered. external_us2/registration.txt holds the OSF link and the time of filing.
grep -q "osf.io/" external_us2/registration.txt 2>/dev/null || { echo "external_us2/registration.txt with the OSF link is missing: register the protocol first." >&2; exit 1; }
export OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-SkylakeX}"            # as in the first test; set OPENBLAS_CORETYPE= to let OpenBLAS choose
mkdir -p external_us2/results; R=external_us2/results
cp external_us/data/fedfunds.csv external_us2/data/fedfunds.csv
echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ), code $(git rev-parse HEAD 2>/dev/null || echo unknown)" >> $R/run_times.txt
{ python -VV; uname -srm; python -m pip freeze 2>/dev/null || true; } > $R/environment.txt
sha256sum external_us2/data/nass_prices_received_*.csv external_us2/data/fedfunds.csv | tee $R/input_checksums.txt
python external_us2/panel2.py
python external_us2/forecast2.py
python external_us2/second_test.py | tee $R/second_test_output.txt
sha256sum $R/us_forecasts_*.csv.gz $R/ensemble.csv.xz $R/second_test.json $R/second_test_sales.csv.gz $R/second_test_years.csv > $R/output_checksums.txt
echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> $R/run_times.txt

#!/bin/bash
# Run the whole analysis of the wheat paper again on a Mac, from a fresh copy of the code, and compare the results with the
# stored ones (docs/analysis_spec_v1.23.md, part 2). Start it in Terminal:
#
#     bash rerun_on_mac.sh
#
# It may be started again at any time. Everything it installs or makes is in one folder, wheat_rerun in the home folder.
set -u -o pipefail
COMMIT="${COMMIT:-c57add1a7dbdf1168805157b55020d0e42b8a441}"
REPO="${REPO:-https://github.com/Hashaam633/Wheat-Sell-Or-Hold.git}"
DIR="${DIR:-$HOME/wheat_rerun}"
TOOLS="$DIR/tools"
export UV_CACHE_DIR="$TOOLS/cache" UV_PYTHON_INSTALL_DIR="$TOOLS/python" MPLBACKEND=Agg

say() { printf '\n== %s\n' "$*"; }
stop() { printf '\nSTOPPED: %s\nIf you do not know what to do, please send a photo of this window to Hashaam.\n' "$*"; exit 1; }

say "Step 1 of 5: tools"
if [ "$(uname)" = Darwin ] && ! xcode-select -p >/dev/null 2>&1; then
  xcode-select --install
  stop "Apple's command line tools are missing. A window has opened: click Install, wait until it has finished, then start this script again."
fi
mkdir -p "$TOOLS" "$DIR/repo" || stop "the folder $DIR could not be made."
[ -x "$TOOLS/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$TOOLS" sh >/dev/null 2>&1
[ -x "$TOOLS/uv" ] || stop "the tool uv could not be downloaded. Check the internet connection and start again."
PATH="$TOOLS:$PATH"

say "Step 2 of 5: the code and the data (a download of about 80 MB)"
cd "$DIR/repo" || stop "the folder $DIR/repo is missing."
[ -d .git ] || git init --quiet
git fetch --quiet --depth 1 "$REPO" "$COMMIT" || stop "the download failed. Check the internet connection and start again."
git checkout --quiet --force --detach FETCH_HEAD || stop "the code could not be unpacked."
VERSION=$(git rev-parse --short HEAD); ZIP="wheat_rerun_report_$VERSION.zip"      # the file name says which version ran
echo "code version $VERSION"

say "Step 3 of 5: Python and its libraries"
[ -x .venv/bin/python ] || uv venv --quiet --python 3.13 .venv || stop "Python could not be installed."
uv pip install --quiet -r requirements.txt -r requirements-tests.txt || stop "the libraries could not be installed."
. .venv/bin/activate
starts() { python -c "import lightgbm" >/dev/null 2>&1; }
if ! starts && command -v install_name_tool >/dev/null; then                                # LightGBM looks for the library libomp, which
  P=$(python -c "import os, sklearn; print(os.path.dirname(os.path.dirname(sklearn.__file__)))")    # scikit-learn brings along: show it the way
  install_name_tool -add_rpath "$P/sklearn/.dylibs" "$P/lightgbm/lib/lib_lightgbm.dylib" 2>/dev/null
  codesign --force --sign - "$P/lightgbm/lib/lib_lightgbm.dylib" 2>/dev/null
fi
if ! starts && command -v brew >/dev/null; then brew install libomp; fi
starts || { python -c "import lightgbm" 2>&1 | tail -5; stop "the library LightGBM does not start. It needs libomp: with Homebrew (https://brew.sh) type  brew install libomp  and start this script again."; }
python -c "import arch, matplotlib, quantile_forest, scipy, sklearn, statsmodels" || stop "a library does not start."
echo "all libraries start"

say "Step 4 of 5: the analysis (about an hour; leave the Mac plugged in and this window open)"
rm -f "$DIR"/rerun_log.txt "$DIR"/rerun_summary.txt "$DIR"/rerun_report.json "$DIR"/paper_numbers.json "$DIR"/risk_information_rows.csv.gz "$DIR"/safety_first_audit_rows.csv "$DIR"/rerun_differences_by_field.csv
AWAKE=""; command -v caffeinate >/dev/null && AWAKE="caffeinate -i"                          # keeps the Mac awake
N=$(grep -c 'step [a-z_0-9]*\.py' run_all.sh); date
$AWAKE bash run_all.sh 2>&1 | tee "$DIR/rerun_log.txt" | awk -v n="$N" '/^==>/ { i++; printf "[%d of about %d] %s\n", i, n, $2; fflush() }'
CODE=${PIPESTATUS[0]}; date

say "Step 5 of 5: comparison with the stored results"
if [ "$CODE" = 0 ]; then
  python code/compare_run.py 2>&1 | tee "$DIR/rerun_summary.txt"
  printf '\nChecks inside the run: ' | tee -a "$DIR/rerun_summary.txt"
  grep -E 'ALL MATCH|SOME MISMATCH|[0-9]+ (passed|failed)' "$DIR/rerun_log.txt" | tr '\n' ' ' | tee -a "$DIR/rerun_summary.txt"; echo
  cp results/rerun_report.json results/paper_numbers.json results/risk_information_rows.csv.gz results/safety_first_audit_rows.csv "$DIR" 2>/dev/null
  cp results/rerun_differences_by_field.csv "$DIR" 2>/dev/null                                # written since draft v1.25
else
  { echo "The analysis stopped with an error (code $CODE). The last lines were:"; tail -15 "$DIR/rerun_log.txt"; } | tee "$DIR/rerun_summary.txt"
fi
cd "$DIR" && rm -f "$ZIP"
zip -q "$ZIP" rerun_log.txt rerun_summary.txt rerun_report.json paper_numbers.json risk_information_rows.csv.gz safety_first_audit_rows.csv rerun_differences_by_field.csv 2>/dev/null
[ -f "$ZIP" ] || stop "the report could not be packed. Please send the file $DIR/rerun_log.txt to Hashaam."
printf '\nDONE. Please send this file to Hashaam:\n    %s/%s\n' "$DIR" "$ZIP"
[ "$(uname)" = Darwin ] && open -R "$ZIP"
exit 0

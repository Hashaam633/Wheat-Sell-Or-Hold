#!/usr/bin/env bash
# Rerun the analysis from the panels in data/derived to the numbers in results/paper_numbers.json.
#
#   bash run_all.sh                    full run (about two hours on 2 CPU cores)
#   SKIP_FORECASTS=1 bash run_all.sh   keep the stored local forecasts (saves about 8 minutes)
#   REBUILD_PANELS=1 bash run_all.sh   first rebuild the panels from the raw files (download them first, see data/README.md)
#
# The deep-learning and foundation-model forecasts come from colab/wheat_benchmark_colab.ipynb (GPU);
# their outputs are stored in results/colab_raw/ and are not rerun here. The same holds for the 15 new trainings of
# DeepAR and the transformer (gpu/retrain_deep_models.py), which are stored in results/deep_refits/.
#
# Exact reproduction: the stored results match OpenBLAS's AVX-512 kernels (SkylakeX) exactly. OpenBLAS picks its
# kernels by CPU, and with other kernels (for example Haswell/AVX2) the SARIMA, ETS and MS-AR fits of statsmodels differ
# in about the fourth significant digit, which changes some decisions close to break-even and so some reported numbers.
# On a CPU with AVX-512 this script therefore asks for the SkylakeX kernels unless OPENBLAS_CORETYPE is already set
# (OPENBLAS_CORETYPE=Haswell bash run_all.sh shows the difference). Some environments preset OPENBLAS_CORETYPE (for
# example to Haswell); there, run OPENBLAS_CORETYPE=SkylakeX bash run_all.sh. Without AVX-512 the run completes, but
# not bit for bit.
set -euo pipefail
if [ -z "${OPENBLAS_CORETYPE:-}" ] && grep -qw avx512f /proc/cpuinfo 2>/dev/null; then export OPENBLAS_CORETYPE=SkylakeX; fi
echo "OpenBLAS kernels: ${OPENBLAS_CORETYPE:-chosen by OpenBLAS for this CPU}"
cd "$(dirname "$0")/code"

step() { echo; echo "==> $*"; python "$@"; }

if [ "${REBUILD_PANELS:-0}" = "1" ]; then
  step build_monthly_panel.py      # monthly_panel.csv, cpi_urban_general.csv
  step parse_pbs_wholesale.py      # pbs_wholesale_wheat.csv (official wholesale prices, Table 145)
  step build_colab_panel.py        # colab_panel.csv, panel_flags.csv, panel_series_info.csv
fi

step test_mix_floor.py             # unit tests of the support-price floor mixture (Equation 1)
if [ "${SKIP_FORECASTS:-0}" != "1" ]; then
  step benchmark_local.py          # results/local_forecasts.csv.gz (10 local models)
fi
step leakage_test.py               # deleting the data after an origin leaves every local forecast unchanged
step ingest_colab.py               # results/colab_forecasts.csv.gz (DeepAR, TFT, foundation models)
step score_benchmark.py            # forecast scores, recalibration, model confidence set, Romano-Wolf
step fx_check.py                   # Kaggle exchange rates against the State Bank and World Bank series (data check, v1.14)
step decisions_v3.py               # sell-or-hold decisions and the primary test (H1)
step secondary_v3.py               # H2-H6, cost grid, cash deadlines, other panels, leave-one-season-out, every forecaster
step mean_point_check.py           # the mean instead of the median as the point forecast (exploratory)
step partial_sales_v3.py           # exploratory partial-sales rule
step rule_d_v3.py                  # rule D: copula paths and least-squares Monte Carlo
step sensitivity_v3.py             # repeated WFP values, real terms, without Quetta
step execution_lag.py              # each decision one month before the sale (exploratory, v1.14)
step decision_boundary.py          # when point and probabilistic advice can differ: the wedge and the break-even band (exploratory, v1.15)
step swap_test.py                  # center-versus-shape swap test between forecasters (exploratory, v1.15)
step power_v3.py                   # minimum detectable effects (two designs)
step ablation_m5_v3.py             # M5 without the world-price term / without the floor
step trade_state.py                # monthly state of the wheat import and export channels from the checked timeline (v1.15)
step m5_trade.py                   # trade-aware M5: world-price pull only while the relevant channel is open (exploratory, v1.15)
step m5_fx_decomposition.py        # M5's world-price pull split into the exchange-rate and dollar-wheat-price parts (exploratory, v1.20)
step safety_first.py               # safety-first farmer with the cost of production as reference point (exploratory, v1.15)
step season_table.py               # every season-level difference behind H1 and H6; validation panel without 2024 (v1.18)
step point_risk.py                 # the median with a spread from its own past errors (exploratory, v1.18)
step risk_information.py           # six ways of turning the recalibrated ensemble's forecasts into advice: rule B and the safety-first rule (exploratory, v1.21)
step risk_pair.py                  # recent errors against the model's distribution, directly; windows, risk aversion, one-month lag (exploratory, v1.22)
step decision_accounting.py      # whose advice changed the sale; influence of one and two harvests; the split of the error windows in 2025 (exploratory, v1.23)
step safety_first_audit.py         # the two steps of the safety-first rule: safe months and the fallback; other costs (exploratory, v1.22)
step safety_proceeds.py          # protection and proceeds under both fallbacks, with and without 2025; every sale below cost (exploratory, v1.23)
step risk_scores.py                # the descriptions of risk compared by proper scores, over all forecasts and at the cost of production (exploratory, v1.22)
step second_chain.py               # the main comparison and these scores computed a second time by a program that shares no code with the others (v1.22)
step matched_scores.py           # forecast scores on the forecasts that a sale could use (exploratory, v1.23)
step fixed_storage.py              # a storage cost that does not move with the wheat price (exploratory, v1.18)
step decile_scores.py              # foundation models scored on the deciles that every model issues (v1.18)
step mutation_test.py              # look-ahead audit: random data after each origin change no forecast or decision (v1.18)
step data_audit.py                 # repeated, filled and corrected prices; the ensemble without the Lahore-Multan average (exploratory, v1.22)
step unit_check.py               # the wholesale row of 2024-25: a second record, and the models refitted without it (exploratory, v1.23)
step deep_refits.py                # DeepAR and the transformer trained again 15 times by a co-author: every sale rebuilt with the new forecasts, about 5 minutes (exploratory, v1.25)
step second_chain_networks.py      # the same 15 runs computed a second time by the second program (v1.25)
step rerun_differences.py          # the analysis on a co-author's Apple computer, compared entry by entry (v1.25)
step ../external_us/us_extra.py    # descriptive numbers on the registered U.S. test, from its stored sales (v1.26; the test itself: external_us/run_us.sh)
step ../external_us/us_edge.py     # the U.S. sales with the forecasts issued exactly 36 months before counted as recent errors too, about 4 minutes (exploratory, v1.27)
step ../external_us/check_us.py    # the second program for the U.S. test, from the stored average forecast to every sale and both intervals (v1.26, v1.27)
step ../external_us/us_years.py    # the 42 yearly numbers of the U.S. test, other crop weights, the harvests of 2013 to 2025 in both countries (described, v1.28)
step ../external_us/us_gross_net.py  # do the two ways agree in the U.S. test, or do their gains and losses cancel? (exploratory, v1.28)
step ../external_us/us_burden.py   # a shortfall that costs something each time (exploratory, v1.28)
step ../external_us/us_carry.py    # how far the U.S. results carry: other costs, other prices, single states, the settings within one point (described, v1.29)
step ../external_us/check_trail.py # registered files, downloads and results against their recorded checksums; the order of the times (v1.28)
step unit_check_networks.py        # the same row and the two neural networks, from their stored refits results/network_row_refits.csv.gz (exploratory, v1.24)
step forecast_audit.py             # misses by side and lead, cut tails, payoffs of zero or less, foundation models on a common window (exploratory, v1.22)
if [ "${OPENBLAS_CORETYPE:-}" = "SkylakeX" ]; then
  echo; echo "==> kernel_check.py (Haswell kernels)"; OPENBLAS_CORETYPE=Haswell python kernel_check.py   # results/other_kernel_forecasts.csv.gz (v1.22)
  step convergence_check.py          # did the maximum-likelihood fits converge, with these kernels and with Haswell's (v1.22)
  OPENBLAS_CORETYPE=Haswell python convergence_check.py other   # results/convergence.json
fi
step theory_checks.py              # errors of Equation 7, what followed the switches, near ties, the other kernels (exploratory, v1.22)
step switch_errors.py            # the error of Equation 7 in the months in which the advice differs (exploratory, v1.23)
step screen_payoff.py            # what the screen would lose (exploratory, v1.23)
step worked_decisions.py           # two decisions written out in rupees (v1.22)
step decision_trace.py           # one decision from its inputs to the sale; the threshold grid; the sales that cut tails change (v1.23)
step threshold_trace.py            # the waiting threshold sale by sale; Lahore and Multan in 2025 (exploratory, v1.24)
step model_sets.py                 # which sales change with the seven models of the U.S. test instead of eleven (exploratory, v1.24)
step window_edge.py                # the month at the edge of the window of recent errors (exploratory, v1.27)
step advice_stability.py           # advice that changes with the random start of the networks, and when close calls come (exploratory, v1.27, v1.28)
step gross_net.py                  # how often and how much two ways differ, where gains and losses cancel, other intervals (exploratory, v1.28)
step crossed_forecasts.py          # the median of one ensemble with the risk around the median of the other (exploratory, v1.28)
step same_inputs.py                # LightGBM and the forest fitted again with the inputs of the U.S. test, about 5 minutes (exploratory, v1.29)
step carry.py                      # how far the Pakistani results carry: other costs, other prices, single markets (described, v1.29)
step utility_value.py              # the sales scored by the utility that chose them, for risk aversion 1 to 5; one number instead of a distribution; a noise level; since v1.31 all past errors, plans that spread the sale and other wealth; since v1.32 decisions a month earlier and single harvests (exploratory)
step ../external_us/us_utility.py  # the same for the U.S. sales, about 4 minutes (exploratory, v1.30 to v1.32)
step value_split.py                # the gain of the distribution split into diversification, the size of the risk and the shape of the distribution; a farmer who believes in another size of the risk (exploratory, v1.33)
step ../external_us/us_split.py     # the same for the U.S. sales, about 12 minutes (exploratory, v1.33)
step split_orders.py                # the gain split in both orders; right and wrong sizes of the risk compared directly; the size of today against the usual size (exploratory, v1.34)
step ../external_us/us_orders.py    # the same for the U.S. sales, about 7 minutes (exploratory, v1.34)
step orders_extra.py                # these farmers against a sale at harvest, their average revenue, and how lopsided the distributions are (described, v1.34)
step versions_over_half.py           # every version of the advice against half at harvest at both times of decision, with and without the harvest of 2008; one sale by the size of the risk against the distribution (exploratory, v1.35)
step ../external_us2/check_average.py  # the second program for the second U.S. test, from the stored average forecast to every sale, both steps and the other comparisons, about 1 minute (v1.36; the test itself: external_us2/run_us2.sh)
step ../external_us2/compare.py   # the first three crops next to the new ones, for a figure and a table (described, v1.36)
step simple_rules.py               # two rules without any description of the risk against the distribution, for the farmer who avoids low prices, about 2 minutes (exploratory, v1.38)
step simple_rules_check.py         # the same sales found by a second program, about 1.5 minutes (v1.38)
step placebo_world_price.py        # placebo world prices with scrambled timing (exploratory; about 20 minutes)
step gap_predictive_test.py        # does the price gap predict price changes? all 16 series (exploratory)
step world_price_checks.py         # concentration of the world-price gain, placebo ranks, resampled pull coefficients (exploratory, v1.22)
step risk_sensitivity.py           # more risk aversion and utility over net value (exploratory, v1.9)
step diagnostics.py                # M5 world-price coefficient, recalibration path, floor decisions, repeated prices (v1.9)
step gap_by_harvest.py           # the gap to the world price in every harvest next to what M5 did and earned (exploratory, v1.23)
step recalibration_variants.py     # recalibration per horizon, faster, with forgetting, symmetric (exploratory, v1.12)
step support_price_value.py        # what the support price is worth, valued with the forecasts (exploratory, v1.10)
step guarantee_payment_errors.py   # how well the forecasts predicted the support price's payment, in rupees (exploratory, v1.21)
step guarantee_diagnostics.py      # bias, absolute error and concentration of those errors; a payment forecast from recent errors (exploratory, v1.22)
step guarantee_parts.py          # the payment in three parts: chance, size, expected payment (exploratory, v1.23)
step support_price_design.py       # choosing the level; a guarantee set from the forecast (exploratory, v1.11)
step guarantee_exposure.py         # the guarantee's loss ratios and value per rupee at constant exposure, with season-bootstrap ranges (exploratory, v1.13-v1.14)
step floor_access.py               # sell-or-hold with access to the support price at harvest (exploratory, v1.11)
step cash_credit_farmgate.py       # cash needs with or without credit; farm-gate margins (exploratory, v1.11)
step prospective_2026.py evaluate  # scores the registered 2026/2027 forecasts once new prices are in the panel (pending until then)
step prospective_2027.py evaluate  # second addendum: the trade-aware M5's 2027 forecasts and the 2027 season (pending until then)
step make_figures_v3.py            # figures/fig2-fig9 (in the supplement or older)
step make_figures_v123.py          # the six figures of the main text and six of the supplement
step headline_numbers.py           # docs/headline_numbers.csv: file and entry behind every number of the abstract and the conclusion (v1.24)
step make_paper_numbers.py         # results/paper_numbers.json (every number in the paper)
step verify_numbers.py             # independent recomputation of key numbers
echo; echo "==> unit tests"; (cd .. && python -m pytest -q tests)   # tests/test_core.py (v1.18)

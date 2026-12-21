# When does probabilistic forecasting pay? Wheat sell-or-hold decisions in Pakistan

Code and data for the paper *When Does Probabilistic Forecasting Pay? Evidence From Wheat Sell-or-Hold Decisions in Pakistan*.

[![Analysis plan (OSF)](https://img.shields.io/badge/Analysis%20plan-OSF-blue)](https://osf.io/cgj2a)
[![License](https://img.shields.io/badge/License-See%20LICENSE-lightgrey)](LICENSE)

The study asks whether farmers who store wheat after harvest make better sell-or-hold decisions when they act on a full probabilistic price forecast rather than on a single point forecast. It benchmarks twelve forecasting approaches (seasonal benchmarks, SARIMA, exponential smoothing, an error-correction regression, a Markov-switching model, LightGBM, quantile regression forests, DeepAR, a temporal fusion transformer, a regime-aware model and an ensemble), plus four zero-shot foundation models, on monthly wheat prices in Pakistan from 2013 to 2026. Every forecast is turned into sell-or-hold decisions for farmers who differ in risk aversion, cost of credit and need for cash, and the hypotheses fixed in the analysis plan are tested on 13 harvest seasons.

All numbers in the paper are generated from the files in `results/` by `code/make_paper_numbers.py`; none is typed by hand.

## Quick start

```bash
pip install -r requirements.txt
bash run_all.sh                     # full rerun, about 35 minutes on 2 CPU cores
SKIP_FORECASTS=1 bash run_all.sh    # keep the stored local forecasts, about 27 minutes
```

The run starts with unit tests of the support-price floor mixture (`code/test_mix_floor.py`) and a leakage test of the local models (`code/leakage_test.py`), and ends with `results/paper_numbers.json` (every number in the paper), the eight figures in `figures/`, and an independent check (`code/verify_numbers.py`) that recomputes key numbers from the row-level files with plain Python.

Tested with Python 3.13 on Linux. `run_all.sh` needs a Unix shell; on Windows, use Git Bash or WSL, or run the scripts in `code/` one by one in the order listed in `run_all.sh`.

## Repository layout

| Folder | Contents |
|---|---|
| `code/` | All analysis scripts, in the order given in `run_all.sh`; `paths.py` sets the folders |
| `colab/` | The Colab notebook that produced the DeepAR, TFT and foundation-model forecasts (needs a GPU) |
| `data/raw/` | Source files that may be redistributed (WFP, World Bank, Kaggle) |
| `data/compiled/` | Support prices by harvest year, compiled from the sources listed in the file |
| `data/derived/` | Panels built from the raw files: the inputs to every model |
| `results/` | Forecasts, scores, decisions, tests and `paper_numbers.json` |
| `results/colab_raw/` | Forecast files written by the Colab notebook |
| `results/archive_v1.0/` | Outputs of draft v1.0, kept only for the correction reported in the paper (see below) |
| `results/archive_v1.1/` | Outputs of drafts v1.1–v1.3, kept only for the second correction reported in the paper (see below) |
| `results/archive_v1.5/` | Outputs of drafts v1.4–v1.5, kept only for the third correction reported in the paper (see below) |
| `figures/` | Figures 1 to 8 of the paper |
| `exploratory/` | The earlier exploratory analysis disclosed in the paper (not part of the registered pipeline) |

See `data/README.md` for every data source, its license, and how to download the files that are not included.

## Pipeline

| Step | Script | Output | Time* |
|---|---|---|---|
| Panels (optional) | `build_monthly_panel.py`, `parse_pbs_wholesale.py`, `build_colab_panel.py` | `data/derived/*` | 1 min |
| Unit tests | `test_mix_floor.py` | stops the run if the floor mixture of Equation 1 is wrong | seconds |
| Local forecasts | `benchmark_local.py` | `results/local_forecasts.csv.gz` | 8 min |
| Leakage test | `leakage_test.py` | `results/leakage_test.csv`: forecasts unchanged when data after the origin are deleted | 20 s |
| GPU forecasts | `colab/wheat_benchmark_colab.ipynb` (on Colab) | `results/colab_raw/*` | about 1 h on a T4 |
| Combine GPU forecasts | `ingest_colab.py` | `results/colab_forecasts.csv.gz` | seconds |
| Scores | `score_benchmark.py` | scores, recalibrated forecasts, model confidence set, Romano–Wolf | 1 min |
| Decisions, H1 | `decisions_v3.py` | `decisions_v3_rows.csv.gz`, `primary_test.csv` | 2 min |
| H2–H6 and checks | `secondary_v3.py` | secondary tests, cost grid, cash deadlines, other panels, leave-one-season-out, every forecaster's probabilistic-minus-point gap | 2 min |
| Mean as point forecast (exploratory) | `mean_point_check.py` | the mean instead of the median as the point forecast | 1 min |
| Partial sales | `partial_sales_v3.py` | exploratory partial-sales rule | 20 s |
| Rule D | `rule_d_v3.py` | dynamic programming over copula paths | 2 min |
| Sensitivity | `sensitivity_v3.py` | repeated values, real terms, without Quetta | 15 s |
| Power | `power_v3.py` | minimum detectable effects (two designs) | 2 min |
| Ablation | `ablation_m5_v3.py` | regime-aware model without each component | 1 min |
| Placebo (exploratory) | `placebo_world_price.py` | M5 rebuilt with 404 world-price series whose timing is scrambled | 20 min |
| Direct test (exploratory) | `gap_predictive_test.py` | does the price gap predict price changes? 16 series pooled and one by one, horizons 1–12 | 15 s |
| Risk aversion (exploratory) | `risk_sensitivity.py` | H1 and H6 with γ = 8 and with utility over net value (production costs half of the May value), with season-level detail | 15 s |
| Diagnostics | `diagnostics.py` | M5 world-price coefficient by refit, recalibration factor path, decisions changed by the floor, repeated prices by regime | 15 s |
| Support-price value (exploratory) | `support_price_value.py`, `floor_forecasts.py` | the support price valued as insurance with the forecasts of M5 without its floor (and SARIMA and the error-correction regression), recalibrated: expected payment, transfer and insurance parts, value to a risk-averse farmer, single-number value, checks, from forecasts made in August, at sowing in November (added in v1.12) and in April; `support_price_value*.csv`, `support_price_value.json` | 15 s |
| Price-guarantee design (exploratory) | `support_price_design.py`, `floor_forecasts.py` | value and cost of the 2027 support price at different levels; a guarantee set at 70-110% of the forecast's expected price, priced with the forecast, with loss ratios 2013-2026; `support_price_design*.csv`, `support_price_design.json` | 15 s |
| Decisions one month before the sale (exploratory, v1.14) | `execution_lag.py` | rule B with each decision taken at the start of the sale month on the forecast from the end of the month before (April forecasts rebuilt for the May decision); H1, H6 and pooled gains next to the main analysis on the same market-seasons; `execution_lag_rows.csv.gz`, `execution_lag.json` | 2 min |
| When the distribution can change a decision (exploratory, v1.15) | `decision_boundary.py` | rule B replayed month by month for the 24 forecasters: the gain from waiting under point and probabilistic advice, the wedge between them, the share of months inside the break-even band, the direction of each difference (v1.21), and the ex-ante value of the distribution with its local bound; `decision_boundary_points.csv.gz`, `decision_boundary_seasons.csv.gz`, `decision_boundary.json` | 1 min |
| Center-versus-shape swap test (exploratory, v1.15) | `swap_test.py` | forecasts that take the median of one forecaster and the shape of another (M5 and SARIMA, raw and recalibrated; M5+R and the recalibrated ensemble), with an exact two-by-two split of each difference in decision value; `swap_test_rows.csv.gz`, `swap_test.json` | 1 min |
| Trade state (v1.15) | `trade_state.py` | the import and export channels open or closed in each month, as public at the end of the month, from the checked timeline `data/compiled/trade_policy_timeline.csv`; every row of the timeline is coded or listed with its reason; `trade_state_monthly.csv` | seconds |
| Trade-aware M5 (exploratory, v1.15) | `m5_trade.py` | M5 with the world-price pull switched off while the channel that would close the gap is closed; rebuilt from the stored SARIMA forecasts, scored on the main benchmark's rows and run through rule B; slopes in open and closed months; `m5_trade_forecasts.csv.gz`, `m5_trade_*.csv`, `m5_trade.json` | 40 s |
| M5's pull split into the exchange rate and the dollar wheat price (exploratory, v1.20) | `m5_fx_decomposition.py` | M5's gap split into the domestic price in dollars, which carries the exchange rate, and the US HRW price in dollars; M5 rebuilt from the stored SARIMA forecasts with a pull on each part alone and on both with separate slopes (with equal slopes the code gives M5's forecasts exactly), scored on the main benchmark's rows and run through rule B on the three panels; the gap at each May split into its parts; `m5_fx_forecasts.csv.gz`, `m5_fx_*.csv`, `m5_fx.json` | 40 s |
| Safety-first farmer (exploratory, v1.15) | `safety_first.py` | rule SF: the farmer first keeps the chance of selling below a reference point (the API cost of production per 40 kg, `data/compiled/wheat_cost_of_production.csv`) under 10 percent, then takes the highest expected value; point and probabilistic advice compared on shortfalls below the cost and on value, for the 24 forecasters, with variants (v1.17: a farm family that keeps part of its crop for home use; the support price's margin over the cost); `safety_first_rows.csv.gz`, `safety_first_summary.csv`, `safety_first_tests.csv`, `safety_first.json` | 2 min |
| How much risk information (exploratory, v1.21) | `risk_information.py` | six ways of turning the recalibrated ensemble's forecasts into advice for the same 60 market-seasons (its median treated as certain, its mean treated as certain, the median plus the spread of its own past errors from all earlier origins or from the previous 36 months, its distribution as issued and after recalibration), each run through rule B and the safety-first rule: sale months, season-level differences with exact sign-flip p-values and intervals, sales below the cost of production; `risk_information_rows.csv.gz`, `risk_information.json` | 5 s |
| Payment forecasts of the support price (exploratory, v1.21) | `guarantee_payment_errors.py`, `floor_forecasts.py` | how well the forecasts of Section 8 predicted what a guarantee at the support price would have paid, in rupees per 40 kg: root mean squared errors of the distribution's expected payment, the single-number value, the value at the expected price, no payment and the share paid in earlier harvests; Brier scores against the frequency in earlier harvests; leave one harvest out; at the floor finally set and at the floor known when each forecast was made; `guarantee_payment_errors_rows.csv`, `guarantee_payment_errors.json` | 10 s |
| Exchange-rate check (v1.14) | `fx_check.py` | the Kaggle USD/PKR series against the State Bank monthly means (July 2015 to November 2023) and the World Bank's official annual averages (2006-2015, `data/compiled/wdi_official_fx_pak.csv`); `fx_check.json` | 2 s |
| Guarantee at constant exposure (exploratory, v1.13) | `guarantee_exposure.py` | the guarantee of Section 8.3 with premiums, payouts and values summed in percent of each market-harvest's expected price, so that every harvest has the same weight, with 90% season-bootstrap ranges (v1.14) (the nominal-rupee sums of `support_price_design.py`, which give the later, high-price harvests more weight, are kept as `*_rs`); expected May 2027 price by market; `guarantee_exposure.json` | 5 s |
| Support price and forecast as substitutes (exploratory) | `floor_access.py` | sell-or-hold rerun for a farmer who can sell at the support price in May and June; `floor_access_decisions.csv`, `floor_access.json` | 10 s |
| Cash needs, credit and farm-gate prices (exploratory) | `cash_credit_farmgate.py` | cash needs met with or without credit; farm-gate margins that change through the season; WFP against wholesale prices; `cash_credit_farmgate*.csv`, `cash_credit_farmgate.json` | 20 s |
| Recalibration variants (exploratory, v1.12) | `recalibration_variants.py` | the paper's recalibration against one factor per horizon, a faster step, forgetting of old misses and symmetric steps: forecast scores and rule-B decisions for the ensemble, M5, SARIMA and ECM; `recalibration_variants_scores.csv`, `recalibration_variants_decisions.csv.gz`, `recalibration_variants.json` | 30 s |
| Prospective test (registered) | `prospective_2026.py` | `evaluate` scores the forecasts recorded in `results/prospective_2026_registration.json` once the later prices are in the panel; `results/prospective_2026_evaluation.json` (items without data are marked pending) | 15 s |
| Second prospective test (registered) | `prospective_2027.py`, `floor_2027.py` | `evaluate` scores the trade-aware M5's forecasts of the January and May 2027 prices recorded in `results/prospective_2027_registration.json`, and the 2027 season (H1, H6 and H7, trade-aware M5 against M5) once its decisions exist; `floor_2027.py` codes the 2027 support price in M5 from `data/compiled/support_price_events_2027.csv`; `results/prospective_2027_evaluation.json` (items without data are 'pending') | seconds |
| Figures | `make_figure1.py`, `make_figures_v3.py` | `figures/fig1`–`fig9` | 20 s |
| Paper numbers | `make_paper_numbers.py`, `verify_numbers.py` | `results/paper_numbers.json` | 10 s |

\*On 2 CPU cores. `benchmark_local.py` uses two worker processes.

Large row-level files (`scored_rows.csv.gz`, `decision_quantiles.csv.gz`, `colab_forecasts.csv.gz`) are not included in the release; `run_all.sh` rebuilds them.

## Prospective test of the 2026 season and the 2027 support price

`results/prospective_2026_registration.json` was written once, by `python code/prospective_2026.py register`, from the data used in the paper (WFP prices retrieved November 20, 2026: to August 2026 for Lahore and Multan, to September 2026 for the other three markets), before any later price was downloaded. It records the data snapshot (SHA-256 of the input files and of the code), the status of every 2026-season sell-or-hold decision at the last observed month (sold or still open), the forecasts of the January 2027 and May 2027 prices made at that month, the valuation of the 2027 support price from the August 2026 forecast, and the gap to the world price. The script refuses to overwrite this file. The file, with this script, is part of the OSF registration of the test, an addendum to the analysis plan registered on December 4, 2026 (https://osf.io/kmjef, embargoed until November 21, 2027); the registration cites commit 869df548f4d6b2e7a8e9fc5af7d912d90a5e2925. When the January 2027 and May 2027 prices are published, update the data, rerun `run_all.sh` (the Colab notebook must first be rerun for the new origins, because the ensemble includes DeepAR and TFT), and read `results/prospective_2026_evaluation.json`.

`results/prospective_2027_registration.json` was written once, by `python code/prospective_2027.py register`, from the same data as the first addendum (no new prices). It records the trade-aware M5's forecasts of the January and May 2027 prices from the first addendum's origins, and the plan of the 2027-season test; M5, M5+R, SARIMA and SARIMA+R rebuilt by the script reproduce the first addendum's registered forecasts exactly. The file, with this script, `code/floor_2027.py` and `data/compiled/support_price_events_2027.csv`, is part of the second OSF addendum to the analysis plan (https://osf.io/qfkcj), which cites commit 24bbaef2e4a07c56782a33e90debfd35eb282264. Do not edit or regenerate it.

## Notes on reproducibility

- **No look-ahead.** Every model is refit each April on data up to the forecast origin; the world price and the consumer price index enter with a one-month lag; policy inputs (the support price and how far procurement could reach) use only what had been announced by each origin. `code/leakage_test.py` checks the local models by deleting all data after an origin.
- **Exact reproduction.** A fresh copy of this repository, run with `bash run_all.sh` (Python 3.13, the package versions in `requirements.txt`, 2 CPU cores), reproduced every file in `results/`, every figure and every number in `results/paper_numbers.json` exactly (last checked for draft v1.9.1: 52 result files, 4 figures, 20,914 numbers). Other package versions or platforms may change results in the last digits. Results files are written with full precision, so the paper rounds each number only once.
- **GPU forecasts.** To rerun them, open `colab/wheat_benchmark_colab.ipynb` in Google Colab, choose a T4 GPU runtime and run all cells. The notebook installs its own packages (Chronos, TimesFM, NeuralForecast) and saves each result to the Google Drive folder `wheat_benchmark_outputs`; copy those files to `results/colab_raw/` and run `code/ingest_colab.py`. `code/make_colab_notebook.py` regenerates the notebook from the panel.
- **Changes in draft v1.21.** After an outside review of v1.20, none changing an earlier number: `code/risk_information.py` compares six ways of turning the recalibrated ensemble's forecasts into advice (Section 7.5 and Tables 4 and S6 of the draft), `code/guarantee_payment_errors.py` measures how well the forecasts predicted the support price's payment in rupees (Section 8.1, Tables 8 and S17), `code/decision_boundary.py` records the direction of every difference between point and probabilistic advice (the corrected Section 6.7), `tests/test_core.py` adds four tests of that condition, and `code/verify_numbers.py` recomputes the new results independently. The text changes are listed in `CHANGELOG.md`.
- **Changes in draft v1.20.** After an outside review of v1.19, none changing an earlier number: `code/m5_fx_decomposition.py` splits M5's world-price pull into the exchange rate and the dollar wheat price (exploratory; Section 7.7 and Tables S10-S11 of the draft), and `code/verify_numbers.py` recomputes its results, the farm-gate margin range and the scores of a recalibration factor for each horizon independently. The text changes are listed in `CHANGELOG.md`.
- **Changes in draft v1.19.** None to the code or results: the main text of the paper was shortened and detail moved to the online supplement (see `CHANGELOG.md`).
- **Changes in draft v1.18.** After an outside review of v1.17, none changing an earlier number: `code/season_table.py` (every season-level difference behind H1 and H6, and the validation panel without the 2024 season, the only decision season that uses the corrected official row), `code/point_risk.py` (each model's median with a spread from its own matured past errors), `code/fixed_storage.py` (a storage cost that does not move with the wheat price), `code/decile_scores.py` (the foundation-model comparison on the deciles every model issues), `code/mutation_test.py` (look-ahead audit with random data after each origin) and `tests/test_core.py` (unit tests; run `python -m pytest -q tests` from the repository root).
- **Changes in draft v1.17.** `code/safety_first.py` adds reference points for a farm family that keeps part of its crop for home use and seed and pays the cost of the whole crop, without land rent, out of the grain it sells (settings `ms67`, `ms56` and `ms41`: one third, 44 percent and 59 percent kept, with the unconfirmed 2013 cost without land rent checked at 10 percent lower and higher), and writes the support price's margin over the cost, 2013-2024. Every earlier setting is unchanged.
- **Changes in draft v1.15.** Four exploratory analyses, none changing an earlier number: `code/decision_boundary.py` (when point and probabilistic advice can differ), `code/swap_test.py` (whether a forecaster's lead comes from its median or its shape), `code/trade_state.py` with the trade-rule timeline in `data/compiled/trade_policy_timeline.csv` (51 dated decisions, 2007-2026, checked by the co-authors), and `code/m5_trade.py` (the trade-aware M5). A fifth, `code/safety_first.py` (a safety-first farmer whose reference point is the cost of production, with the cost series in `data/compiled/wheat_cost_of_production.csv`), is in the draft as one paragraph of the robustness section and a section of the online supplement. Figure 9 (`figures/fig9_decision_boundary.png`) is new; `make_figures_v3.py` also writes `results/fig9_axes.json`, the decision months beyond its axes. The history of the paper drafts is in `CHANGELOG.md`.
- **Changes in draft v1.14.** Three checks requested after v1.13, none changing an earlier number: `code/execution_lag.py` repeats rule B with each decision taken a month before the sale; `code/guarantee_exposure.py` adds 90% season-bootstrap ranges to the guarantee's loss ratios and value per rupee; `code/fx_check.py` compares the Kaggle exchange rates with the State Bank and World Bank series.
- **Changes in draft v1.13.** After an outside review, the loss ratios and the value per rupee of the price guarantee (Section 8.3 of the paper) are summed at constant exposure, each market-harvest in percent of its own expected May price, by `code/guarantee_exposure.py`; `support_price_design.py` is unchanged, because the OSF registration of the prospective test cites it, and its nominal-rupee sums are kept in `results/guarantee_exposure.json` as `*_rs`. Figure 6b now reads the constant-exposure values. In `results/recalibration_variants.json` the score means are renamed `qs_mean_12` and `cov80_mean_12` (they were named `*_13`): they average the 11 trained models and the ensemble.
- **Correction in draft v1.6.** Up to draft v1.5 the support-price floor of the regime-aware model (M5) was mixed into the forecast by interpolating between point masses, which pulled the quantiles above the median toward the median even when the floor did not bind, so the code did not match Equation 1 of the paper; and the December 2025 and January 2026 forecast origins kept a floor although the government had just said it would set no support price. `benchmark_local.py` now computes the exact mixture (tested by `test_mix_floor.py`) and codes those two origins without a floor. `results/archive_v1.5/` keeps the earlier outputs for the comparison in Table 6 of the paper.
- **Correction in draft v1.4.** Up to draft v1.3 the random search for starting values of the Markov-switching model was not seeded (statsmodels ignores NumPy's global seed) and fits that failed with a numerical error were not retried, so reruns gave slightly different results. `benchmark_local.py` now passes the seed to statsmodels and retries failed fits. `results/archive_v1.1/` keeps the earlier outputs for the comparison in Table 6 of the paper.
- **Correction in draft v1.1.** Draft v1.0 coded the support-price floor of the regime-aware model with information that was not yet public at two points (April 2024 and from October 2025). The code here is the corrected version. `results/archive_v1.0/` keeps the v1.0 forecasts of that model and the v1.0 results that the paper compares against (Table 6 of the paper).
- **Analysis plan.** The analysis plan is registered on OSF; the link is given in the paper.

## License

Code: MIT License (see `LICENSE`). Data files keep the licenses of their sources (see `data/README.md`); please cite the original sources when you use them.

## Citation

If you use this code or the derived data, please cite the paper. Full citation details will be added after publication.

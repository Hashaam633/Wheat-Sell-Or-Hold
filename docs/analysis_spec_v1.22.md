# Analyses added in draft v1.22: what will be computed, written before running them

Date: December 22, 2026. All of these analyses use data and forecasts that already exist, and all are **exploratory**: they were
chosen after the results of draft v1.21 were known, in reply to an outside review of v1.21. This file fixes the definitions
first, so that every result is reported whatever it shows. Nothing here changes a registered test. The separate U.S. test has
its own registered protocol (`external_us/PROTOCOL.md`).

**Already known when this was written** (draft v1.21): Table 4; the season differences of every way of giving advice from the
median; recent errors minus the recalibrated distribution, +2.23 points (mean value) and +1.58 points (certainty equivalent,
p = 0.79 for the opposite sign); recent errors minus all past errors, +2.60 (p = 0.020); the two sales that stay below cost
(Multan 2015 and 2024); 5 of the median's 9 sales below cost fall in 2025. The review adds bounds on the number of cases in
which the two methods differ (11 to 22 of 60) and recalculated payment errors, which we check in part 6.

Common settings unless stated: primary panel, seasons 2013-2025, 60 market-seasons, base costs, rule B with gamma 2, the ensemble.
Season numbers average over markets first, then seasons count equally. Tests flip the signs of whole seasons (all 8,192 patterns);
intervals are 90 percent and come from inverting the test. No multiplicity correction is applied, because no confirmatory claim
is made.

## 1. Recent errors against the recalibrated distribution (`code/risk_pair.py`)
- Contrast: `pr36 - recal` (and `pr - recal`, all past errors). Match market, season, rule, gamma and costs; require 60 complete pairs.
- Checks: identical medians; error window defined on forecast origins (origins in the 36 months before the decision whose target
  month has been observed); masked months left out; errors pooled over the five markets; smallest number of errors used.
- Timing: same, earlier, later in the direct pair; cross-table of both against the median; months gained.
- Value: 13 season differences of mean realized value and of the certainty equivalent; two-sided interval; one-sided p-values in both
  directions; seasons above, below and equal to zero; all 13 leave-one-season-out means, all 78 leave-two-out means; without 2025.
- For each season: share of changed decisions x average advantage among the changed ones = the season's mean advantage.
- Stress: one-month execution lag; gamma 0, 1 and 4; error windows of 24, 36, 48 and 60 months and all errors, shown together.
- Reading against a margin of 1 point (the margin of the plan's H2): not worse, equivalent, better, or none of these.
- One number per waiting time: replace the recent errors by one markdown per waiting time, 1 / mean(1 / exp(e)); count identical sale months.

## 2. Safety-first rule: safe months or fallback? (`code/safety_first_audit.py`)
- Log every live monthly decision of the six ways: options, safe options (chance of a sale below cost at most 10 percent), whether the
  fallback was used, the action.
- Variants: the original fallback (lowest chance of a shortfall); one common fallback for all ways, the option with the highest net
  value at the median; a second common fallback, sell at once.
- Ranking only: among all 480 origins (60 market-seasons x 8 months), those where neither the median nor the distribution has a safe
  option; share where the preferred action differs.
- Outcomes: sales below cost (all, without 2025, by season), shortfall over all sales and over failed sales, worst case, mean value,
  months of storage, interest cost, forced sales in January; share of sales called safe that ended below cost.
- Season test without 2025 for the median minus each of the two risk methods.
- Cost variants: cost without land rent; every season's cost 10 percent lower and higher; the 2025 cost 10 percent lower and higher.

## 3. Data audit (`code/data_audit.py`)
- One row per series and month: source value, unit, value used, imputed, equal to the previous month, corrected, publication date
  (unknown where the source gives none), use in the study.
- Market-seasons: repeated and imputed sale months next to the sale months of the six ways.
- The four markets with full history (without Quetta), and all five markets from 2018.
- The corrected wholesale row, value by value.
- LightGBM and quantile forest trained without the derived Lahore-Multan average; the ensemble and part 1 with these two models.

## 4. Forecast audit (`code/forecast_audit.py`)
- Shares of outcomes below the 10 percent and above the 90 percent quantile by lead (1-3, 4-6, 7-12 months) with counts: ensemble as issued,
  recalibrated, recent errors, SARIMA and M5; the same at the leads that carried the eight switches.
- Forecast levels with a net payoff at or below zero: model, lead, whether a live decision or the ensemble uses them.
- Tails held flat outside the 5 and 95 percent quantiles instead of extended: changed sale months for all 24 forecasters and the
  effect on H1 and part 1.
- Pretrained models: families, variants, release windows, common origins, targets.
- Release calendar of every input: month observed, assumed release, first origin that may use it.

## 5. Theory and numerics (`code/theory_checks.py`)
- Equation 7 for the log net payoff Z: error of the approximation by waiting time (median, 90th percentile), share of wrong actions,
  storage fees of 0, 0.3, 0.6 and 1 percent; months in which the best waiting times differ.
- The eight switches of H1 and the switches of the recent errors: where the adviser that waited finally sold, and at what gain.
- Every H1 switch, and every switch of the recent errors, under two processor settings with the gap to the action threshold.
- Execution cost: sell when the estimated gain from waiting is below 0.25, 0.5, 1 or 2 percent of the sale value.
- A screen that uses the median only: flag a decision when the median gain from waiting is small relative to the 80 percent range of
  recent errors; the cut-off flags 95 percent of the switches of earlier seasons (all 24 forecasters pooled, first use 2016).
- Rules A and B for all six ways.

## 6. Price guarantee and world price (`code/guarantee_diagnostics.py`, `code/world_price_checks.py`)
- August forecasts on the 24 city-harvests without 2026, floor known and unknown; mean absolute error, bias, errors divided by the floor,
  share of the squared error by harvest; a payment forecast from recent errors.
- Share of M5's advantage over SARIMA that comes from 2022 and 2025; mean without them.
- Placebo ranks of the world-price series for whole-year shifts next to all shifts.
- The pull coefficient drawn from a block bootstrap of the data known at each refit: sale months and gains in 2022 and 2025.

## 7. Added on December 23, 2026, after the first results had been seen
These checks are not in the list above. They are reported like the others, and every result is in the files in `results/`.
- Every error window (24, 36, 48 and 60 months and all errors) also at gamma 0, 1 and 4; part 1 had named the other levels of risk
  aversion only for the 36-month window and all errors (`code/risk_pair.py`).
- Repeated months compared with the official wholesale price of the same city and with the retail flour price (`code/data_audit.py`).
- The two numbers that the safety-first rule needs for each option, compared between the recent errors and the distribution
  (`code/safety_first_audit.py`).
- What a farmer who holds until the month first aimed for would have earned (`code/theory_checks.py`).
- Pretrained models on the common window scored on the nine deciles that all of them issue (`code/forecast_audit.py`).
- Checks of the calculations, not new analyses: a second program without shared code (`code/second_chain.py`), two decisions written
  out in rupees (`code/worked_decisions.py`) and a workbook for a co-author's check by hand (`code/make_hand_check.py`).

## 8. Forecast scores of the descriptions of risk (written December 23, 2026, before it was run; `code/risk_scores.py`)
Review point 36 asks for a score of the tail that matters for the decision, on the full sample. Table 4 compares the descriptions of
risk by the decisions they lead to; this part compares them by proper scores.
- Descriptions: the ensemble's median treated as certain, the median plus all past errors, plus recent errors (36 months; also 24, 48 and
  60), the distribution as issued and the recalibrated distribution. All have the same median. (The mean treated as certain was added
  after the first run, so that every row of Table 4 has its scores.)
- Scores over all forecasts (the evaluation rows of Table 2, primary panel, origins from April 2013): the quantile score of Table 2, and the
  same with the weights (1 - tau)^2 for the lower tail and tau^2 for the upper tail (Gneiting and Ranjan, 2011).
- Scores at the threshold of the safety-first farmer (origins May to December, sale months up to January, 2,160 options in 60
  market-seasons): the Brier score of the forecast chance that the net value ends below the cost of production, and the CRPS of the
  forecast shortfall max(cost - net value, 0), which is the threshold-weighted CRPS with weight one below the cost and zero above it.
- Comparison with the recalibrated distribution: 13 season means (2013-2025), differences, sign-flip intervals as in part 1. The rows of
  one season overlap in time, so seasons are the units. The score of every description is reported, whatever the ranking.
- Check: the quantile scores of the ensemble with and without recalibration equal the stored ones of Table 2.

## 9. Convergence of the fitted models (written December 23, 2026, before it was run; `code/convergence_check.py`)
The review asks for the convergence status behind the processor effect (its pages 22 and 26). `code/convergence_check.py` refits SARIMA,
exponential smoothing and the Markov-switching model for every series and April refit, as `benchmark_local.py` does, under both processor
settings of part 5. For each model it reports how many fits the first optimizer flags as converged, how many are flagged after the second
optimizer (SARIMA only), how many Markov-switching fits needed a new start, and the difference in the log-likelihood between the two
settings (median, 95th percentile, largest, and the number of fits that differ by more than 0.1). It changes no forecast and no result;
whatever it shows is reported in the supplement (Section S11).
- Added on December 23 after the first output of this part was seen: 26 of the 795 fits differ by more than 0.1 in log-likelihood between
  the two settings, so the optimizer sometimes stops at another point. We therefore also take, for every fit, the solution with the higher
  log-likelihood (M5 follows its SARIMA), repeat the decisions of the ways of Table 4 that share the ensemble's median, and report the
  number of changed sale months, H1 and the recent errors minus the distribution. The paper's results keep the registered setting.

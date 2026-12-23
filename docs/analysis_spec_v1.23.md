# Analyses planned for draft v1.23, written before running them

Date: December 23, 2026 (parts 1 and 2 in the morning, parts 3 to 13 in the evening, after an outside review of v1.22). All analyses are
**exploratory**: they were chosen after the results of draft v1.22 were known. This file
fixes the definitions first, so that every result is reported whatever it shows. Nothing here changes a registered test, and no new
price is downloaded. The U.S. test has its own protocol (`external_us/PROTOCOL.md`), and none of the files locked by it is touched.

**Already known when this was written** (draft v1.22, stored forecasts): recalibrated distribution minus median (H1) -0.36 points
(90 percent interval -2.48 to +1.76), same sale month in 52 of 60 market-seasons; recent errors (36 months) minus distribution
+2.24 (-1.38 to +6.00); sales below the cost of production 9, 2 and 2 (median, distribution, recent errors) with the rule's own
fallback and 9, 7 and 7 with a shared one; with LightGBM and the forest refitted without the Lahore-Multan average, H1 -0.59 and recent
errors minus distribution +2.01; quantile score 0.131 for DeepAR and 0.122 for the transformer, coverage of DeepAR's 80 percent
interval 28 percent before recalibration. No network had been trained again when this was written, apart from timing one or two
yearly refits on a processor without looking at their forecasts.

## 1. DeepAR and the transformer trained again (`gpu/retrain_deep_models.py`, `code/deep_refits.py`)

**Why.** The two neural networks were trained once, on a cloud GPU, from one random start. They are two of the eleven models in the
ensemble, and the only two of the four global models that draft v1.22 did not refit without the Lahore-Multan average. DeepAR has the
worst score of all trained models but one, so a reader may also ask whether it was trained long enough.

**Runs.** Three versions, five random starts each (seeds 1 to 5), 17 yearly refits per run (April 2010 to April 2026), on the
paper's data (`data/derived/colab_panel.csv`):

| Version | Training data | Settings |
| --- | --- | --- |
| `paper` | as in the paper | as in the paper: input window 24 months, 300 training steps, hidden size of the transformer 32 |
| `no_average` | without the Lahore-Multan average | as in the paper |
| `larger` | as in the paper | the library's default size and training length: input window 36 months (3 x horizon), 1,000 training steps, hidden size of the transformer 128 |

Everything else is the same in all versions (robust scaling, Student-t output for DeepAR, multi-quantile loss for the transformer, the
rule that a series needs 48 months to enter the training data, monthly origins, 19 quantiles, library version 3.3.1). `larger` is one
version, fixed now. We do not tune.

**What stays.** The paper's results remain those of the analysis plan with the stored forecasts. The new runs only show how much the
results depend on these two networks.

**Computation.** In each run the stored forecasts of the two networks are replaced by the new ones; in `no_average`, LightGBM and the
forest are also replaced by their stored refits without the average (`results/no_average_forecasts.csv.gz`), so that no model has
seen the average as a series of its own. The ensemble, its recalibration, the past errors and the sales behind Table 4 are then rebuilt
with the code of the paper (`code/rebuild_ways.py`; `code/safety_first_log.py` for the shared fallback). Besides the 15 single runs we
rebuild each version once from the mean of the five starts' quantiles.

**Reported for every run and every mean of five starts:**
1. H1 (recalibrated distribution minus median): mean value with its 90 percent interval, certainty equivalent, number of the 60 sale
   months that are the same.
2. Recent errors (36 months) minus distribution: the same.
3. How many of the 60 sale months of each way of giving advice differ from those behind Table 4.
4. Sales below the cost of production with the safety-first rule, with its own and with the shared fallback, for the median, the
   distribution and the recent errors.
5. Quantile score of DeepAR, the transformer, the ensemble as issued, recalibrated, its median and the recent errors, and the coverage
   of the 80 percent interval of the two networks before recalibration.
6. Each network by itself: value of its recalibrated distribution minus that of its median (rule B).

**How it will be read.**
- H1: if the 90 percent interval contains zero in all 15 runs, we write that the answer does not depend on the random start, the
  Lahore-Multan average or the size of the two networks. Otherwise we say in the main text in how many runs it does not contain zero.
- Recent errors against the distribution: the paper says that the data do not show which is better. That stands if the interval
  contains zero in all 15 runs; otherwise we say in how many it does not, and in which direction.
- Safety-first rule: we give the range of the counts.
- We report every run that finishes. A run that stops with an error is repeated with the same seed; if it fails again, it is listed.

**Computer.** The runs are made by a co-author on his own computer. The script records the graphics card, the processor and the library
versions. The same seed gives other numbers on other hardware, so seed 1 of `paper` is not expected to equal the stored forecasts.

## 2. The whole analysis on a second computer (`code/compare_run.py`)

**Why.** All results were computed on one type of machine. A second person runs the unchanged code of draft v1.22 on his own computer
(a MacBook: another processor and other matrix routines).

**Reported:** whether the run completes; the paper's main numbers next to his; how many of the numbers in
`results/paper_numbers.json` differ, and by how much; which of the 60 sale months of each way of giving advice change. The paper's
numbers stay as they are.

# Parts 3 to 13: added after the review of v1.22

**Already known when parts 3 to 13 were written.** The review computed most numbers of parts 3, 4, 5a and 6 from our public result files,
and we ran its code to check them, so these numbers were known: the three-way counts (41, 11, 5, 1 and 2 of the 60 market-seasons), the
ranges after leaving out one and two harvests, the five error windows with and without 2025, the shortfall counts under both fallbacks
with and without 2025, and the proceeds in rupees. The other parts had not been computed. Nothing here is a test of a planned hypothesis.

Settings unless stated: primary panel, 60 market-seasons, seasons 2013-2025, base costs, the recalibrated ensemble's forecasts. M is the
median treated as certain, D the recalibrated distribution, R the median plus the errors of the previous 36 months. Season means weight
the markets of a season equally and then the seasons equally; intervals are the 90 percent sign-flip intervals of `code/paired_tests.py`.

## 3. Who changed the sale? (`code/decision_accounting.py`)
- Rule B, gamma 2. Every market-season falls in one of five patterns: all three ways sell in the same month; only R differs; only D differs;
  R and D agree and differ from M; all three differ. Number of market-seasons, and contribution of each pattern to the mean of R minus D and of
  D minus M (difference x 1/13 x 1/markets of the season).
- A list of every market-season in which the three do not agree: the three months, the pattern, the differences in value, the contributions.
- Wins, losses and ties of R against D, by changed sale and by season.

## 4. How much do single harvests matter? (same script)
- D minus M, R minus D and R minus M: means after leaving out every season (13) and every pair (78): lowest and highest, which seasons, and
  how many keep the sign of the full mean. The deletions reuse almost the same data, so these counts are not probabilities.

## 5. The error window (same script)
- (a) Errors of 24, 36, 48 and 60 months and all errors, each minus D: mean with and without 2025, sale months that differ from D, later and
  earlier, sale months in Lahore and Multan in 2025; number of different sale months among the five windows in each market-season.
- (b) The split. In Lahore and Multan in 2025, take the first month in which the 24- and the 36-month rules act differently. With median and
  costs fixed, give the value of selling and the best value of waiting under the median, under each window, under D, and under a pool that
  holds only the 12 extra months (forecasts issued 25 to 36 months earlier). For the horizon of the best waiting month: number, median and
  10th and 90th percentile of the errors of the last 24 months and of the 12 extra months, before centering.

## 6. Protection and proceeds under the safety-first rule (`code/safety_proceeds.py`)
- M, D and R; own and shared fallback; all seasons and without 2025: sales below cost, shortfall averaged over all sales and over the sales
  that fell short, value minus M's in rupees (market-seasons weighted equally, as in Table 4), and in rupees and in points with seasons weighted
  equally, with the interval for the points.
- A list of every market-season in which one of the three sold below cost: price and cost of May, sale month, shortfall in rupees and in percent
  of the cost, under both fallbacks. Which avoided shortfalls are from 2025, and which are avoided only with the own fallback.
- R against D: sale months that differ, wins and losses. Smallest one-sided sign-flip p-value that the number of seasons with a difference allows.

## 7. Scores and decisions on the same forecasts (`code/matched_scores.py`)
- Four sets of forecasts: (A) all 8,586 of Table 2; (B) those of A with an origin in the completed seasons, April 2013 to March 2026, for the 60
  market-seasons of the decisions; (C) the fixed decision grid: origins May to December, target months up to January, the same rows for every way
  whatever month it sold in; (D) as C, but for each way only the origins up to its own sale month under rule B (a diagnostic: its rows depend
  on the decisions).
- Quantile score of M, D, R, all past errors and the distribution as issued: mean over the rows and mean over the 13 seasons; D and R in
  percent of M; R minus D by season with its interval. By lead: 1-3, 4-6 and 7-12 months (A, B), 1-3, 4-6 and 7-8 (C).
- By decision month on the grid (480 market-months, each with the mean score of its reachable targets): months in which D and M act alike or
  not, in which R and D act alike or not, and in which the median's best gain from waiting is within 1 percent of the value of selling, between 1
  and 3 percent, or further away.
- Reading: if D improves on M by less than half as much on the grid as over all forecasts, the 22 percent of the abstract is qualified there.

## 8. Equation 7 where it matters (`code/switch_errors.py`)
- The 11,520 market-months of v1.22, part 5, split into those in which M and D act alike and those in which they act differently, for the
  recalibrated ensemble and for all 24 forecasters: absolute error of the approximation at the month that D values most, median, 90th percentile
  and largest; wrong actions.
- Rule B with the approximation in place of the exact certainty equivalent: how many of the 60 (ensemble) and 1,440 (24 forecasters) sale months
  change, and H1.

## 9. The price guarantee in three parts (`code/guarantee_parts.py`)
- M5 without its floor, recalibrated; Lahore and Multan; final floor; August, November and April forecasts. (a) Chance of a shortfall: mean forecast,
  frequency, Brier score. (b) Size if there is a shortfall: the forecast mean of F - P given P < F against the actual size in the city-harvests
  with a shortfall: means and RMSE. (c) Their product, the expected payment of Table 8. The same with the median plus recent errors.

## 10. The gap to the world price in every harvest (`code/gap_by_harvest.py`)
- For each of the 13 seasons: the gap that M5 used in May (its deviation from the training average, mean over the markets, percent), the number of
  markets in which M5 and SARIMA sold in different months (probabilistic advice, rule B, gamma 2), later and earlier, and M5 minus SARIMA in seasonal
  CE. A figure of the gain against the gap, with 2022 and 2025 marked. Rank correlation with and without these two (description only).

## 11. The wholesale row of 2024-25 (`code/unit_check.py`)
- Second record: for every city and month from July 2021 to June 2025 with both an official wholesale and a WFP price, the ratio of the printed official
  value to the WFP price: mean, lowest and highest before July 2024 and from July 2024 on.
- Trace: every result that uses the row. The row is in the validation panel, and in the training data of the four global models from the
  refit of April 2025 on. LightGBM and the forest are refitted without it; the ensemble, H1 and R minus D are computed again.

## 12. What the screen would lose (`code/screen_payoff.py`)
- The screen of v1.22, part 5 (cut-off from earlier seasons, first use 2016, 24 forecasters). The adviser follows D in flagged months and M in the
  others. Against following D everywhere: sale months that differ, mean value (seasons weighted equally), largest single loss and gain, share of the
  months on the selling path that are flagged. Inputs the screen needs, and the time to compute the distribution once the models are fitted.

## 13. Presentation only, no new analysis
- A table of the waiting thresholds of v1.22 (0, 0.25, 0.5, 1 and 2 percent) with the sale months that agree.
- The sale month that changes when the forecast tails are cut off, by name.
- One decision traced from its inputs to the sale (Multan, July 2024).

## Added while the scripts were written (not in the text above)
- Part 11: the two models are also refitted with the row as printed, as an outer bound.
- Part 9: a forecast that gives a shortfall no chance at all has no size; such cases are counted apart. The payment's error is also given without the
  harvest that adds most to it.
- Part 5b: besides the pools named above, the errors of the last 48 and 60 months and all past errors are shown for the same month.

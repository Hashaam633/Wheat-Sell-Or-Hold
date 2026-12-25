# Analyses planned for draft v1.24, written before running them

Date: December 24, 2026, late evening, after an outside review of v1.23. All analyses are **exploratory**: they were chosen after the results of
draft v1.23 were known. This file fixes the definitions first, so that every result is reported whatever it shows. Nothing here changes a
registered test, and no new price is downloaded. The U.S. test has its own protocol (`external_us/PROTOCOL.md`, finished before this file was
written, commit b368fb1); none of the 21 files locked by it is touched.

These are the last checks of the Pakistani sample before the paper is submitted. Still to come are only the runs on the co-authors' computers
(`docs/analysis_spec_v1.23.md`, parts 1 and 2) and part 3d below.

**Already known when this was written** (draft v1.23): recent errors of 36 months minus the recalibrated distribution (R minus D, rule B,
gamma 2) +2.24 points, 90 percent interval -1.38 to +6.00; Lahore and Multan in 2025 give 78 percent of it; in Lahore in May 2025 waiting was
worth 0.7 percent more than selling by the recent errors and 3.1 percent less by the distribution. If waiting must promise at least 0.25, 0.5,
1 or 2 percent more than selling, R minus D is +2.86, +2.70, +1.65 and +0.47 (all 60 sales; the sales behind these numbers have not been
looked at). Under the safety-first rule R brought in Rs34 more per 40 kg than D (Rs24 with the shared fallback); in points +1.44 (+0.14 to
+2.82) and +1.10 (0.00 to +2.41). With the seven models of the U.S. test instead of the paper's eleven, R minus D is +1.61 (-0.35 to +3.82),
from 2020 (+7.96) and 2022 (+15.01), and D minus the median (M) -0.13. LightGBM and the forest refitted without the corrected wholesale row of
2024-25 change no sale.

## 1. The waiting threshold, sale by sale (`code/threshold_trace.py`)

**Why.** In Lahore the forecast promised 0.7 percent more from waiting, and the sale that followed earned 52.8 points more. A small cost of
waiting that the model leaves out could have turned this advice around.

- The rule and the grid of v1.22 (`theory_checks.py`, part 4): every month the farmer waits only if the highest certainty equivalent of waiting
  exceeds the value of selling now by more than 0, 0.25, 0.5, 1 or 2 percent. Rule B, gamma 2, base costs, M, D and R of the recalibrated
  ensemble, 60 market-seasons. The threshold holds in every month, also when the decision is taken again with a new forecast.
- Lahore and Multan in 2025, for each threshold and for M, D and R: the month of sale, its value, and R minus D. The month in which the action
  first differs from the one without a threshold. For the threshold of zero also the path: the promised gain from waiting in every month until the sale.
- All 60 sales, for each threshold: the sales of M, D and R that change against the threshold of zero; the sales in which R and D differ; R minus D
  (seasons weighted equally) with its interval; the part contributed by Lahore and Multan in 2025, by the rest of 2025 and by each other season;
  the five largest contributions of single sales, by name.
- No threshold is chosen or recommended. Sales below cost are not counted here: rule B has no cost target, and the safety-first rule is not run
  again with a threshold.

## 2. Recent errors against the distribution in rupees (`code/safety_proceeds.py`)

- For every row of Table 5: the value of R's sale minus D's in rupees per 40 kg, as the mean over sales (known) and as the mean over harvests, the
  latter with the 90 percent interval that inverts the sign-flip test over the harvest means. Next to it the interval in points (known) and the
  number of sales that differ. The same for D minus M and R minus M.

## 3. Eleven against seven models (`code/model_sets.py`)

**Why.** With seven models the difference between R and D is smaller and comes from other harvests. A reader needs to know which sales changed
before comparing Pakistan with the United States.

- The two runs of `external_us/bridge_pakistan.py` again, on the same rows, markets, costs, rule and window of errors; only the averaged models
  differ. The harvest means must equal the stored ones.
- (a) Harvest by harvest: R minus D with seven models less R minus D with eleven; mean, interval, all 13 values. Split into the change of R's sales
  and the change of D's sales. The same for D minus M and R minus M.
- (b) Sale by sale: the months of M, D and R under both sets, the value differences and their contributions, for every market-season in which R minus
  D differs between the sets; 2020, 2022 and 2025 are shown in full.
- (c) How many sales of M, D and R change between the sets, and the quantile scores of M, D and R under both sets on the same rows.
- (d) **Held back until the U.S. protocol is registered**, so that its list of what we know stays complete: the same with the paper's models without
  the two networks (DeepAR, transformer) and without the two models that use the world price (error correction, M5). Together with the two sets above
  they show which family explains the change. No other set is run, and no set is chosen for its results. The protocol keeps its seven models.

## 4. The corrected wholesale row and the two networks (`code/unit_check_networks.py`)

**Why.** `unit_check.py` refitted only two of the four models that learn from all series. The networks saw the row too.

- Only the yearly refit of April 2025 sees the row and issues forecasts for the 60 sales. It is trained with the program of the co-authors' runs
  (`gpu/retrain_deep_models.py`, version `paper`) from seeds 1 to 5, once on the training data as used and once without the row (the wholesale
  series end in June 2024), on this computer's processor.
- For each seed the refitted forecasts replace the stored ones of the two networks from April 2025 on; in the runs without the row LightGBM and the
  forest are replaced by their own refits without it. The ensemble, its recalibration, the past errors and the 60 sales are rebuilt.
- Reported: the sales of M, D and R that change when the row is left out, seed by seed; H1 and R minus D in all ten runs; as a yardstick, the sales
  that change between seeds with the data as used; the largest change of a forecast. The paper's results stay those of the stored forecasts.

## 5. Presentation only, no new analysis

- `docs/headline_numbers.csv` (`code/headline_numbers.py`): every number of the abstract and of the conclusion, with the result file, the entry
  and the script it comes from, and its unrounded value.
- Unit tests listed apart: those that use made-up inputs and those that read the stored results.
- The number of markets per harvest next to the season differences.

## 6. Added on December 24, 2026, 23:55, after the first attempt to evaluate part 4 had stopped and before any of its results were seen

- The networks forecast in rupees, and in 11 of the 14,400 refitted forecasts DeepAR's lowest or two lowest quantiles are below zero, so their
  logarithm does not exist. A price cannot be zero or less: refitted quantiles below 1 percent of the price of the origin month are set to that
  1 percent (`LOWEST` in `code/deep_refits.py`). The same rule now holds for the co-authors' runs of `docs/analysis_spec_v1.23.md`, part 1, none
  of which has come back yet.
- The rule cannot change a sale here: all 11 are forecasts made in April 2025 for January 2026 or later, and the last decision is taken in
  December 2025. The program counts such rows and says how many could matter.
- None of the stored forecasts of the five markets needs the rule, so no result of the paper changes.

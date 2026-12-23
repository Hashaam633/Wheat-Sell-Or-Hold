# Analyses planned for draft v1.23, written before running them

Date: December 23, 2026. Both analyses are **exploratory**: they were chosen after the results of draft v1.22 were known. This file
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

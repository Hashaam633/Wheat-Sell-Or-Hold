# Additions of draft v1.28

Written on December 26, 2026, 15:12 Pakistan time, after an outside review of draft v1.27 ("Evidence review", 9.1 of 10) and before the
programs below were written. The review asks for more careful wording, two small tables and a clear trail of evidence for the U.S. test. It asks
for no new model, no new data and no new test, and there is none here: every price, forecast and sale used below was already stored in v1.27.

**What was known when this was written.** The numbers of parts 1 and 2 are in the review. They were computed again with separate code at 15:10 on
the same day, and all agree. The numbers of part 3 have been stored since the registered run (December 26, 2026, 00:22) and are drawn in
Figure 6. So nothing here is a prediction, nothing is tested, and everything is labeled as described or exploratory.

## 1. When does a close call come? (exploratory; `code/advice_stability.py`)

Defined as in v1.27: 60 market-seasons, three ways of giving advice (the median treated as certain, the recalibrated distribution, the median plus
recent errors), rule B, gamma 2. A close call is a month, up to the sale in the paper's own run, in which waiting and selling are worth the same
within 1 percent. The advice changes if the five new trainings with the paper's settings have more than one sale month.

New: for the cases in which the advice changes, the first close call in the paper's own run is compared with the earliest sale month among the five
trainings, the month in which they first part. It comes before that month, in the same month, after it, or never. Also: the same count if only May
is looked at, the month of the harvest; and the number of different market-seasons behind the cases, because the three ways share them.

How it is read: a close call can be called an early warning only if it mostly comes before the month in which the trainings part.

## 2. How much do changes between trainings weigh? (exploratory; `code/advice_stability.py`)

For each market-season and way: the mean absolute difference between the values of two trainings, over the ten pairs of five trainings, in points
of the May price, cases without a change included. Averaged over all 60 market-seasons, and with the 13 harvests weighted equally as in the main
comparisons. For the paper's settings, for the larger networks and for the trainings without the Lahore-Multan average; and leaving out one harvest
at a time.

How it is read: as the spread that the random start causes, not as a loss. An order of the three ways is reported together with the settings and
harvests in which it does not hold.

## 3. The 42 yearly numbers of the U.S. test (`external_us/us_years.py`)

From the stored sales (`external_us/results/us_rows.csv.gz`) to the yearly numbers behind the main test and U1 to U4: the average over the states of a
crop, then over the three crops. Written as a table with one row per harvest and compared with the registered output
(`external_us/results/us_results.json`). The registered test is not run again.

## 4. The trail of evidence of the U.S. test (`external_us/check_trail.py`)

A program compares the 21 registered files with the checksums in the registered PDF (`external_us/registered_checksums.txt`, copied from it), the
downloaded files with the checksums that the run wrote before it started, and the stored results with those that it wrote at the end; and it checks
the order of the times. What only a person can check on the page of the registration is listed by the program and in `external_us/README.md`.

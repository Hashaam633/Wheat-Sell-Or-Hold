# Additions of draft v1.32

Written on December 27, 2026, 19:02 Pakistan time, before the programs below were changed. A second review of draft v1.30, in the seven points of the journal (8.9 of 10), asks for sharper wording and
for a few comparisons that need no new data: the distribution directly against the simple discount, the weight of the harvest of 2008 in every comparison, and decisions taken a month earlier, judged by utility
and also against a sale at harvest.

**What was known when this was written.** All sales and results of drafts v1.30 and v1.31, and the review's own numbers for the U.S. sales, which it computed from our stored files (utility, risk aversion 4 unless
stated otherwise): D - S +0.050 (-0.206 to +0.504), and -0.079 without 2008; D - R +0.311, and +0.130 without 2008; the advice made for risk aversion 4 minus the advice made for 2, both valued at 4, +0.611 (+0.02 to +1.47), and
+0.332 (-0.07 to +0.73) without 2008; in 2008 D lay 10.07 points and M 26.35 points below a sale at harvest; with every decision a month earlier D - M +1.047 (change +0.031, -0.387 to +0.395), D over a sale at harvest
+0.292 (change -0.351, -0.758 to -0.031) and R - D -0.388 (-1.16 to +0.30), and at risk aversion 2 D - M +0.159 and D over a sale at harvest +0.476 (change -0.410, -0.857 to -0.075). Nothing here is a prediction. All of it is
exploratory, reuses sales already seen, and changes neither the planned nor the registered result. The registered test is not run again; no price is downloaded and no model is fitted. No p-value is added for these parts,
and none of the intervals is corrected for the number of comparisons.

M: median treated as certain. D: recalibrated distribution. R: median plus the errors of the last 36 months. A: median plus all past errors. S: median with the discount of Equation 5. H: sale at harvest.
Definitions of utility, averages and intervals are those of docs/analysis_spec_v1.30.md.

## 1. Every decision a month before the sale, by utility (`code/utility_value.py`, `external_us/us_utility.py`)

The rule is the one of the earlier checks (`code/execution_lag.py`): the farmer decides at the start of a month, on the forecast issued the month before, and the price of the month itself is a forecast. For gamma 1 to 5 and for M, D,
R, A, S and the distribution as issued: utility over a sale at harvest; the differences D - M, R - M, A - M, S - M, R - D, A - D and S - D; and the change of each number from the usual timing, harvest by harvest, so that the interval
belongs to the paired change. The costs and the interest rate stay those of the harvest month, and the earlier farmer is assumed to know the averages of the months before. So the numbers show how the result depends on the timing; they do not
show returns that a farmer could have had in real time. The paper reports gamma 2 and 4 for both countries in the supplement and, in Section 7.3, D over M and D over a sale at harvest at gamma 4 side by side.

## 2. The distribution against the simpler descriptions

S - D and A - D get what D - M has: the number of every harvest, the mean without the harvest farthest from the mean and its interval, the two periods, the crops, and the earlier decision. The paper shows D - S next to
D - M and S - M, with its interval, and says what is left of it without 2008.

## 3. The harvest of 2008

For gamma 2 and 4 the utility of every way over a sale at harvest is stored for each harvest. The paper says whether the gain of 2008 is a profit or a smaller loss. The harvest stays in the main sample.

## 4. Advice made for gamma 4 and for gamma 2, both valued at 4

The difference is in v1.30 (Table S91). New: the same without the harvest farthest from the mean, with its interval.

## 5. What changes in the text

- Differences in utility times 100 are called scaled utility, apart from sure amounts in money. Captions say that the methods are compared within each harvest and then averaged. The two p-values of the test over all values of gamma are given with three
  decimals, and Section 5.3 states its null hypothesis, direction and resampling rule and says that it is our own adaptation.
- Wheat: where the lead of the distribution in U.S. wheat is named, the other reading of the error window is named too.
- The supplement begins with a list of the main results and where they are.

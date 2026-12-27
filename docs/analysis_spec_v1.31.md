# Additions of draft v1.31

Written on December 27, 2026, 17:12 Pakistan time, before the programs below were changed. A review of draft v1.30 (8 of 10) asks for four things that need no new data: the
gains of all past errors in the table of gains by risk aversion, the comparison with sales that are spread over the harvest year, evidence on how risk averse real farmers are, and an
abstract that puts the registered result first.

**What was known when this was written.** All sales and results of draft v1.30, among them the utility of every way over a sale at harvest, so also of all past errors (Table S86), and the review's
own numbers: at risk aversion 4 all past errors gain 0.83 points over the median (0.31 to 1.37), 16 percent of it from 2008, and p = 0.01 in both versions of the test over risk aversion 1 to
5; the distribution was better than five plans that spread the sale by 0.75 to 2.36 points, "one only just" (the review does not name the five plans). Nothing here is a prediction. All of it is exploratory, reuses sales already
seen, and changes neither the planned nor the registered result. The registered test is not run again; no price is downloaded and no model is fitted.

M: median treated as certain. D: recalibrated distribution. R: median plus the errors of the last 36 months. A: median plus all past errors. S: median with the discount of Equation 5.
Definitions of utility, averages, intervals and the test over the five values of gamma are those of docs/analysis_spec_v1.30.md.

## 1. All past errors (`code/utility_value.py`, `external_us/us_utility.py`)

A is one of the ways of the registered run (it is part of U2) and of the Pakistani comparisons. It now gets every number that D, R and S have: A - M, A - D and R - A for gamma 1 to 5 by utility and by
average money, the test over the five values, sure amounts, the parts (without the harvest farthest from the mean, without any two, before and since 2005, each crop, every decision a month
before the sale) and the gain without 2008. The paper must not pick the best of four descriptions of risk after the fact: the table shows all of them side by side, and the text names
both versions of the test for each.

## 2. Plans that spread the sale without a forecast (the same programs)

The review tried five plans and does not name them, so the plans are fixed here as a whole family, and all of them are reported. Costs and interest as everywhere; a part that is sold later pays for its own waiting.

- equal parts in the first n months, n = 2 to 9 (n = 1 is the sale at harvest, n = 9 the "equal parts" of v1.30);
- thirds in the first, fifth and ninth month (v1.30);
- one half at harvest and one half in the fifth month; one half at harvest and one half in the ninth month;
- the best past month (v1.30); one half at harvest and one half in the best past month.

Reported for gamma 1 to 5: the plan over a sale at harvest, and M, D, R, A and S over the plan, by utility and by average money, with the intervals of the main comparisons. A plan that sells early is close to a sale at
harvest, over which no way was reliably better by utility. So the comparison with the plans must stand next to the comparison with a sale at harvest, and the text gives the range over the family and names the plan that comes closest.

## 3. A sale that is only part of what the farmer has (the same programs)

Gamma is the risk aversion with respect to the value of the sale. Studies of farmers mostly measure it with respect to wealth or income. If the crop is a share s of the farmer's wealth at harvest, a sale worth V leaves
him with 1 - s + s V, and a farmer with risk aversion rho over wealth has at V = 1 the risk aversion rho s over the sale. The rule and the value are computed with u(1 - s + s V) / s, rho = 2, 4 and 6 and
s = 1, 1/2 and 1/4, for M, D, R and A. Dividing by s keeps the unit: a hundredth is about one point of the harvest price. Expected: a gain close to the one for gamma = rho s in the table. If this holds, a
reader can find the row of a farmer from both numbers.

## 4. What changes in the paper

- Table 6 and Figure 5 show A next to D, R and S. The text says that the test over all values of gamma depends on its version for R.
- Section 7.3 compares the advice with the plans of part 2, next to the sale at harvest.
- A paragraph says how strong a risk aversion of 4 over the sale is, with estimates for real farmers, their definition, and the rule of part 3. If the estimates do not support a gain for the usual farmer, the paper says so.
- The abstract names the registered result, recent errors against the distribution, first.

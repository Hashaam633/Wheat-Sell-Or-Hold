# Additions of draft v1.33

Written on December 27, 2026, 22:43 Pakistan time, before the programs below were written. A review of draft v1.32 (8.5 of 10) found one error (part 1) and asks one question: how much of the gain of a probabilistic forecast is plain
caution, and how much is information? A message to the first author the same evening asks to separate three things: the value of diversification, the value of knowing the magnitude of the uncertainty, and what the shape of the distribution adds.

**What was known when this was written.** All sales and results of the earlier drafts, and the review's own numbers with its program, which reads our stored files. It tried 22 ideas on the same sales, and this split is one of them. Its main numbers, in
points of scaled utility at risk aversion 4 (90 percent intervals): United States, decisions in the month of the sale: selling half at harvest and following the median with the other half gains +0.72 (-0.22 to +1.94) over the farmer who follows
the median with the whole crop; sales in parts by the recalibrated distribution gain another +0.34 (+0.12 to +0.56), by the median and the size of its errors +0.35 (+0.13 to +0.57), so the first is -0.01 (-0.17 to +0.20) above the
second. Every decision a month earlier: +0.91 (-0.07 to +2.17), +0.28 (+0.09 to +0.46), +0.12 (-0.21 to +0.39) and +0.15 (-0.07 to +0.55). Pakistan: +0.50 (-1.63 to +2.70), +0.65 (-0.18 to +1.47), +0.41 (-0.26 to +1.07) and +0.24 (-0.18 to +0.67). Nothing here is a
prediction. All of it is exploratory, reuses sales already seen, and changes neither the planned nor the registered result. The registered test is not run again; no price is downloaded and no model is fitted. No interval and no
p-value is corrected for the number of comparisons or for the 22 ideas.

## 1. Correction: the test over all values of gamma for the discount

At gamma 1 the discount rule is the median itself. The stored sales of the median are rounded to eight decimals and those of the discount were not, so the program found differences of about 0.00000001 points at gamma 1 and counted their t
value (-1.7). The discount's sales at gamma 1 are now the median's sales by definition, and a value of gamma at which every yearly difference is zero has the t value zero. The second program had left out gamma 1 for this comparison and then skipped it
without a message; it now makes the comparison.

## 2. Diversification, size and shape (`code/value_split.py`, `external_us/us_split.py`)

All sales in parts follow rule P of `code/partial_sales_v3.py`: every month the farmer chooses the share (0, 10, ..., 100 percent) of the remaining grain to sell now and one later month for the rest, by the expected utility of the
whole crop, carries out the first part and decides again next month; what is left in the last month is sold. Four farmers have the same median:

- **M** follows the median with the whole crop (one sale).
- **H** sells half at harvest and follows the median with the other half: 0.5 + 0.5 times the value of the sale of M.
- **Z** sells in parts and knows, besides the median, only the size of the risk: the log price change is normal around the median, with the variance of the forecast's own errors at that waiting time over the last 36 months (the
  variance of Equation 5).
- **D** sells in parts and knows the recalibrated distribution.

For gamma 1 to 5: total = D - M = diversification (H - M) + size (Z - H) + shape (D - Z). Information is size + shape, D - H.

*Unit.* The mean utility over all harvests is turned back into the sure amount with the same utility, in percent of the harvest price; the parts are differences of sure amounts, so they add up. The interval belongs to the yearly contributions: with U the
yearly mean utilities and c the sure amount, the contribution of a harvest is c + c^gamma (U - mean of U); the contributions of two farmers are subtracted, and the interval is the one used so far (United States: the wider end on
each side of the sign-flip interval and of the studentized bootstrap over harvests; Pakistan: sign-flip). The same in scaled utility is stored as well, and the test over gamma 1 to 5 uses the yearly differences in utility, as before.

*Two times of decision.* In the month of the sale, and every decision a month before the sale on the forecast of the month before. In the second case the price of the sale month is unknown too, and the farmer needs this month's and the later
month's price together. The surprises one month and h months ahead are linked as in a random walk (correlation 1 over the square root of h), on a grid of 25 by 25 equally likely pairs. For gamma 4 the correlations of the
forecast's own errors and a correlation of one are reported as well.

*Further numbers.* (a) The other descriptions in the place of D: the distribution as issued, recent errors, all past errors; and a normal distribution around the median with the variance of the recalibrated distribution, which separates its own estimate of the size from
asymmetry and tails. (b) In the place of H the fixed share that would have been best with hindsight, for each gamma (0, 5, ..., 100 percent). (c) Without the harvest farthest from the mean; the two halves of the period; single crops; harvests
better and worse. (d) Storage cost doubled; sales only in quarters of the crop; number of sales in a season. (e) The change per unit of gamma of each part and of the gain with one sale. (f) D and Z over a sale at harvest.

## 3. Average revenue and its swing between harvests

For each way the mean and the standard deviation of the 42 (13) yearly numbers of average revenue over a sale at harvest; the ratio of the standard deviation to that of M with a 90 percent interval from samples of whole harvests, and a one-sided p-value from
exchanging the two ways within harvests after taking out their means. A cautious rule always swings less, so the difference of the averages stands next to every ratio, and H is shown too.

## 4. Smaller additions

- One message for everybody: the advice made for gamma 4 given to farmers with gamma 1 to 5, against the advice made for their own gamma (one sale and sales in parts), in sure amounts.
- Risk as interest: a line through zero fitted to the variance of the forecast errors by months of waiting. Half of its slope, times twelve, is the yearly interest that one unit of gamma above 1 stands for in Equation 5.
- Promise and delivery: the gain in expected utility that the distribution promises in the first month in which its advice differs from the median's, next to the gain in utility that followed. The earlier comparison for Pakistan
  (`code/decision_boundary.py`) set promised utility against average revenue.

## 5. What changes in the paper

The split becomes the center of Section 7.3 and of the abstract, in points of the harvest price. The former Table 6 and Figure 5 (gains in scaled utility) and Section 7.4 with Figure 6 go to the supplement. The paper says that the split was found after the data
had been seen, that a review tried 22 ideas on these sales, and that no p-value is corrected for that.

## 6. Changed after the first run

The first run of both programs ended at 22:51 on December 27. Its parts were those of part 2. The difference D - Z mixes two things: the distribution's own estimate of the size of the risk, which changes with place and month, and its
asymmetry and tails. The normal distribution with the variance of the recalibrated distribution (**N**, listed under (a) above) separates them. So the split that the paper shows first is now

- diversification H - M, magnitude N - H, shape D - N, with the total D - M;

and next to it the magnitude from past errors alone, Z - H, and what the full distribution adds to it, D - Z (the first definition of shape). All of them are computed for gamma 1 to 5 at both times of decision, and the paper reports both definitions. At gamma 4
the first run had given for N - H, D - N and Z - H: United States +0.39, -0.05 and +0.36, a month earlier +0.27, 0.00 and +0.08; Pakistan +0.76, -0.08 and +0.42, a month earlier +0.95, +0.02 and +0.49. So this choice was made with its result known. The reason for it is the
definition, not the result: a shape should be judged at a fixed size.

The grid for decisions a month earlier has 35 by 35 pairs instead of the 25 by 25 of part 2. With 25 by 25, refining the grid moved the numbers for gamma 4 by up to 0.03 points in Pakistan; from 35 by 35 to 50 by 50 none of them moves by more than 0.01 points in either country.

## 7. Added after a trial run: must the size of the risk be right?

Written on December 27, 2026, 23:59. The step from H to N is called the value of knowing the magnitude of the risk. If that name is right, a farmer who believes in another size must gain less. So the farmer **N** gets a normal distribution around the
median whose standard deviation is that of the recalibrated distribution times 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2 or 3. With the factor 0 the rule is the median's advice for the whole crop (M); the larger the factor, the more is sold at harvest. For every factor: the gain over H,
the gain over the right size (factor 1) and over a sale at harvest, in sure amounts; for gamma 1 to 5 in the month of the sale and for gamma 4 a month before it; and the factor with the largest sure amount. Next to it a size that does not follow the
forecasts: the mean variance of all earlier harvests of the same crop for the same pair of months (first harvest: its own mean).

**What was known when this was written.** Two trial runs between 23:47 and 23:59 on the same evening had shown the results before this part and its program were written. Gain over H at gamma 4, decisions in the month of the sale, for the factors 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2 and 3: United States -0.58, -0.16, +0.21,
+0.39, +0.41, +0.33, +0.16 and -0.11; Pakistan +0.05, +0.70, +0.75, +0.76, +0.77, +0.61, +0.35 and +0.08; the size of the earlier harvests +0.32 and -0.09 (in the trial the first harvest got the mean of all harvests, which nobody could have known). The best factor lay between 0.75 and 1.25 for gamma 2 to 5 in both countries, and also for the decisions a month earlier that
were tried (gamma 3 to 5). The trial also held the size from past errors averaged over the earlier harvests (+0.26 and -0.46), which is not followed further. So this part is exploratory like the rest, and one more idea on sales that had been seen.

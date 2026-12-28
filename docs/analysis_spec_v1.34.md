# Specification of the checks added in draft v1.34

Written on December 28, 2026, 12:47 Pakistan time, before the programs `code/split_orders.py` and `external_us/us_orders.py` were written or run. All of it is exploratory. The registered tests are not touched and not run again, no price is
downloaded, no model is fitted. Definitions that are not repeated here are those of `docs/analysis_spec_v1.33.md` and `code/value_split.py`.

## 1. Why

Two reviews of draft v1.33 arrived on December 28, 2026, at 12:44. Both say that the step from the farmer who sells half at harvest (**H**) to the farmer who sells in parts by a normal distribution of the right size (**N**) changes two things at once: this
farmer knows the size of the risk, and he can choose how much to sell each month. The first review shows that the parts of the gain depend on the order in which the steps are taken. The second asks whether the size of the risk *of today* matters, or only
its usual size. Both point out that "+0.39 with the right size, clear" and "-0.16 with half the size, not clear" do not show that the two farmers differ.

**What was known when this was written.** The reviews give these numbers (gamma 4, United States, decisions in the month of the sale; first review in points of scaled utility, second in sure amounts): the size known and one sale over the median +1.11 (+0.22 to
+2.30), splitting the crop once the size is known -0.01 (-0.18 to +0.15), one sale with the size over half at harvest +0.40 (+0.11 to +0.70), the right size minus a quarter +0.96, minus half +0.55 (-0.02 to +1.34), minus twice +0.22 (-0.28 to +0.77); today's size minus
the usual size of the same month in earlier years +0.13 (-0.18 to +0.51), without 2008 -0.06. For Pakistan the first review gives -0.02 for splitting and +0.69, +0.06 and +0.39 for the right size minus a quarter, half and twice. Our own results of v1.33 already held
the sizes 0 to 3 and the usual size (as a gain over H: +0.32 in the United States, -0.09 in Pakistan).

## 2. The split in both orders

A new farmer **O** knows what N knows, the median and the variance of the recalibrated distribution, but sells the whole crop in one month: everything is sold as soon as the expected utility of a sale now is at least as large as that of the best later month (rule B of the
paper with the normal distribution of N; in the program the sales in parts with a single part).

- order of draft v1.33: M to H (sell half at harvest), H to N (know the size and choose the share), N to D (shape);
- other order: M to O (know the size, one sale), O to N (choose the share), N to D (shape);
- and directly O minus H: one sale with the size of the risk against half at harvest without it.

For gamma 1 to 5, both times of decision and both countries: differences of sure amounts with the intervals of the paper, and in scaled utility; one test over the five values of gamma; the change per unit of gamma; the range when one harvest is left out, and the
numbers without the harvest of 2008.

## 3. Right and wrong sizes, compared directly

N minus the same farmer who believes in 0.25, 0.5, 0.75, 1.25, 1.5, 2 or 3 times the standard deviation, harvest by harvest, for gamma 1 to 5 (month of the sale) and gamma 4 (a month before); one test over gamma 2 to 5 for 0.25, 0.5 and 2; without 2008.

## 4. The size of today and the usual size

Farmer **Y** sells in parts like N, but takes a size that does not follow the forecasts: the root of the mean variance of the recalibrated distributions of all earlier harvests of the same crop, for the same pair of months (first harvest: its own mean). This is the "typical size" of
v1.33. Reported: N minus Y and Y minus H, for gamma 1 to 5 and both times of decision. For the United States also the two definitions of the second review, for each state: the mean variance of the forecasts issued from January 1981 to December 1983 for the same waiting time (fixed), and the
mean variance of the forecasts issued in the same calendar month of all earlier years since 1981 for the same waiting time (growing).

## 5. An interval with the sure amounts computed again in every draw

Next to the interval of the paper, which uses the yearly contributions c + c^gamma (U - mean U): 9,999 samples of whole harvests, the sure amounts of both farmers computed again in every sample, 5th and 95th percentile of their difference. For the differences of parts 2 to 4 at gamma 4 and for
the three parts of v1.33.

## 6. What changes in the paper

No sentence gives a share of the gain to diversification or to the size of the risk without naming the order. Every statement about a right or a wrong size rests on a direct difference with its interval. The program of the second registered U.S. test, whose protocol is not
yet filed, gets the farmers O and Y as well (external_us2/PROTOCOL.md).

## 7. Added after the results of parts 2 to 5 were known (December 28, 2026, between 13:22 and 13:29)

Described only, for the text of draft v1.34 (`code/orders_extra.py`, `results/orders_extra.json`); nothing is decided again, everything but the last point comes from the stored sales:

- the farmers O, N and Y against a sale at harvest, for gamma 1 to 5 and both times of decision;
- the size of the forecast against the size of the recent errors (N and O minus the farmer Z of v1.33), harvest by harvest. The second review had asked for a paired comparison with decisions a month before the sale;
- average revenue over a sale at harvest of all these farmers at gamma 4 and its standard deviation between harvests, with the functions of v1.33;
- how lopsided the recalibrated distributions are: for every case and pair of months the upper minus the lower half of the 90 percent interval of the log price change, divided by its width, and the mean minus the median, divided by the standard deviation. It serves the
  question why the shape adds nothing here although Blakeslee (1997) warns against the mean and the variance alone.

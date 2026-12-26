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

# Second part: a research roadmap for the same draft

Written on December 26, 2026, 15:15 Pakistan time, after a second file of the same reviewer ("Research roadmap") and before parts 5 to 11 were run.
Its lead question: when two ways of using a forecast earn about the same on average, do they give the same advice, or do gains and losses cancel?
Everything below is exploratory or described. It uses only stored prices, forecasts and sales, reports no new p-value and cannot change the
reading of the planned tests or of the registered U.S. test. We do not follow the roadmap where it needs new data (a second country, live quotes, a
trial with advisers) or would delay the paper; those ideas are for later work.

**What was known when this was written.** The Pakistani numbers of parts 5, 6, 7 and 8 are printed in the roadmap, which its author computed from the archive
of v1.25; we had not computed them. The U.S. numbers of parts 5, 9, 10 and 11 are known to nobody. The roadmap gives rough bounds for part 5 from numbers printed in
v1.27 (593 of 1,768 sales in another month, 6.4 points apart on average).

## 5. Where do the differences go? (`code/gross_net.py`, `external_us/us_gross_net.py`)

For two ways of giving advice let d be the difference in the value of one sale (points of the harvest price), with the weights of the study: in Pakistan the
markets of a harvest count equally and so do the 13 harvests; in the U.S. test the states of a crop, the three crops and the 42 harvests.

- how often: the weighted share of sales in another month, and the plain count;
- how much: the gross difference G, the weighted mean of the absolute value of d over all sales, and the same for changed sales only;
- which way: the weighted sum of the gains and that of the losses, whose sum is the published mean N;
- where it cancels: the absolute value is taken after each step of averaging instead of before. Pakistan: G (sale), H (harvest), |N|. United States: G (state and
  harvest), after averaging states within a crop and year, after averaging crops within a year, |N|. The successive reductions are the parts that cancel between
  markets or states, between crops and between harvests; the rest is |N|. For the U.S. also in the other order (years within a crop first, then crops), because
  the split depends on the order.

Comparisons: distribution minus median (D - M) and recent errors minus distribution (R - D); in Pakistan with eleven and with seven models, also with one harvest left
out at a time; in the United States with the seven models.

How it is read, fixed before the U.S. numbers are computed: if G is below one point, the margin of the registered test, the two ways give nearly the same advice and
their equal averages say so. If G is above one point, equal averages come from gains and losses that cancel, and the paper must say that equivalence on average
is not agreement in advice. G is a description of the sample; it says nothing about whether anybody could have known in advance which sale would do better.

## 6. The median or the risk around it? (`code/crossed_forecasts.py`)

Pakistan, rule B, gamma 2. The median of one ensemble (seven or eleven models) is combined with the risk around the median of the other: the recalibrated
quantiles less their own median, and the recent errors, each moved to the other median. Four combinations; the two unmixed ones must reproduce the stored sales.
For each: R - D and D - M over the 13 harvests, without 2025 and for 2025, and the sales of Lahore and Multan in 2025, the two that carry most of R - D. These two
are chosen because of their outcome, and the paper says so. The mixed forecasts are constructed; nobody issued them. A second program without shared code checks
every sale month. D - M of the mixed combinations is not in the roadmap.

## 7. Other intervals for the 13 harvests (`code/gross_net.py`)

D - M with eleven models, R - D with eleven and with seven: the sign-flip interval of the paper next to bootstrap intervals that draw blocks of one to four successive
harvests (49,999 draws). All of them are printed together, whatever they show; the planned interval stays the one that the paper uses. For the U.S. test the
block interval that was registered (three years) is reported with both parts of the combined interval; no other block length is computed.

## 8. More on the trainings and the close calls (`code/advice_stability.py`)

Over the ten pairs of the five trainings with the paper's settings, harvests weighted equally: how often two trainings sell in different months, how many months the
two sales lie apart when they do, how far their values lie apart, and how long each way stores on average. For the groups of part 1 (first close call before, in the
same month, after, never): the share of the weighted mean absolute difference that falls on each group. The run that gives the warning is also changed: each of the five
trainings in turn gives the warning for the other four.

## 9. A shortfall that costs something each time (`external_us/us_burden.py`)

U.S. safety-first rule, distribution against median. Loss of a sale = the distance below the reference price in points of the harvest price (zero at or above it) plus a
burden b each time the sale falls below. b = 0, 5, 10, 15 and 20 points, fixed now; averages as in the test, differences with the sign-flip interval, own and
shared fallback. Also the b at which the two losses are equal, from the point estimates, without an interval, because the difference in frequency can come close to
zero in resamples. The paper does not know b, and neither rule minimizes this loss.

## 10. Other weights for the crops (`external_us/us_years.py`)

R - D of the registered test with half of the weight on wheat and a quarter each on corn and soybeans, and with the same weight for every state-season;
sign-flip interval over the harvests. Described; the registered weights stay.

## 11. The same harvests in both countries (`external_us/us_years.py`)

R - D with the seven models for the harvests of 2013 to 2025 only: U.S. wheat and all three crops, next to Pakistan with the same models, and U.S. wheat over all 42
harvests; sign-flip intervals. It shows whether the period or the crop could explain why the lead seen in Pakistan did not come back. It cannot isolate an effect of
the country.


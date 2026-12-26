# Additions of draft v1.30

Written on December 27, 2026, 00:31 Pakistan time, before the programs below were written. Two outside reviews of draft v1.29 arrived in the same
night. The first (9.2 of 10) asks for corrections of wording and for no new analysis. The second (7 of 10) says that the main comparison uses the
wrong yardstick: the paper models a farmer who dislikes risk and lets him decide by expected utility, but then compares the methods by the average
money that they earn. We agree. This file fixes what is computed in answer to it.

**What was known when this was written.** All sales and results of draft v1.29. The second review prints new numbers that its author computed from our
stored files: gains on utility for gamma 1 to 5 in the United States, for gamma 1, 2 and 4 in Pakistan, a discount rule, a table of spreads, a noise
level, a rule with an option to wait. Before writing this file we recomputed the utility gains for gamma 1, 2 and 4 in both countries, the standard
deviation of the sale values and their worst fifth from the stored sales, and found the review's numbers. So nothing here is a prediction. All of it is
exploratory, was found after the registered test and reuses its sales. The planned test H1 and the registered U.S. test stay as they were
planned and registered; the registered test is not run again; no price is downloaded and no model is fitted.

M: median treated as certain. D: recalibrated distribution. R: median plus the errors of the last 36 months. raw: distribution as issued.

## 1. The value of a sale to the farmer who decides (`code/utility_value.py`, `external_us/us_utility.py`)

A farmer with risk aversion gamma decides by the monthly rule with gamma and is scored with the same gamma: the mean of u(V), where V is the value of
the sale relative to a sale at harvest and u(V) = (V^(1 - gamma) - 1) / (1 - gamma), log V for gamma 1. Averages are taken as in the tests: the markets
of a harvest, or the states of a crop and then the three crops; then the harvests. Differences are multiplied by 100. Because u has slope one at V = 1, a
hundredth of utility is worth about one point of the harvest price; the registered output uses the same unit ("expected utility"). For gamma = 1, 2, 3, 4, 5.
For gamma 1, 2 and 4 the sales must be the stored ones.

- (a) D - M, R - M, R - D, raw - M, by utility and by average money, with sign-flip intervals over whole harvests and, for the United States, also the
  combined interval of the protocol (the wider end on each side of the sign-flip interval and the studentized bootstrap).
- (b) One test over the whole range of gamma, because five values are looked at: the t statistics of the yearly differences, averaged over gamma = 1 to 5,
  and as a second version their maximum; the p-value comes from changing the signs of whole harvests, with the same signs for every gamma. One-sided.
- (c) The spread of the sale values: mean, standard deviation, mean of the worst fifth, share of sales worth less than a sale at harvest.
- (d) Where a gain comes from: the harvests that carry it, without any one and any two harvests, the harvests before and since 2005, each crop, and every decision
  taken a month before the sale (gamma 2 and 4).
- (e) Each way against benchmarks without a forecast, on the same two yardsticks: a sale at harvest, a sale in the month that had been best on average in earlier
  harvests, thirds in the first, fifth and ninth month, equal parts in all nine months. If a farmer who dislikes risk does as well or better without any forecast, the
  paper has to say so next to the gain over the median.

## 2. One number instead of a distribution (the same programs)

The discount rule treats median x exp(-(gamma - 1) s2 / 2) as certain, for each month of sale; s2 is the variance of the forecast's own log errors at this waiting
time over the last 36 months, from the same pool of errors as R. It is Equation 4 of the paper without the asymmetry of the forecast. For gamma 1 it is the median. The registered test
already lists a version of R with one number for each waiting time (at gamma 2 the harmonic mean), so the idea is not new here; the formula is. Reported: the rule minus M, D and R.

## 3. How precise does the spread have to be? (the same programs)

The spread of the distribution as issued around its median is multiplied by 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2 and 3. Reported: the gain over M by utility for gamma 1, 2 and 4.
And how much of a better quantile score is arithmetic: for a normal distribution, the score of the distribution over the 19 levels against its median treated as
certain, with the right spread and with a spread that is wrong by a factor of 0.5 to 2 (computed, not simulated).

## 4. A noise level for "the same average, different sales" (the same programs)

R and D sell in different months in a third of the U.S. cases and their gross difference is 2.13 points. How large would these numbers be if a method were only disturbed? D is
compared with D after all its quantiles were shifted by a random number, one draw for each place and month, normal with a standard deviation of 0.5, 1 and 2 percent of the
price; 200 draws, seed 2026. Reported: the mean over the draws of the share of different months and of the gross difference, with the weights of the test. Next to them the same for
two windows of past errors, 24 against 60 months.

## 5. The option to change one's mind (`external_us/us_utility.py`)

The monthly rule values waiting as a commitment to one later month. For the United States we add a rule that knows it may decide again: the price path is a random walk W with
standard normal steps, the log price change after h months is the forecast's quantile at the level of W(h) / sqrt(h), so every month keeps the distribution that the forecast gives
it, and the best time to stop is found backward on a grid. For M the rule is the monthly rule. Reported for D and R, gamma 2 and 4: how often the month is the same as with
the monthly rule, and the gains over M by utility.

## 6. What changes in the paper

- The planned and the registered results are described in the order in which they were registered: first whether the recent errors are not worse by more than one point
  (the one confirmatory test), then the two as equivalent. The paper also says that the protocol did not expect this, and why the interval was narrower than planned.
- The utility results get their own place in both result sections, marked as added after the test. If a gain has an interval above zero only for high risk
  aversion, or rests on few harvests or one crop, the text says so. It is a reason for a new test, not a confirmed result.
- The noise level stands next to the gross difference.
- The World Food Programme's label of the Pakistani prices ("retail") is named in the main text.
- Corrections of wording from both reviews; a comparison with Landman et al. (2026), now read in full; neutral words for farmers and advisers; shorter headings, as the journal asks.

## 7. Additions after a third review (December 27, 2026, 01:13 Pakistan time)

A third review of v1.29 arrived while v1.30 was being written (8.2 of 10). It agrees with the second one on the yardstick and prints its own numbers, computed from our files, for most of
what follows. This part was written before the additions to the programs. The status of all of it is the same: exploratory, after the result of the test, from sales already seen.

- (a) Sure amounts. The mean utility of a way over all its sales, with the weights of the test, turned back into the sure value of a sale with the same utility (the certainty equivalent
  over all harvests). Differences between ways in points. Intervals: the 5th and the 95th percentile of 50,000 samples of whole harvests drawn with replacement, the same harvests for both ways;
  for the United States also in blocks of 2, 3, 5 and 7 neighboring harvests (the last is followed by the first), because shocks can last longer than a year. All block lengths are reported.
- (b) The choice and its value apart. The distribution's advice for risk aversion a, scored with risk aversion b, against the median, for a and b in 1, 2, 4. The median's advice is the same for every a.
- (c) From gamma 2 to 4: the yearly gain at 4 minus the yearly gain at 2, with the intervals of part 1. One interval that includes zero and one that does not are not a comparison of the two.
- (d) The planned grid. H3 is a slope over gamma 0, 1, 2 and 4 in the seasonal certainty equivalent. The same slope is computed by utility over all harvests. At gamma 0 the distribution acts through its mean.
  H3 keeps its planned reading and its p-value.
- (e) Place by place. The sure amount of every market or state over its own harvests first, then averaged over the places of a crop and the crops, for a farmer who stays in one place.
- (f) The discount against the distribution: how often they sell in different months, how far apart the sales then are, and what is left on average.
- (g) `external_us/check_trail.py` must fail if a file that belongs to the repository is missing; so far it only counted such files as "not stored". Only the forecasts of the single models may be missing.
- (h) The gain at every gamma without the harvest that matters most at gamma 4 (the review names 2024 for Pakistan and 2008 for the United States), and wheat in the U.S. harvest of 2008 as an example,
  chosen because it is the worst case, not a typical one. Written down after (a) to (g) had been computed.

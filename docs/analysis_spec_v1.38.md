# Specification of the numbers added in draft v1.38

Written on January 2, 2027, 22:02 Pakistan time, before the program `code/simple_rules.py` was written or run. All of it is exploratory. It values sales at prices and with forecasts that the paper already has; no price is downloaded and no model is
fitted. The registered tests are not touched: U3 and U4 of the first U.S. test stay as they are, and nothing here belongs to the second one.

## 1. Why

A review of draft v1.37 arrived on January 2, 2027, at 21:59. It says that the paper asks others to compare a distribution "with a point forecast plus a simple hedge", but for farmers who first avoid low prices it compares the distribution only with the
median treated as certain. Two simple rules that use no description of the risk would leave as few sales below the reference price. The list of analyses had been closed with `docs/analysis_spec_v1.35.md`. This is an exception, because it tests a claim
that is already in the text (Sections 6.5, 7.5, 8.1 and 9.2).

**What was known when this was written.** The numbers of the review. United States, first three crops, sales below the reference in percent: median 48.9, distribution with the shared fallback 45.4, simple rule 1 45.2; distribution with its own fallback
41.9, simple rule 2 40.2; sale at harvest 48.1. Average shortfall: 11.47, 11.25, 11.24, 12.24, 12.90, 11.24. Average revenue over a sale at harvest: 1.85, 2.07, 0.09, 1.22, -1.35, 0. Revenue of the distribution minus that of the rule: +1.97 (-0.12 to +4.67)
and +2.57 (+0.32 to +5.19). Pakistan, sales below cost of 60: median 9, shared fallback 7, rule 1 7, own fallback 2, rule 2 2, sale at harvest 9. The review tried seven versions of the rules. It did not have the prices of the four new crops, so nothing is known there.

## 2. The two simple rules

The farmer decides every month from the harvest month (k = 0) on and sells at the latest eight months later (k = 8), at the costs of the paper. V(k) is the value of a sale in month k after costs, and b the reference price, both relative to the price in the harvest month.

- **Rule A (median and target price).** Sell in the first month in which V(k) >= b. In a month in which V(k) < b follow the median's advice: sell if no later month has a higher value at the median forecast, otherwise wait.
- **Rule B (target price only).** Sell in the first month in which V(k) >= b, otherwise in the last month. It uses no forecast.

Rule A is set against the distribution with the shared fallback, because both fall back on the median; rule B against the distribution with its own fallback, because both wait for the reference price when nothing is acceptable. These pairs are those of the review.
The other five versions that it tried are computed as well and go into the supplement: rule B with an end after two or four months, and rule A with a band of 10, 20 or 30 percent (sell while b <= V(k) < (1 + band) b, otherwise follow the median).

## 3. Data and measures

Pakistan: the 60 market-seasons, recalibrated ensemble, cost of production as the reference. First three U.S. crops: the sales of U3 and U4, reference = average harvest price of the five previous years. Four new U.S. crops: the same rule, limit (10 percent), fallbacks and
reference as registered for the first test, with the stored forecasts of the second test; every state and harvest that has the nine prices of a sale, all forecasts and the five earlier harvest prices. **The protocol of the second test does not contain this. It is added later, and the text says so.**

Measures: percent of sales below the reference; average shortfall (zero for a sale at or above the reference); average revenue over a sale at harvest; all in the weights of the paper (states, crops, harvests; where a crop has no state in a harvest, the average of the other crops).
Comparisons, with the intervals of the paper (United States: combined 90 percent interval over the 42 harvests; Pakistan: sign-flip interval over 13 harvests): distribution with the shared fallback minus rule A; distribution with its own fallback minus rule B;
median minus each of them; for the new crops also median minus distribution with both fallbacks (the comparisons U3 and U4). No p-value, because the rules were chosen after the results were known.

Other settings, for the two main pairs in the United States: single crops; a reference from three years; a reference 10 percent higher and lower; limits of 5 and 20 percent.

## 4. What changes in the paper, fixed before the numbers are seen

- No sentence credits the distribution with fewer low sales without naming the simple rule next to it, unless the distribution leaves clearly fewer (the interval of the difference lies below zero) on the first three crops **and** on the new ones.
- If a rule leaves clearly more low sales than the distribution on the new crops, the text says so.
- The difference in average revenue is reported with its interval for both sets of crops, whatever it shows. If it is clear on the first crops only, it is called open.
- A second program that shares no code with the first has to find every sale of both rules and of the distribution.

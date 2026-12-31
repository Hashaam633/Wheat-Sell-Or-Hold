# A Second Outside Test on U.S. Sorghum, Barley, Oats and Spring Wheat Prices

Fourth addendum to the registered analysis plan for *When Does Probabilistic Forecasting Pay? Evidence From Grain Sell-or-Hold Decisions in Pakistan and the United States*

Muhammad Hashaam, Hamza Chaudhary, Haroon Bilal, Daniyal Adeeb, Jawad Hassan. Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan. December 31, 2026.

## 1. Summary

Our paper asks when advice to sell or hold stored grain is worth more if it uses a whole forecast distribution instead of its median. A first test on U.S. winter wheat, corn and soybeans was registered before we saw the prices (https://osf.io/wr69y). It compared average revenue: a simpler description of risk earned as much as the distribution, within the registered margin of one percent of the harvest price. Later we asked what the distribution is worth to a farmer who dislikes risk. In the same U.S. data, selling by the distribution was worth 1.06 percent of the harvest price more than following the median with the whole crop. Two simpler strategies lie between these two. Selling half of the crop at harvest, without any knowledge of the risk, was worth 0.72 more than the median’s advice for the whole crop. Selling in parts by the size of the risk was worth another 0.39. The shape of the distribution added −0.05. We found this in sales that we had already seen, after a review had tried 22 ideas on them. It is therefore a hypothesis and not a tested result.

This addendum registers a test of the last two comparisons on four other U.S. crops, before we open any of their prices. Step 1 asks whether a farmer who sells in parts by the size of the risk does better than one who sells half at harvest. Step 2, read only if step 1 holds, asks whether the shape of the distribution adds less than a quarter of a percent. We will report the result whatever it shows.

The test is not a forecast of future prices. The harvests are in the past, and they are the same 42 years as in the first test. What is new is the crops. What is fixed in advance is the question, the data, the rules, the code and how the result will be read.

## 2. What we know when registering

**The comparisons in the data that we have seen** (relative risk aversion 4; sure amounts in percent of the harvest price; 90 percent intervals; the farmers are defined in Section 5):

| Comparison | United States: winter wheat, corn, soybeans | Pakistan: wheat |
| --- | --- | --- |
| D − M: the distribution over its median | +1.06 (+0.25 to +2.28) | +1.19 (−1.26 to +3.79) |
| H − M: half at harvest over the median | +0.72 (−0.18 to +1.90) | +0.51 (−1.60 to +2.70) |
| N − H: in parts by the size of the risk, over half at harvest (step 1) | +0.39 (+0.19 to +0.61) | +0.76 (−0.02 to +1.52) |
| D − N: shape of the distribution (step 2) | −0.05 (−0.14 to +0.03) | −0.08 (−0.41 to +0.21) |
| O − M: one sale by the size of the risk, over the median | +1.13 (+0.28 to +2.26) | +1.33 (−1.87 to +4.68) |
| N − O: what the choice of the share adds, once the size is known | −0.02 (−0.19 to +0.16) | −0.05 (−0.98 to +0.90) |
| O − H: one sale by the size of the risk, over half at harvest | +0.41 (+0.11 to +0.73) | +0.82 (−0.71 to +2.29) |
| O − D: one sale by the size of the risk, against the whole distribution in parts | +0.07 (−0.09 to +0.22) | +0.14 (−0.92 to +1.15) |
| N − Y: today’s size of the risk against the usual size | +0.08 (−0.23 to +0.63) | +0.51 (−0.36 to +1.40) |
| N − H, every decision a month earlier (T1) | +0.27 (+0.10 to +0.43) | +0.97 (+0.03 to +1.91) |
| Z − H: the size taken from past errors (T2) | +0.36 (+0.13 to +0.59) | +0.42 (−0.26 to +1.12) |
| N minus the same farmer with half the size (T4) | +0.55 (−0.003 to +1.35) | +0.06 (−0.93 to +1.06) |

How much of the gain over the median belongs to selling a part early and how much to knowing the risk depends on the order of the steps. From M over H to N the first step is worth 0.72 and the second 0.39; from M over O to N they are worth 1.13 and −0.02. In these data a farmer who knows the size of the risk gained nothing detectable more by splitting the crop, and one who does not know it can still sell half at harvest. The harvest of 2008, after which prices fell sharply, weighs heavily: without it, H − M is +0.30, O − M +0.74, N − H +0.37 and N − Y −0.09. The program of this test, run on the three crops of the first test, gives all these U.S. numbers again (external_us2/control.py).

**About the new crops.** We have opened no table, file or chart with their monthly prices. Before the first test a few national monthly wheat prices (some months of 2016 and one of 2024) had appeared in search results. We know the number of months with an entry for each state, from the record counter on the page of the USDA database (counted on December 28, 2026; the counter shows no price); the usual harvest dates; and the general history of U.S. grain prices, such as the price peaks of 1996, 2008, 2012 and 2022. All five authors have confirmed that they have not looked at monthly U.S. farm prices of these crops. The code was tried only on made-up prices and on the three crops of the first test.

**Changed before the registration.** Two earlier versions of this document were finished on December 28, 2026, and not filed (12:32, commit 2fac83e of our private repository; 13:17, commit a14c5e0). Each was changed after two reviews of the paper had asked for it.

- *Second version:* step 1 is described as a comparison of two strategies; the farmers O and Y were added, and with them the split in both orders and the comparison N − Y; a test of the right size against twice the size was replaced by a test of O − H.
- *This version (December 31, 2026):* O − H is reported with its interval but no longer tested, because such a test would fail in half of the studies even if the pattern is true (Section 8); six other tests are left and have new numbers. O − D is added, also without a test. What we expect for the harvest of 2008 is written down in Section 7. Section 6 says whose choice the margin is.

The two steps, their margin, the crops, the rules for the data, the forecasts and the sales were the same in all versions. No price of the new crops was opened in between.

**What is not independent.** The harvests are those of the first test, and grain prices move together: sorghum follows corn, and spring wheat follows winter wheat. A year that was lucky for one crop can have been lucky for its neighbor. In the first test the yearly numbers of N − H had a correlation of 0.47 between corn and soybeans, −0.09 between corn and wheat and −0.10 between soybeans and wheat. A result on new crops in the same years is weaker evidence than a result in new years. Test T6 in Section 7 takes this up.

## 3. Data

**Prices.** Prices received by farmers, by state and month, from the Quick Stats database of the National Agricultural Statistics Service (NASS, U.S. Department of Agriculture), as in the first test: average prices of open-market sales at the first point of sale (NASS, 2015, p. 2-25), final published values, January 1977 to August 2026. Only price ratios are used, so the unit (dollars per bushel or per hundredweight) does not matter.

| Crop | Quick Stats item | Harvest usually ends in | States expected by the counts |
| --- | --- | --- | --- |
| Sorghum | SORGHUM, GRAIN - PRICE RECEIVED, MEASURED IN $ / CWT | November (2), December (2) | 4: Kansas, Nebraska, Oklahoma, Texas |
| Barley | BARLEY - PRICE RECEIVED, MEASURED IN $ / BU | September (4) | 4: Idaho, Montana, North Dakota, Washington |
| Oats | OATS - PRICE RECEIVED, MEASURED IN $ / BU | August (5), September (3) | 8: Iowa, Michigan, Minnesota, Nebraska, North Dakota, Pennsylvania, South Dakota, Wisconsin |
| Spring wheat | WHEAT, SPRING, (EXCL DURUM) - PRICE RECEIVED, MEASURED IN $ / BU | August (1), September (4) | 5: Idaho, Minnesota, Montana, North Dakota, South Dakota |

**Which states and crops enter.** The rule decides, not the list above, because the counter also counts months whose value USDA withheld.

1. A state enters by the rule of the first test: a price in at least 95 percent of the 596 months and no run of missing months longer than three.
2. A crop enters if at least three of its states enter.
3. If fewer than three crops are left, both limits are relaxed once, for all crops: 90 percent of the months and runs of at most six.
4. The test is run if at least two crops are left. If not, it is not run, and we report that.

The program that applies the rule looks at which months have a price and not at the prices. We will list all states and their coverage.

**Missing months.** As in the first test, a missing month carries the last published price forward, as model input only. A state and year enters the comparison if USDA published the prices of the month before the harvest month, of the harvest month and of the eight months after it, and if all forecasts exist. All other state-years are left out and listed with the reason. If a crop has no state in a harvest year, the number of that year is the average over the other crops.

**Harvest month.** The month in which the harvest usually ends in the state: column “End” in the NASS handbook of usual planting and harvesting dates (NASS, 2010; sorghum for grain p. 23, barley p. 7, oats p. 17, spring wheat p. 33).

**Interest and costs.** The federal funds rate in the harvest month (FEDFUNDS) plus 5 percentage points; a loss of 0.3 percent a month; storage of 0.3 percent of the harvest price a month. All as in the first test.

## 4. Forecasts

Everything is taken over from the first test, with its registered programs: each crop is one panel; seven models that need past prices only (seasonal naive, seasonal climatology, SARIMA, ETS, Markov-switching autoregression, LightGBM quantile regression, quantile regression forest); 19 quantiles of the log price change over 1 to 12 months, issued every month from January 1981; one refit a year, in the month before the first states of the crop finish their harvest; the equal-weight average of the seven models; and the monthly recalibration of its spread for each state. The harvests of 1981 to 1983 start the recalibration and the error histories. The harvests of 1984 to 2025 are scored.

## 5. The farmers and their sales

A farmer has one unit of grain in the harvest month and must sell within eight months. The value of a sale after k months, relative to the harvest-month price, is V = [R(1 − 0.003)^k − 0.003k] / (1 + r)^(k/12), where R is the price ratio and r the yearly interest rate. The farmer has constant relative risk aversion of 4 over the value of the whole crop, u(V) = (1 − V^(−3)) / 3. All farmers have the same median forecast. Where we say that a farmer knows the size of the risk, this farmer uses the forecast’s own estimate of it; nobody knows the true size.

- **M** follows the median with the whole crop: each month the median is treated as certain, and everything is sold as soon as no later month is worth more.
- **H** sells half at harvest and follows the median with the other half. H knows nothing about the risk.
- **O** knows the median and the size of the risk and sells the whole crop in one month: everything is sold as soon as the expected utility of a sale now is at least that of the best later month. The log price change is normal around the median, with the variance of the recalibrated distribution.
- **N** knows the same as O and sells in parts.
- **D** sells in parts and knows the recalibrated distribution.
- **Z** sells in parts like N, but takes the variance from the median’s own errors: forecasts for the same waiting time issued in the last 36 months whose outcome is known, pooled over the states of the crop.
- **Y** sells in parts like N, but takes the usual size of the risk: the mean variance of the recalibrated distributions of all earlier harvests of the crop, for the same two months after harvest (first harvest: the mean of that harvest). Y does not see whether the risk is larger or smaller than usual this year.

**Why this farmer?** Risk aversion 4 over the value of the crop stands for someone for whom this sale is nearly all of the income, or who is less averse to risk but has debts to pay from it. At 1 and 2 the gain of the first crops was small and uncertain. We report 1 to 5.

**Sales in parts.** Each month the farmer chooses the share of the remaining grain to sell now, in tenths, and one later month for the rest, by the expected utility of the whole crop (100 equally likely levels of the distribution). On a tie the larger share is sold. The first part is sold, and the farmer decides again a month later. What is left in the last month is sold then. If a decision is taken a month before the sale (T1), this month’s price and a later price are linked as in a random walk, on a fixed grid of 35 by 35 equally likely pairs, without random numbers.

**Unit.** We average the utility over the states of a crop, then the crops, then the harvests, and turn the mean into the sure amount with the same utility, in percent of the harvest price. A difference between two farmers is a difference of sure amounts. Each harvest contributes c + c^4(U − mean U), where U is the mean utility of the harvest and c the sure amount. The mean of these 42 contributions is the sure amount, and the tests and intervals use them.

## 6. The two steps and how they will be read

**Step 1.** N minus H, decisions in the month of the sale: a farmer who sells in parts by the size of the risk, against one who sells half at harvest and knows nothing about it.

**Step 2, read only if step 1 holds.** D minus N, decisions in the month of the sale: the shape of the distribution. The two farmers differ in nothing else. The margin is 0.25 percent of the harvest price, or $25 on grain worth $10,000. It is our own choice and was not measured among farmers: it stands for an adviser who already has the median and the size of the risk and asks whether the shape is worth forecasting as well. Two comparisons show how small it is. One month in store costs at least 0.6 percent (loss and storage) before interest, so selling a month too late costs more than twice the margin. At a price of $4 a bushel the margin is one cent, the last digit that USDA publishes. We use the margin for step 2 only.

**The combined interval** is that of the first test: two 90 percent intervals for the mean of the 42 yearly numbers, one from the sign-flip test of whole harvests (99,999 random patterns and the observed one) and one from a studentized bootstrap over harvests (9,999 draws). It runs from the smaller lower end to the larger upper end. For each method this is a one-sided test at the 5 percent level, and both must agree. Because the order is fixed, the two steps need no correction for multiple tests.

Every result falls in exactly one row of this table. L1 and U1 are the ends of the combined interval of step 1, L2 and U2 those of step 2, all unrounded. An end that is exactly 0 or ±0.25 does not count as above or below that value.

| Case | Combined intervals | Reading | What we will write in the paper |
| --- | --- | --- | --- |
| 1 | L1 above 0; L2 above −0.25 and U2 below +0.25 | Both steps hold | On four new crops, selling by the size of the risk again did better than selling half at harvest, and the shape of the distribution again added less than a quarter of a percent |
| 2 | L1 above 0; the second interval reaches −0.25 or +0.25 | Only step 1 holds | On four new crops, selling by the size of the risk again did better than selling half at harvest. What the shape adds stays open, unless the second interval lies entirely above or below 0. Then we say that the shape adds or costs something, with the size |
| 3 | L1 at 0 or lower; U1 at 0 or higher | Step 1 does not hold | That selling by the size of the risk does better than selling half at harvest was not confirmed on new crops. It stays an exploratory result, and the abstract says so. We do not call the two farmers equal |
| 4 | U1 below 0 | Half at harvest did better | We withdraw the claim that selling by the size of the risk pays more than this simple hedge |

Each sentence holds for these crops and harvests, for the selling rules, costs and weights of this document and for a farmer with risk aversion 4, and the paper will say so. In case 1 we also say it if the second interval lies entirely above or below 0. Four examples, in the order of the table: step 1 from +0.1 to +0.7 with step 2 from −0.2 to +0.1; +0.1 to +0.7 with −0.1 to +0.3; −0.1 to +0.6; −0.7 to −0.1.

**What step 1 does not say.** N differs from H in two ways: N knows the size of the risk, and N can choose how much to sell each month. Step 1 compares these two strategies. It does not say how much of the gain over the median is information and how much is diversification, because this depends on the order of the steps; Section 7 reports both orders. Nor does it say that a fresh forecast of the risk is better than its usual size, or that a farmer who sells once by the size of the risk keeps the value of the whole distribution; the comparisons N − Y and O − D in Section 7 describe these two.

The abstract of the paper will name the result of step 1 in every case. The number of crops in the text follows the rule of Section 3.

**What the main table will show, whatever the outcome:** the harvests, crops, states and state-years used, and those left out with the reasons; for both steps the mean, both intervals and the combined one, the larger one of the two p-values, the harvests with a positive, a negative and no difference, and the range of the mean when one harvest is left out; the case of the table; and every departure from this plan. The number of state-years is never used as the number of independent observations.

## 7. Other comparisons

**Six other tests.** They are a separate family. Each asks whether a mean lies above zero, with the larger p-value of the two methods, and they are corrected together by Holm’s method. A test holds if its corrected p-value is at most 0.05. These tests cannot change the reading of Section 6.

- T1. N minus H if every decision is taken a month before the sale, on the forecast of the month before.
- T2. Z minus H: the size of the risk taken from past errors alone.
- T3. D minus M: the whole gain of the distribution over its median.
- T4. N minus the same farmer who believes in half of the standard deviation.
- T5. N minus H in barley and oats alone (one of them, if only one enters). Their prices are less tied to the first three crops than those of sorghum and spring wheat.
- T6. N minus H beyond what goes with the first three crops. From the 42 yearly numbers x of step 1 we subtract b times the yearly numbers y of winter wheat, corn and soybeans (external_us2/first_years.csv, known now), where b = Σxy / Σy² is the slope of a line through zero, and test the mean of what is left. If N had no advantage over H in either set of crops and only luck was shared, this mean would be zero. If step 1 holds and T6 does not, we will say that the confirmation may partly be the same good years seen again.

**Three more comparisons, fixed in advance, without a test.** Each is reported in every case with its combined interval. If the interval lies entirely above or below 0, we say which of the two farmers did better; otherwise we say that the data cannot tell them apart. We do not call two farmers equal.

- N minus Y: the size of the risk today against its usual size. It asks most directly whether a fresh forecast of the risk is needed. In the first three crops it was +0.08 (−0.23 to +0.63), and by the calculation of Section 8 a test would find a difference of this size in only 6 of 100 studies.
- O minus H: one sale by the size of the risk, against half at harvest. This compares knowing the risk with a simple hedge without the choice of the share.
- O minus D: one sale by the size of the risk, against the whole distribution in parts. Whatever the interval shows, we will not claim that one sale keeps the value of the whole distribution; this study has no test for such a claim.

**The harvest of 2008, and what we expect there.** In the first three crops the simpler strategies O, Z and Y differ from N mainly in one harvest, that of 2008, after which U.S. winter wheat lost a quarter of its price in four months. The forecasts of that harvest showed about 1.5 times the usual size of the risk. We therefore report this harvest on its own. The table shows its contribution c + c^4(U − mean U) to each difference in the first three crops, in percent of the harvest price, and the sign that we expect for the average of the new crops.

| Harvest of 2008 alone | First three crops, decisions in the month of the sale | First three crops, a month earlier | Expected on the new crops, both times |
| --- | --- | --- | --- |
| N − H: size from the forecast, in parts | +1.41 | +0.89 | above 0 |
| O − H: size from the forecast, one sale | −0.80 | −3.59 | below 0 |
| Z − H: size from past errors, in parts | −2.55 | −5.97 | below 0 |
| Y − H: usual size, in parts | −5.47 | −10.79 | below 0 |

We will say for each line and each time of decision whether the sign came out as expected, and also give the numbers of the single crops and the size of the forecast next to the usual size. One harvest has no interval and proves nothing. The new crops share this year with the first ones, and we know that grain prices fell together after the summer of 2008, so the expected signs would not be independent evidence. Other signs would weaken what the paper says about this harvest, and we will say that too.

**Reported without tests, whatever they show:** the split in both orders (M to H to N to D, and M to O to N to D) and O minus H, for risk aversion 1 to 5 and for both times of decision; N against the same farmer with 0.25, 0.5, 0.75, 1.25, 1.5, 2 and 3 times the standard deviation, compared directly; Y, Z and D minus H, and O minus D; all of these without the harvest of 2008, and the range when any one harvest is left out; an interval from 9,999 samples of whole harvests in which both sure amounts are computed again in every sample; every farmer against a sale at harvest; single crops; the harvests of 1984 to 2004 and of 2005 to 2025; the farmers O, N, D, Z and Y against the fixed share of the crop on the median’s advice that would have been best with hindsight; average revenue and its swing between harvests; the number and the time of the sales; the old and the new crops together, each crop with the same weight; the correlations of the yearly numbers between crops; the quantile score and the coverage of the forecasts; and the comparisons of the first test (average revenue, one sale, risk aversion 2) on the new crops.

## 8. How strong is the test?

We drew artificial studies from the stored sales of the first three crops (external_us2/planning.py; 10,000 studies for each line, no price of the new crops). Every new crop behaves like one of the three, drawn at random, and its states and the 42 harvests are drawn with replacement. The table shows how often the steps hold.

| Crops and states | Step 1, pattern true | Both steps, pattern true | Step 1, gain half as large | Step 1 by mistake, no gain |
| --- | --- | --- | --- | --- |
| 4 crops with 4, 4, 8 and 5 states (the counts) | 73% | 54% | 34% | 6% |
| 4 crops with 3 states each | 69% | 49% | 33% | 7% |
| 3 crops with 4, 8 and 5 states | 69% | 48% | 32% | 6% |
| 3 crops with 3 states each | 63% | 41% | 31% | 8% |
| 2 crops with 8 and 5 states | 63% | 38% | 30% | 7% |

So even if the pattern of the first crops is true, step 1 fails in about one of four studies, and both steps hold in about half of them. A gain that is only half as large would be found in one of three studies. Case 3 is therefore quite possible even if N is better than H, and we will report it as such. With every decision a month earlier (T1) the advantage of N over H is found in 55 percent of the studies. A test of O minus H would find its advantage in 49 percent of the studies, and in 24 percent with every decision a month earlier. A test that fails so often says little when it fails, so O − H has none. If the shape were worth exactly 0.25 percent, step 2 would hold by mistake in about 5 percent, and if it cost exactly 0.25 percent, in about 8 percent. The share of mistakes of step 1 is a little above the 5 percent of the test. The interval of step 1 reaches about 0.28 to each side, that of step 2 about 0.11.

The calculation has two limits. The new crops may behave differently from the first ones, because fewer farmers grow them and their prices are averages of fewer sales. And the harvests are not new: if good and bad years are shared with the first crops, the result will look more like the first one than in this calculation, which is the reason for test T6.

## 9. Order of work

1. This document and the code are registered on OSF. The link and the time of the registration are written in external_us2/LOG.md and external_us2/registration.txt. The program that runs the test stops if the second file is missing.
2. The data are downloaded: the Quick Stats prices for the four items of Section 3, one file for each crop with the years 1977 to 2026. The interest rates are the file of the first test. The checksums of the files and the date and time of the first download are written in the log.
3. The code runs once, in the order of external_us2/run_us2.sh. If a program error stops it, we fix the error, list the change and its reason, and run it again. We will not change a rule, a model, a crop, a state, a year or a margin after seeing a result.
4. All results are reported in the paper or its supplement, and in an update on OSF. Any departure from this document is listed with its reason in the log and in the paper.

No Pakistani data are downloaded for this test. The embargo on new Pakistani, World Bank and State Bank data in our earlier registrations stays in force.

**Use of AI.** The design, the code and this text were prepared with the help of an AI system (Claude, Anthropic) and checked by the authors, who are responsible for them. The system has general knowledge of U.S. price history from its training. No setting was chosen by trying it on prices of the new crops: the settings come from the paper, from the first test, from the NASS handbook or from the planning calculation in Section 8.

## References

Board of Governors of the Federal Reserve System. (2026). *Federal funds effective rate* [FEDFUNDS]. FRED, Federal Reserve Bank of St. Louis. https://fred.stlouisfed.org/series/FEDFUNDS

Hashaam, M. (2026a, November 21). *When does probabilistic forecasting pay? Analysis plan for wheat sell-or-hold advice in Pakistan* [Registration, embargoed until November 21, 2027]. OSF Registries. https://osf.io/cgj2a

Hashaam, M. (2026d, December 25). *An outside test on U.S. wheat, corn and soybean prices (third addendum to the analysis plan)* [Registration, embargoed until November 21, 2027]. OSF Registries. https://osf.io/wr69y

National Agricultural Statistics Service. (2010, October). *Field crops: Usual planting and harvesting dates* (Agricultural Handbook No. 628). U.S. Department of Agriculture. https://esmis.nal.usda.gov/sites/default/release-files/vm40xr56k/dv13zw65p/z603r1055/planting-10-29-2010.txt

National Agricultural Statistics Service. (2015). *Price program: History, concepts, methodology, analysis, estimates, and dissemination. Chapter two: Prices received program* (Version 11). U.S. Department of Agriculture. https://www.nass.usda.gov/Surveys/Guide_to_NASS_Surveys/Prices/Chapter%20Two%20Prices%20Received%20v11%2003092015.pdf

National Agricultural Statistics Service. (2026). *Quick Stats* [Database]. U.S. Department of Agriculture. https://quickstats.nass.usda.gov

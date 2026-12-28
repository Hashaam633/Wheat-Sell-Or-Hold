# A Second Outside Test on U.S. Sorghum, Barley, Oats and Spring Wheat Prices

Fourth addendum to the registered analysis plan for *When Does Probabilistic Forecasting Pay? Evidence From Grain Sell-or-Hold Decisions in Pakistan and the United States*

Muhammad Hashaam, Hamza Chaudhary, Haroon Bilal, Daniyal Adeeb, Jawad Hassan. Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan. December 28, 2026.

## 1. Summary

Our paper asks when advice to sell or hold stored grain is worth more if it uses a whole forecast distribution instead of its median. A first test on U.S. winter wheat, corn and soybeans was registered before we saw the prices (https://osf.io/wr69y). It compared average revenue and found no difference between the distribution and a simpler description of risk. Later we asked what the distribution is worth to a farmer who dislikes risk. In the same U.S. data it was worth 1.06 percent of the harvest price more than its median, and this gain has three parts: selling half of the crop at harvest (0.72), knowing the size of the risk (0.39) and the shape of the distribution (−0.05). We found this split in sales that we had already seen, after a review had tried 22 ideas on them. It is therefore a hypothesis and not a tested result.

This addendum registers a test of the two parts that concern the forecast, on four other U.S. crops, before we open any of their prices. Step 1 asks whether a farmer who knows the size of the risk does better than one who simply sells half at harvest and follows the median with the other half. Step 2, read only if step 1 holds, asks whether the shape of the distribution adds less than a quarter of a percent. We will report the result whatever it shows.

The test is not a forecast of future prices. The harvests are in the past, and they are the same 42 years as in the first test. What is new is the crops. What is fixed in advance is the question, the data, the rules, the code and how the result will be read.

## 2. What we know when registering

**The split in the data that we have seen** (relative risk aversion 4; sure amounts in percent of the harvest price; 90 percent intervals):

| Part | United States: winter wheat, corn, soybeans | Pakistan: wheat |
| --- | --- | --- |
| Total: distribution over median | +1.06 (+0.25 to +2.28) | +1.19 (−1.26 to +3.79) |
| Selling half at harvest | +0.72 (−0.18 to +1.90) | +0.51 (−1.60 to +2.70) |
| Knowing the size of the risk | +0.39 (+0.19 to +0.61) | +0.76 (−0.02 to +1.52) |
| Shape of the distribution | −0.05 (−0.14 to +0.03) | −0.08 (−0.41 to +0.21) |
| Size of the risk, every decision a month earlier | +0.27 (+0.10 to +0.43) | +0.97 (+0.03 to +1.91) |
| Size of the risk, taken from past errors alone | +0.36 (+0.13 to +0.59) | +0.42 (−0.26 to +1.12) |

The size has to be about right. In the U.S. data the 0.39 becomes −0.16 for a farmer who believes in half of the right standard deviation, and +0.16 for one who believes in twice the right one. The program of this test, run on the three crops of the first test, gives all these U.S. numbers again (external_us2/control.py).

**About the new crops.** We have opened no table, file or chart with their monthly prices. Before the first test a few national monthly wheat prices (some months of 2016 and one of 2024) had appeared in search results. We know the number of months with an entry for each state, from the record counter on the page of the USDA database (counted on December 28, 2026; the counter shows no price); the usual harvest dates; and the general history of U.S. grain prices, such as the price peaks of 1996, 2008, 2012 and 2022. All five authors have confirmed that they have not looked at monthly U.S. farm prices of these crops. The code was tested on made-up prices only.

**What is not independent.** The harvests are those of the first test, and grain prices move together: sorghum follows corn, and spring wheat follows winter wheat. A year that was lucky for one crop can have been lucky for its neighbor. In the first test the yearly gains from knowing the size of the risk had a correlation of 0.47 between corn and soybeans, −0.09 between corn and wheat and −0.10 between soybeans and wheat. A result on new crops in the same years is weaker evidence than a result in new years. Test T7 in Section 7 takes this up.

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

A farmer has one unit of grain in the harvest month and must sell within eight months. The value of a sale after k months, relative to the harvest-month price, is V = [R(1 − 0.003)^k − 0.003k] / (1 + r)^(k/12), where R is the price ratio and r the yearly interest rate. The farmer has constant relative risk aversion of 4 over the value of the whole crop, u(V) = (1 − V^(−3)) / 3. All farmers have the same median forecast.

- **M** follows the median with the whole crop: each month the median is treated as certain, and everything is sold as soon as no later month is worth more.
- **H** sells half at harvest and follows the median with the other half.
- **N** sells in parts and knows the median and the size of the risk. The log price change is normal around the median, with the variance of the recalibrated distribution.
- **D** sells in parts and knows the recalibrated distribution.
- **Z** sells in parts like N, but takes the variance from the median’s own errors: forecasts for the same waiting time issued in the last 36 months whose outcome is known, pooled over the states of the crop.

**Sales in parts.** Each month the farmer chooses the share of the remaining grain to sell now, in tenths, and one later month for the rest, by the expected utility of the whole crop (100 equally likely levels of the distribution). On a tie the larger share is sold. The first part is sold, and the farmer decides again a month later. What is left in the last month is sold then.

**Unit.** We average the utility over the states of a crop, then the crops, then the harvests, and turn the mean into the sure amount with the same utility, in percent of the harvest price. A difference between two farmers is a difference of sure amounts. Each harvest contributes c + c^4(U − mean U), where U is the mean utility of the harvest and c the sure amount. The mean of these 42 contributions is the sure amount, and the tests and intervals use them.

## 6. The two steps and how they will be read

**Step 1.** The size of the risk: N minus H, decisions in the month of the sale.

**Step 2, read only if step 1 holds.** The shape of the distribution: D minus N, decisions in the month of the sale. The margin is 0.25 percent of the harvest price. This is less than the loss of a single month in store (0.3) and about two thirds of what the size of the risk was worth in the first three crops (0.39).

**The combined interval** is that of the first test: two 90 percent intervals for the mean of the 42 yearly numbers, one from the sign-flip test of whole harvests (99,999 random patterns and the observed one) and one from a studentized bootstrap over harvests (9,999 draws). It runs from the smaller lower end to the larger upper end. For each method this is a one-sided test at the 5 percent level, and both must agree. Because the order is fixed, the two steps need no correction for multiple tests.

Every result falls in exactly one row of this table. L1 and U1 are the ends of the combined interval of step 1, L2 and U2 those of step 2, all unrounded. An end that is exactly 0 or ±0.25 does not count as above or below that value.

| Case | Combined intervals | Reading | What we will write in the paper |
| --- | --- | --- | --- |
| 1 | L1 above 0; L2 above −0.25 and U2 below +0.25 | Both steps hold | On four new crops, knowing the size of the risk again paid beyond selling half at harvest, and the shape of the distribution again added less than a quarter of a percent |
| 2 | L1 above 0; the second interval reaches −0.25 or +0.25 | Only step 1 holds | Knowing the size of the risk again paid. What the shape adds stays open, unless the second interval lies entirely above or below 0. Then we say that the shape adds or costs something, with the size |
| 3 | L1 at 0 or lower; U1 at 0 or higher | Step 1 does not hold | The value of knowing the size of the risk was not confirmed on new crops. It stays an exploratory result, and the abstract says so |
| 4 | U1 below 0 | The size of the risk lowers the sure amount | We withdraw the claim that knowing the size of the risk pays |

In case 1 we also say it if the second interval lies entirely above or below 0. Four examples, in the order of the table: step 1 from +0.1 to +0.7 with step 2 from −0.2 to +0.1; +0.1 to +0.7 with −0.1 to +0.3; −0.1 to +0.6; −0.7 to −0.1.

The abstract of the paper will name the result of step 1 in every case. The number of crops in the text follows the rule of Section 3.

**What the main table will show, whatever the outcome:** the harvests, crops, states and state-years used, and those left out with the reasons; for both steps the mean, both intervals and the combined one, the larger one of the two p-values, the harvests with a positive, a negative and no difference, and the range of the mean when one harvest is left out; the case of the table; and every departure from this plan. The number of state-years is never used as the number of independent observations.

## 7. Other comparisons

**Seven other tests.** They are a separate family. Each asks whether a mean lies above zero, with the larger p-value of the two methods, and they are corrected together by Holm’s method. A test holds if its corrected p-value is at most 0.05. These tests cannot change the reading of Section 6.

- T1. The size of the risk (N minus H) if every decision is taken a month before the sale, on the forecast of the month before. This month’s price and a later price are then linked as in a random walk, as in the paper.
- T2. The size of the risk taken from past errors alone: Z minus H.
- T3. The whole gain of the distribution over its median: D minus M.
- T4. The right size against half of it: N minus the same farmer who believes in half of the standard deviation.
- T5. The right size against twice that size: N minus the same farmer who believes in twice the standard deviation.
- T6. The size of the risk in barley and oats alone (one of them, if only one enters). Their prices are less tied to the first three crops than those of sorghum and spring wheat.
- T7. The size of the risk beyond what goes with the first three crops. From the 42 yearly numbers x of step 1 we subtract b times the yearly numbers y of winter wheat, corn and soybeans (external_us2/first_years.csv, known now), where b = Σxy / Σy² is the slope of a line through zero, and test the mean of what is left. If the size of the risk had no value in either set of crops and only luck was shared, this mean would be zero. If step 1 holds and T7 does not, we will say that the confirmation may partly be the same good years seen again.

**Reported without tests, whatever they show:** the three parts and the total for risk aversion 1 to 5 and for both times of decision; every farmer against a sale at harvest; single crops; the harvests of 1984 to 2004 and of 2005 to 2025; other sizes of the risk (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2 and 3 times the standard deviation); the farmers N, D and Z against the fixed share of the crop on the median’s advice that would have been best with hindsight; average revenue and its swing between harvests; the number and the time of the sales; the old and the new crops together, each crop with the same weight; the correlations of the yearly numbers between crops; the quantile score and the coverage of the forecasts; and the comparisons of the first test (average revenue, one sale, risk aversion 2) on the new crops.

## 8. How strong is the test?

We drew artificial studies from the stored sales of the first three crops (external_us2/planning.py; 10,000 studies for each line, no price of the new crops). Every new crop behaves like one of the three, drawn at random, and its states and the 42 harvests are drawn with replacement. The table shows how often the steps hold.

| Crops and states | Step 1, pattern true | Both steps, pattern true | Step 1, gain half as large | Step 1 by mistake, no gain |
| --- | --- | --- | --- | --- |
| 4 crops with 4, 4, 8 and 5 states (the counts) | 73% | 54% | 34% | 6% |
| 4 crops with 3 states each | 69% | 49% | 33% | 7% |
| 3 crops with 4, 8 and 5 states | 69% | 48% | 32% | 6% |
| 3 crops with 3 states each | 63% | 41% | 31% | 8% |
| 2 crops with 8 and 5 states | 63% | 38% | 30% | 7% |

So even if the pattern of the first crops is true, step 1 fails in about one of four studies, and both steps hold in about half of them. A gain that is only half as large would be found in one of three studies. Case 3 is therefore quite possible even if the size of the risk has a value, and we will report it as such. With every decision a month earlier (T1) the size of the risk is found in 55 percent of the studies. If the shape were worth exactly 0.25 percent, step 2 would hold by mistake in about 5 percent. The share of mistakes of step 1 is a little above the 5 percent of the test. The interval of step 1 reaches about 0.28 to each side, that of step 2 about 0.11.

The calculation has two limits. The new crops may behave differently from the first ones, because fewer farmers grow them and their prices are averages of fewer sales. And the harvests are not new: if good and bad years are shared with the first crops, the result will look more like the first one than in this calculation, which is the reason for test T7.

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

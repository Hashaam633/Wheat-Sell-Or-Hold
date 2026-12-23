# An Outside Test on U.S. Wheat, Corn and Soybean Prices

Third addendum to the registered analysis plan for *When Does Probabilistic Forecasting Pay? Evidence From Wheat Sell-or-Hold Decisions in Pakistan*

Muhammad Hashaam, Hamza Chaudhary, Haroon Bilal, Daniyal Adeeb, Jawad Hassan. Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan. December 23, 2026.

## 1. Summary

Our paper asks whether advice to sell or hold stored grain is worth more when it uses a whole forecast distribution instead of a single number. In Pakistan we have 13 harvests, too few to tell a small gain from none. In an exploratory comparison there, a simple method did no worse than the model’s own distribution: it takes the median forecast and adds the spread of that forecast’s recent errors. But the difference was uncertain, and it changed with the number of months of errors used.

This addendum registers a test of that comparison in another setting, before any of its price data are downloaded: monthly farm prices of winter wheat, corn and soybeans in U.S. states, for the 42 harvests from 1984 to 2025. The decision rules, costs, models and code are those of the paper. The main question is whether the simple method is not worse than the model’s distribution by more than one point of the harvest price. We will report the result whatever it shows.

The test is not a forecast of future prices. The harvests are in the past. What is fixed in advance is the question, the data, the rules, the code and how the result will be read.

## 2. What we know when registering

**From Pakistan** (60 market-seasons, 13 seasons; points of the May price; 90 percent interval):

| Comparison (monthly rule, γ = 2) | Difference | Note |
| --- | --- | --- |
| Recent errors (36 months) − model distribution | +2.24 (−1.38 to +6.00) | Without 2025: +0.52 |
| The same with errors of 24, 48 and 60 months, and all errors | −0.60, +0.64, −0.27, −0.71 | The 36-month window was the only alternative to all errors when we first ran the method |
| Model distribution − median alone | −0.36 (−2.48 to +1.76) | The registered test H1 of the paper |
| Recent errors − all past errors | +2.95 (+0.20 to +6.15) | Exploratory |

With the safety-first rule, sales below the cost of production fell from 9 of 60 with the median to 2 with either way of describing risk. When all methods use the same fallback in months in which no sale is safe, the fall is only from 9 to 7. With the seven models used in this test, instead of the paper’s eleven, the first difference in Pakistan is +1.61 (−0.35 to +3.82).

**About the U.S. data.** We have not opened a table of state prices, and we have made no forecast and no decision with U.S. data. We know: the number of months with a published value for each state and crop, from the row counter of the USDA database; the usual harvest dates; the general history of U.S. grain prices, such as the price peaks of 1996, 2008, 2012 and 2022; and a few national monthly wheat prices (some months of 2016 and one of 2024) that appeared in search results while we looked for the documentation. The code was tested on made-up prices only.

## 3. Data

**Prices.** Prices received by farmers, by state and month, from the Quick Stats database of the National Agricultural Statistics Service (NASS, U.S. Department of Agriculture), in dollars per bushel. They are average prices of open-market sales at the first point of sale, without government loans and payments (NASS, 2015, p. 2-25). We use the final published values, not first releases. The data start in January 1977, because the grain price survey has used a probability sample since that year (NASS, 2015, p. 2-3), and end in August 2026, the last sale month of the 2025 harvest.

| Crop | Quick Stats item | Harvest usually ends in | States expected by the row counts |
| --- | --- | --- | --- |
| Winter wheat | WHEAT, WINTER - PRICE RECEIVED, MEASURED IN $ / BU | July (9), August (5), September (1) | 15: Colorado, Idaho, Illinois, Indiana, Kansas, Michigan, Missouri, Montana, Nebraska, Ohio, Oklahoma, Oregon, South Dakota, Texas, Washington |
| Corn | CORN, GRAIN - PRICE RECEIVED, MEASURED IN $ / BU | November (11), December (5) | 16: Colorado, Illinois, Indiana, Iowa, Kansas, Kentucky, Michigan, Minnesota, Missouri, Nebraska, North Carolina, Ohio, Pennsylvania, South Dakota, Texas, Wisconsin |
| Soybeans | SOYBEANS - PRICE RECEIVED, MEASURED IN $ / BU | October (2), November (11 to 13), December (1) | 14 to 16: Arkansas, Illinois, Indiana, Iowa, Kansas, Kentucky, Michigan, Minnesota, Missouri, Nebraska, North Carolina, North Dakota, Ohio, Tennessee; Mississippi and Wisconsin if their gaps are short |

**Which states enter.** Every state in which at least 95 percent of the 596 months have a price and no run of missing months is longer than three. The rule decides, not the list above. We will list all states and their coverage.

**Why three crops.** Wheat is the crop of the paper. Wheat alone would give a weak test (Section 8). Corn and soybeans come from the same source and the same handbook, are stored and sold in the same way, and add price shocks that wheat does not share.

**Missing months.** A missing month carries the last published price forward, as in the Pakistani data, so no later price enters. It serves only as model input. It is never a scored origin, a target, a past error or a sale month. A state-season with a missing sale month is left out. Withheld values count as missing.

**Harvest month.** The month in which the harvest usually ends in the state: column “End” in the NASS handbook of usual planting and harvesting dates (NASS, 2010; winter wheat p. 34, corn for grain p. 9, soybeans p. 25). It takes the place of May in Pakistan.

**Interest.** The federal funds rate in the harvest month (series FEDFUNDS of the Federal Reserve Bank of St. Louis) plus 5 percentage points, as the paper adds 5 points to the policy rate.

## 4. Forecasts

Each crop is one panel. The format is that of the paper: 19 quantiles (5 to 95 percent) of the log price change over 1 to 12 months, issued every month from prices up to that month. Models are refitted once a year, in the month before the first states of the crop finish their harvest. The first forecasts are made in January 1981. The harvests of 1981 to 1983 are used only to start the recalibration and the error histories.

**Models.** The seven models of the paper that need prices only: seasonal naive, seasonal climatology, SARIMA, ETS, Markov-switching autoregression, LightGBM quantile regression and a quantile regression forest, with the paper’s settings. The two machine-learning models use the calendar month, the price changes over 1, 3, 6 and 12 months, and the lead. The error-correction model and M5 are left out because they need the world price and Pakistan’s support price; DeepAR and the Temporal Fusion Transformer because they need a graphics processor. The forecaster is the equal-weight average of the seven models’ quantiles. If a model cannot be fitted for a state in some year, that state’s forecasts and sales of the year are left out and listed.

**Ways of describing risk around the same median**, as in Table 4 of the paper: the median alone; the distribution as issued; the recalibrated distribution (“model distribution”); the median plus all past errors; the median plus the errors of forecasts made in the previous 36 months (“recent errors”), pooled over the states of the crop and centered by their median. Only errors whose outcome was already known are used.

## 5. Decisions

A farmer has one unit of grain in the harvest month and must sell within eight months. The value of a sale after k months, relative to the harvest-month price, is V = [R(1 − 0.003)^k − 0.003k] / (1 + r)^(k/12), where R is the price ratio and r the yearly interest rate.

**Monthly rule (rule B).** Each month the farmer sells if the value today is at least as high as the best expected utility of waiting, with constant relative risk aversion γ = 2.

**Safety-first rule (rule SF).** The farmer takes the option with the highest expected value among those with at most a 10 percent chance of a sale below a reference price. The reference price is the average harvest-month price of the previous five harvests in the state. If no option is safe, he takes the one with the lowest chance of a shortfall, as in the paper. In a second version all methods share one fallback: the option with the highest value at the median forecast.

## 6. The main comparison and how it will be read

For every harvest year from 1984 to 2025 we take the realized value of the sales advised by the recent errors minus that of the sales advised by the model distribution (rule B, γ = 2, base costs), average it over the states of each crop, then over the three crops. This gives 42 yearly numbers d, in percentage points of the harvest price.

**Margin.** One point. This is the margin of hypothesis H2 in our registered plan. It is also just below the lowest monthly cost of waiting in this test: 0.3 for loss, 0.3 for storage and 5/12 for interest, 1.02 points in all when the federal funds rate is zero.

**Tests.** Two one-sided tests at the 5 percent level must agree, or the statement is not made: the sign-flip test of whole years used in the paper (99,999 random patterns) and a studentized bootstrap over years (9,999 draws), which allows for skewed differences. Equivalently, we read the wider of the two 90 percent intervals of the mean of d:

| The 90 percent interval lies | Reading | What we will write in the paper |
| --- | --- | --- |
| above −1 | Recent errors are not worse by more than one point (step 1, the main test) | For this decision an adviser with a median forecast and its recent errors does not need the model distribution |
| above −1 and below +1 | The two are equivalent within one point (step 2) | The same, with no useful difference in either direction |
| above 0 | Recent errors are better (step 2) | The simple method is preferable |
| below 0 | The model distribution is better | The pattern seen in Pakistan does not hold elsewhere; the full distribution earns its cost |
| anywhere else | Undecided | We give the interval and make no recommendation between the two |

Step 2 is read only if step 1 holds, so it needs no correction for multiple tests. More than one of the first three rows can apply.

## 7. Other comparisons

**Secondary tests**, corrected together by Holm’s method, with the same two-test rule and the same yearly averages:

- S1. The model distribution and the median alone are equivalent within one point (rule B).
- S2. Recent errors earn more than all past errors (rule B). This was the clearest difference in Pakistan.
- S3. With the safety-first rule, the model distribution leads to a smaller share of sales below the reference price than the median alone.
- S4. The same as S3 when all methods share one fallback.

**Reported without tests, whatever they show:** each crop alone; expected utility instead of the mean value; decisions taken one month before the sale; a doubled storage cost; γ of 0, 1 and 4; harvests 1984–2004 and 2005–2025; leave-one-year-out means and a block bootstrap; errors of 24, 48 and 60 months; every single model; every state; the quantile score and the interval coverage of the four distributions; a fixed selling month chosen from earlier harvests; a version of the recent errors that keeps only one number for each waiting time; and a screen that asks how many decisions could be left to the median alone (the cut-off is set each year to catch 95 percent of the earlier months in which the median and the distribution disagreed).

**Bridge.** The seven-model ensemble was also run on the Pakistani data before this registration (Section 2).

## 8. How strong is the test?

We drew artificial studies of 42 years from the 13 season differences that the seven-model ensemble gives in Pakistan (standard deviation 4.6 points) and applied the rule of Section 6. If half of the shocks are shared by the three crops, the 90 percent interval is about 1.1 points to each side. If the true difference is zero, the rule then says “not worse” in 54 percent of the studies; with wheat alone, in 37 percent. If the true difference is one point in favor of the recent errors, it says “not worse” in every study and “better” in 54 percent. When the recent errors are truly one point worse, it wrongly says “not worse” in 2 percent; when they are truly one point better, it wrongly says “equivalent” in 5 percent. An undecided result is therefore possible, and we will report it as such.

## 9. Order of work

1. This document and the code are registered on OSF.
2. The data are downloaded: the Quick Stats prices for the three items of Section 3, one file for each crop with the years 1977 to 2026, and FEDFUNDS. The checksums of the files and the download date are recorded.
3. The code runs once, in the order of external_us/run_us.sh. If a program error stops it, we fix the error, list the change and its reason, and run it again. We will not change a rule, a model, a state, a year or a threshold after seeing a result.
4. All results are reported in the paper or its supplement, and in an update on OSF. Any deviation from this document is listed with its reason.

No Pakistani data are downloaded for this test. The embargo on new Pakistani, World Bank and State Bank data in our earlier registrations stays in force.

**Use of AI.** The design, the code and this text were prepared with the help of an AI system (Claude, Anthropic) and checked by the authors, who are responsible for them. The system has general knowledge of U.S. price history from its training. No setting was chosen by trying it on U.S. prices: the settings come from the paper, from the NASS handbook or from the planning calculation in Section 8.

## References

Board of Governors of the Federal Reserve System. (2026). *Federal funds effective rate* [FEDFUNDS]. FRED, Federal Reserve Bank of St. Louis. https://fred.stlouisfed.org/series/FEDFUNDS

Hashaam, M. (2026a, November 21). *When does probabilistic forecasting pay? Analysis plan for wheat sell-or-hold advice in Pakistan* [Registration, embargoed until November 21, 2027]. OSF Registries. https://osf.io/cgj2a

Hashaam, M. (2026b, December 4). *Prospective test on the 2026 season and the 2027 support price (addendum to the analysis plan)* [Registration, embargoed until November 21, 2027]. OSF Registries. https://osf.io/kmjef

Hashaam, M. (2026c, December 19). *Prospective tests of a trade-aware forecaster and of the 2027 season (second addendum to the analysis plan)* [Registration, embargoed until November 21, 2027]. OSF Registries. https://osf.io/qfkcj

National Agricultural Statistics Service. (2010, October). *Field crops: Usual planting and harvesting dates* (Agricultural Handbook No. 628). U.S. Department of Agriculture. https://esmis.nal.usda.gov/sites/default/release-files/vm40xr56k/dv13zw65p/z603r1055/planting-10-29-2010.txt

National Agricultural Statistics Service. (2015). *Price program: History, concepts, methodology, analysis, estimates, and dissemination. Chapter two: Prices received program* (Version 11). U.S. Department of Agriculture. https://www.nass.usda.gov/Surveys/Guide_to_NASS_Surveys/Prices/Chapter%20Two%20Prices%20Received%20v11%2003092015.pdf

National Agricultural Statistics Service. (2026). *Quick Stats* [Database]. U.S. Department of Agriculture. https://quickstats.nass.usda.gov

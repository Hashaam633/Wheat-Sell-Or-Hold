# Additions of draft v1.29

Written on December 26, 2026, 20:23 Pakistan time, after an outside review of draft v1.28 ("IJF review and U.S. verification", 9.1 of 10) and before
the programs below were written. The review names three weak areas (literature 8.4, writing 8.5, generalizability 8.4) and one error of
description, and it asks for no new model, no new data and no new test. There is none here: every price below was already stored in v1.28.

**What was known when this was written.** The review refitted the two tree models of the Pakistani part with the price inputs of the U.S. test, on
the files of draft v1.25, and prints the results: recent errors minus distribution +1.51 with seven models (13 sales better, none worse), +1.28
without ECM and M5, distribution minus median -0.38 and -0.27. All results of the U.S. test are known. So nothing here is a prediction, nothing is
tested, there is no new p-value, and everything is labeled as described or exploratory.

## 1. The error: two of the "price-only" models see more than prices in Pakistan

Sections 7.5, 8 and S12 of v1.26 to v1.28, the captions of Figure 5 and Tables S31 and S74, and the registered protocol (Sections 2 and 3) call the
seven models of the U.S. test "price-only". That is true of the U.S. test. In Pakistan, LightGBM and the quantile forest also use the gap between
the domestic and the world price, the policy rate and the type of market (`code/benchmark_local.py`, FEAT), as Section 5.3 of the paper says. The
seven are the same model families, not the same models. The set "without the two world-price models" (without ECM and M5) still held these two.
The U.S. test itself is not touched: its features are listed correctly in the protocol and used in `external_us/us_forecast.py`.

What is done: every such sentence is corrected, the correction is listed in Table S7 and in `external_us/LOG.md`, and the registered files stay as
they are.

## 2. The same inputs in both countries (exploratory; `code/same_inputs.py`)

The two tree models are fitted again on the Pakistani data with the features of the U.S. test: calendar month, log price changes over 1, 3, 6 and
12 months, and the lead. Same yearly refits, settings, seed and quantile levels.

- A, only the inputs change: trained on all 17 series of the paper's panel. This is what the review did. It is the main reading, because it
  changes one thing at a time.
- B, inputs and panel as in the U.S. test: trained on the five wheat markets only, one panel for one commodity.

The two refitted models replace the stored ones in three ensembles: the paper's eleven, the seven families of the U.S. test, and the nine without
ECM and M5 (with refitted trees, the set in which no model sees a world price). Everything after the forecasts is unchanged. Reported: the mean
differences D - M, R - D and R - M with their 90 percent intervals, by harvest, gross and net; the sales that differ; the sales that move against
the stored version; Lahore and Multan in 2025; the quantile scores; and the crossed forecasts of Table S31 with the refitted seven as a third source.
(M: median treated as certain, D: recalibrated distribution, R: median plus errors of the last 36 months; rule B, gamma 2.)

How it is read: the paper's numbers stay. If the interval of R - D includes zero with A and with B, the reading stays that the Pakistani lead of the
recent errors is not reliable. A difference between the stored and the refitted version says how much the answer depends on inputs; it is not the
effect of the world price, because three inputs change together.

## 3. How far do the results carry? (described; `external_us/us_carry.py`, `code/carry.py`)

The sales are simulated at monthly average prices and with modeled costs. For the pairs D - M, R - D and R - M, in the U.S. test (all crops and
each crop) and in Pakistan (eleven and seven models), with the weights of the main comparisons:

- (a) Other costs of waiting. The mean number of months that each way stores, and the difference between two ways. If a month of waiting cost one
  point of the harvest price more than we assume and nobody changed his advice, the comparison would move by minus this difference.
- (b) Other prices. A farmer gets the monthly average times (1 + e), with e of mean zero and a standard deviation of 5 percent. The standard deviation
  that this adds to the mean difference is computed by formula, once with e independent between farmers' state-seasons and months, once with one e for
  all states of a crop (all markets of Pakistan) in a month. A discount that is the same in every month changes nothing, because values are measured
  against the price of the harvest month.
- (c) Single places. For each of the 43 state series and the five Pakistani markets: the number of harvests, the share of harvests in which the two
  ways sell in different months, the mean absolute difference and the mean difference. Reported as ranges over the series and as a table in the
  order of the crops and states, without a test and without a ranking.
- (d) The settings of Table S72: in how many of them the interval stays within one point.

How it is read: as a statement about simulated sales in 48 series, not about farmers elsewhere.

## 4. What would perfect choice between two ways be worth? (described; `code/gross_net.py`, `external_us/us_gross_net.py`)

If an adviser knew in advance which of two ways would earn more in every single case, he would gain (gross - |net|) / 2 over the better of the two
fixed ways. The review gives 1.05 points for the U.S. comparison and 1.03 and 1.18 for the two Pakistani ones, from rounded numbers. They are computed
from the stored values.

## 5. Text

The main text is shortened around one question. No number changes with it; every number that leaves the main text stays in the supplement. The
closest studies are read in full where a free copy exists, and the paper says which were read.

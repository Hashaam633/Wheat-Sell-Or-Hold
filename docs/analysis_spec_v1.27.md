# What draft v1.27 adds after the outside audit of v1.25

Date: December 26, 2026. The audit ("Repository audit", 8.9 of 10, with a kit of scripts, logs and tables) reached us on December 26, after
the U.S. test had been registered (December 25, 20:38), run and written up in draft v1.26. Its authors had only the archive of v1.25. This
file was written after the audit had been read and **before** the parts marked *not known yet* were computed. No new price and no new
forecast is used. Everything here describes or corrects; nothing replaces a registered or planned result, and no p-value is reported.

## 1. The first month of the window of recent errors (`code/window_edge.py`, `external_us/us_edge.py`)

**What the programs do.** An error counts at decision month t if its outcome was known at t and its forecast was issued later than t minus
36 months. The window of 36 calendar months therefore ends with the decision month itself, whose own forecasts have no outcome yet, so the
errors come from forecasts issued at most 35 months before (for a waiting time of h months: h to 35 months before). Both programs for the
Pakistani data and both programs for the U.S. data do the same. The paper and the filed U.S. protocol say "the previous 36 months", which
a reader can take to include the forecasts issued exactly 36 months before. The specification of v1.23 (part 5b) and the caption of Table
S23 of draft v1.26 say that the 12 extra months of the longer window were issued "25 to 36 months earlier"; the programs use 24 to 35.

**What is done.** The definition of the programs stays, in the paper and in the U.S. test, whose program was registered with the protocol.
The wording is made exact. Next to it we report the other reading, with the month at the edge counted as well (windows of 24, 36, 48 and 60
months), for the same farmers, rule and costs:

- Pakistan, *known from the audit*: recent errors minus distribution +2.03 (-1.92 to +6.11) instead of +2.24 with 36 months, three of 60
  sales in another month; +0.06, +0.54 and -0.84 instead of -0.60, +0.64 and -0.27 with 24, 48 and 60 months. New: the same for recent
  errors minus median, without the harvest of 2025, and the number of sales below the cost of production with both fallbacks.
- U.S. harvests, *not known yet*: the main comparison, U2 and the safety-first counts with the 36th month included, each crop, the other
  windows, and the number of sales in another month.

**Reading, fixed now.** The registered result stands whatever the other reading shows. We report the other reading with the case of the
protocol's table into which it would fall. No window is chosen by what it earned.

## 2. The power of the planned test for both readings of H1 (`code/power_v3.py`)

The paper says that a true gain that shifted every season by the same amount would be detected 80 percent of the time if it were 2.7
points. That number belongs to the seasonal certainty equivalent. For the mean realized value, the reading that the paper puts first, it is
3.0 points (*known from the audit*; the same draws, grid and test). Both are now computed by the script. The second design of v1.6, in which only
seasons with different advice can carry a gain, caps the power at 60 percent; the paper mentions it again.

## 3. Advice that changes with the random start (`code/advice_stability.py`)

*Known from the audit:* among the five trainings of the two networks with the paper's settings at least two different sale months occur in 12
of the 60 market-seasons for the distribution, 12 for the median and 13 for the recent errors; among all 15 trainings in 25, 33 and 33.
*Not known yet:* what such a change is worth, and whether the forecast itself shows which advice is fragile.

- **Cost of a change.** For every market-season and way of giving advice: the mean absolute difference between the values of the sale in two
  different runs, over all pairs of runs, in points of the May price. Reported as a mean over the market-seasons with at least two sale months
  and over all 60, for the five runs and for all 15.
- **Close call.** In the paper's own run, month by month until the sale, the gain promised by waiting (best certainty equivalent of a later month
  over the value of selling now, minus one). The closest call of a market-season is the smallest absolute gain on this path. It is a close
  call if it is below 1 percent, the threshold used since v1.22; 0.5 and 2 percent are reported as well.
- **Table.** Market-seasons with and without a close call, and in how many of each group at least two of the five (of the 15) runs sold in
  different months.
- **Reading, fixed now.** If most of the changing market-seasons had a close call and few of the others changed, the paper says that an
  adviser can see from the forecast itself which advice is fragile. If not, it says that he cannot. The runs share the 13 harvests and nine of the
  eleven models, so this describes one source of change only.

## 4. Forecasts at or below zero (`code/forecast_audit.py`)

DeepAR forecasts in rupees, so a low quantile can fall below zero, and a logarithm then gives no number. *Known:* this happens for one level of
one stored forecast (DeepAR, wholesale price of Lahore, issued in April 2025 for April 2026), which has no published outcome. The script now
counts such levels in all stored forecast files and stops if one of them is scored or enters a decision.

## 5. The release

- `code/verify_numbers.py` ends with an error code if a check fails or if there is no check at all.
- `docs/run_manifest_*.json` also records the checksum of the content of every compressed file, because the bytes of a compressed file change
  with its time stamp; `code/check_manifest.py` compares a copy of the repository with the manifest by both.
- `requirements-tests.txt` names the version of pytest. `requirements.txt` is one of the 21 registered files and stays as it is.
- New unit tests: a forecast issued 35 months before the decision counts and one issued 36 months before does not, an outcome that is not
  yet known never counts (both programs, both countries), and a sale value exactly at the cost of production is not below it.

## 6. Added when the results were known

- Table S20 of the supplement now also gives the contribution of each of the eight changed sales to H1; the audit lists the same numbers.
- `external_us/check_us.py`, the second program for the U.S. test, also computes the other reading of the window (all 5,292 sales with 36 months, and
  the means with 24, 48 and 60).

# Result of the Second Registered U.S. Test: Sorghum, Barley, Oats and Spring Wheat

Report on the fourth addendum to the analysis plan for *When Does Probabilistic Forecasting Pay? Evidence From Grain Sell-or-Hold Decisions in Pakistan and the United States* (https://osf.io/4tmd9)

Muhammad Hashaam, Hamza Chaudhary, Haroon Bilal, Daniyal Adeeb, Jawad Hassan. Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan.

## 1. In short

Case 3 of Section 6: step 1 does not hold. That selling by the size of the risk does better than selling half at harvest was not confirmed on new crops. It stays an exploratory result, and the abstract says so. We do not call the two farmers equal.

Step 1, sales in parts by the size of the risk against half at harvest: +0.39 percent of the harvest price (combined 90 percent interval −0.17 to +0.84). Step 2, the shape of the distribution: −0.04 (−0.11 to +0.03); reading: not read, because step 1 does not hold.

The result holds for these crops and harvests, for the selling rules, costs and weights of the protocol and for a farmer with risk aversion 4.

## 2. The two steps

| Item | Step 1: N − H | Step 2: D − N |
| --- | --- | --- |
| Mean of the yearly numbers, percent of the harvest price | +0.390 | −0.036 |
| First three crops, for comparison | +0.39 (+0.19 to +0.61) | −0.05 (−0.14 to +0.03) |
| 90 percent interval, sign-flip test | −0.058 to +0.840 | −0.102 to +0.030 |
| 90 percent interval, studentized bootstrap | −0.174 to +0.780 | −0.107 to +0.027 |
| Combined interval | −0.174 to +0.840 | −0.107 to +0.030 |
| Larger of the two p-values | 0.11 (above zero) | 0.0001 (within ±0.25) |
| Harvests with a positive, a negative, no difference | 31, 11, 0 | 19, 23, 0 |
| Range of the mean when one harvest is left out | +0.33 to +0.54 | −0.05 to −0.02 |

Harvests: 42. States and state-years by crop: barley 3 (115); oats 5 (187); sorghum 3 (118); spring wheat 5 (202). Left out: a month without a published price: 50 (barley 11, oats 23, sorghum 8, spring wheat 8). The number of state-years is not the number of independent observations.

## 3. The six other tests

They are corrected together by Holm's method and cannot change the reading above. T6: slope 0.19, correlation of the yearly numbers with those of the first three crops -0.01; reading: not read, because step 1 does not hold.

| Test | New crops | First three crops | Larger p | Corrected p | Holds |
| --- | --- | --- | --- | --- | --- |
| T1 the size of the risk, every decision a month earlier, N - H | +0.26 (−0.30 to +0.69) | +0.27 (+0.10 to +0.43) | 0.20 | 0.79 | no |
| T2 the size taken from past errors alone, Z - H | +0.43 (−0.12 to +0.87) | +0.36 (+0.13 to +0.59) | 0.0947 | 0.57 | no |
| T3 the whole gain over the median, D - M | +0.35 (−0.37 to +1.34) | +1.06 (+0.25 to +2.28) | 0.24 | 0.79 | no |
| T4 the right size against half of it | +0.23 (−0.35 to +1.39) | +0.55 (−0.003 to +1.35) | 0.35 | 0.79 | no |
| T5 the size of the risk, barley and oats alone, N - H | +0.50 (−0.72 to +1.40) | – | 0.22 | 0.79 | no |
| T6 the size of the risk, beyond what goes with the first three crops in the same years | +0.31 (−0.25 to +0.77) | – | 0.16 | 0.79 | no |

## 4. The three comparisons without a test

| Comparison | New crops | First three crops | Reading fixed in advance |
| --- | --- | --- | --- |
| N - Y: the size of today against the usual size | +0.35 (+0.15 to +0.61) | +0.08 (−0.23 to +0.63) | the size of today adds something |
| O - H: one sale by the size of the risk, over half at harvest | +0.31 (−0.46 to +0.91) | +0.41 (+0.11 to +0.73) | one sale and half at harvest cannot be told apart |
| O - D: one sale by the size of the risk, against the whole distribution in parts | −0.05 (−0.30 to +0.19) | +0.07 (−0.09 to +0.22) | one sale and the whole distribution cannot be told apart |

## 5. The harvest of 2008

Contribution of this harvest alone, average of the new crops, and whether the sign is the one that we had written down. The size of the risk that the forecasts showed at harvest, four months ahead, was 1.19 times the usual size (first three crops: about 1.5). One harvest proves nothing.

| | Month of the sale | Sign as expected | A month earlier | Sign as expected |
| --- | --- | --- | --- | --- |
| N - H | −5.80 | no | −6.86 | no |
| O - H | −8.61 | yes | −9.63 | yes |
| Z - H | −6.41 | yes | −10.83 | yes |
| Y - H | −9.46 | yes | −10.61 | yes |

## 6. How the test was run

- Registered on OSF on December 31, 2026, between 11:31 and 11:32 (Pakistan time, UTC+5). The first price file was saved at 11:46.
- The registered programs ran once: started 2026-12-31T06:56:14Z, code f72daca115905c5e542ede177b1917ba456f55bc; finished 2026-12-31T07:42:42Z (UTC).
- A second program that shares no code with the first compared 9,952 sale values; 0 differ.
- Departures from the protocol: see `LOG.md`.
- SHA-256: `results/second_test.json` efaadbcc86c797fac7aada3ddd1e485a0b17ab3e7b68711b2d2ae16c9b6dad17; `results/second_test_sales.csv.gz` 850c5999f104659dfa65278708036b9ff071437b6ef5d1068ee17eedf3a9d8e5.
- The downloads: sorghum 352961576411a73170833f433dbd1156b028c8b8231bc610c7158e59aa30718c; barley ddedebb8a891d06cc5e2869c69c3432acac3e5843b77061f0822ccdb3c3002ef; oats e4da0e18113ff4484ecc1684d2d8b268bacc8afe4e6e681fe13fc33988798ffb; spring wheat 3ab12f6036101f6f7caef1c76ca790e97e5296bfa2b09a249a6914f1c1772428.

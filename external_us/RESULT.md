# Result of the Registered Test on U.S. Wheat, Corn and Soybean Prices

Report on the third addendum to the analysis plan for *When Does Probabilistic Forecasting Pay? Evidence From Wheat Sell-or-Hold Decisions in Pakistan* (https://osf.io/wr69y)

Muhammad Hashaam, Hamza Chaudhary, Haroon Bilal, Daniyal Adeeb, Jawad Hassan. Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan. December 26, 2026.

## 1. In short

The simple method (the median forecast with the spread of its own recent errors) and the model’s distribution are equivalent within one point: −0.04 points of the harvest price, combined 90 percent interval −0.49 to +0.41. This is case 1 of Section 6 of the protocol; the direction is open. For this decision, an adviser with a median forecast and its recent errors gives up less than one point by not using the model distribution. The test was run once, and nothing departed from the protocol.

## 2. What was done, and when (Pakistan time, UTC+5)

- The protocol and the code were registered on December 25, 2026, at 20:38, and approved by email before 20:50.
- The first price file was saved at 21:30. The Quick Stats site refused the authors’ usual connection, so the three files were exported through a virtual private network (VPN). They are the site’s own exports. The interest rate was downloaded from FRED at 21:44.
- The test ran once, from 21:45 to 00:22 on December 26. No model failed to fit and no program stopped.
- A second program, which shares no code with the registered one and was written before any result was known, found the same month and value for all 19,412 sales that it compared.
- On December 26 the main numbers of this report were added to the registration as an update.
- The filed PDF is version 2c and the filed code archive version 2d. They differ only in the words of the protocol that say whether the code repository is public. The PDF counts as the registered text. The repository is private while the paper is under review and will be public when the paper is published.

## 3. The main test

| Item of Section 6 | Result |
| --- | --- |
| Harvest years, crops, states | 42 years (1984 to 2025), 3 crops, 43 state series (13 wheat, 16 corn, 14 soybeans) |
| State-seasons used; left out | 1,768; 38 (wheat 11, corn 2, soybeans 25), all because a sale month has no published price |
| Mean and median of d (recent errors minus distribution) | −0.04 and −0.19 points |
| Years with a positive, a negative, no difference | 18, 24, 0 |
| 90 percent interval, sign-flip test | −0.49 to +0.41 |
| 90 percent interval, studentized bootstrap | −0.49 to +0.41 |
| Combined interval; case | −0.49 to +0.41; case 1 |
| p-value: not worse by more than one point | 0.0006 |
| p-value: equivalent within one point | 0.0006 |
| p-value: recent errors earn more | 0.56 |
| p-value: model distribution earns more | 0.45 |
| Sales in the same month; recent errors earlier; later | 1,175; 228; 365 |
| Range of the mean without one year; without two years | −0.14 to +0.07; −0.25 to +0.18 |
| Largest extra cost at which the distribution breaks even | +0.04 points (−0.41 to +0.49) |
| Departures from the protocol | None |

## 4. The four secondary tests (U1 to U4 in the paper)

| Test | Result (combined 90 percent interval) | p, corrected by Holm’s method |
| --- | --- | --- |
| S1. Distribution and median equivalent within one point | −0.01 (−0.35 to +0.31): yes | 0.0004 |
| S2. Recent errors earn more than all past errors | 0.00 (−0.42 to +0.43): not shown | 0.50 |
| S3. Safety-first rule: fewer sales below the reference price with the distribution than with the median | 48.9 against 41.9 percent, difference +7.07 (+4.37 to +10.51): yes | 0.0004 |
| S4. The same with one shared fallback | 48.9 against 45.4 percent, difference +3.58 (+1.82 to +6.60): yes | 0.0004 |

## 5. Described without a test

Single crops: wheat −0.55 (−1.10 to −0.04), corn +0.38 (−0.40 to +1.24), soybeans +0.06 (−0.90 to +0.96). In all other settings that Section 7 of the protocol lists (expected utility, decisions one month earlier, doubled storage cost, γ of 0, 1 and 4, both halves of the period, errors of 24, 48 and 60 months and all errors, each of the seven models alone) the interval of the main difference includes zero. The online supplement of the paper gives every one of these results, with the states, the scores, the fixed selling month and the screen.

Added after the result was known: the safety-first rule makes shortfalls rarer, not smaller. With the rule’s own fallback the sales that still fell below the reference price missed it by 29.2 percent of the harvest price with the distribution and by 23.4 with the median, and the average shortfall over all sales rose from 11.5 to 12.2 percent. With the shared fallback it fell to 11.3 percent.

The protocol’s words “the previous 36 months” can be read in two ways. The registered program counts forecasts issued at most 35 months before the decision. With those issued exactly 36 months before counted as well, the main difference is +0.02 points (−0.45 to +0.49), again case 1; 96 of 1,768 sales fall in another month, and for wheat alone the difference is −0.37 (−0.98 to +0.18).

## 6. Checksums (SHA-256)

- data/nass_prices_received_wheat.csv: 681ef54d457329c806800b039defb7562ac657b4c17a30542e23ca1fa32cf829
- data/nass_prices_received_corn.csv: fa6a6d387dbb8d0217e9ded0dfc4eaee244f56438ba32f63fecec27518581e11
- data/nass_prices_received_soybeans.csv: df48b9153b0a3c31b4054f9ce91cd4e379da63e29f66d9b56ac33f83ee866413
- data/fedfunds.csv: 7e5e2231b51b81124cf04ec3b8bb9c0fa789fa61a18d0de72560683ab8c02849
- results/us_results.json: 2c9545bbfd79d93ab29c438d54109d92af349346b440c33c1c4079d526c4fb68
- results/us_rows.csv.gz: cc76714c4a067e60b5c23fe27de2c674812f917115ed546ced5473e297205a83

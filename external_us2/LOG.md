# Log of the second U.S. test

Times are Pakistan time (UTC+5). Every line is written when the event happens and is not changed afterwards.

## Events

| Event | Date and time | By | Evidence |
| --- | --- | --- | --- |
| Two-page plan for the test, before any new data | December 28, 2026, 00:35 | authors | plan for the advisor |
| The advisor agrees that the test is done before the submission | December 28, 2026, told at 11:19 | Daniyal Adeeb, reported by Muhammad Hashaam | message |
| The site of the USDA database refused the authors' usual connection (403), as on December 25. With a virtual private network (VPN) the page opened | December 28, 2026, 11:20 to 11:28 | Muhammad Hashaam | |
| Months with an entry counted for each state with the record counter of the page ("Selected items filter to ... records"). The counter returns only a number of records; "Get Data" was not used and no price was shown | December 28, 2026, 11:29 to 11:46 | authors | results/month_counts.csv |
| The program of this test run on the three crops of the first test: it gives the numbers of the paper (212 numbers, largest difference 0.00000002) | December 28, 2026, 11:34, and with the final program 12:32 | authors | control.py |
| The whole test run on made-up prices with three states for each crop: forecasts of the seven models, sales, both steps, other tests. The second program finds the same 6,000 sale values, the same means and the same reading | December 28, 2026, 11:36 to 12:27 | authors | made_up.py, check2.py |
| Planning calculation of Section 8 of the protocol | December 28, 2026, 11:54 | authors | results/planning.json |
| Tests of the program passed | December 28, 2026, 12:31 | authors | tests/test_us2.py |
| First version of the protocol and the programs finished; two files prepared for OSF at 12:37 and not filed | December 28, 2026, 12:32 | authors | commit 2fac83e |
| Two reviews of draft v1.33 ask for changes to the plan before it is registered. Step 1 becomes a comparison of two strategies in words; the farmers O and Y, both orders of the split and the comparison N - Y are added; T5 is changed. Crops, rules, forecasts, the two steps and the margin stay | December 28, 2026, 12:44 | two reviewers; changes by the authors | docs/analysis_spec_v1.34.md; "Changed before the registration" in the protocol |
| The changed program run on the three old crops (332 numbers, largest difference 0.00000004) and on the made-up prices (the second program finds the same 8,000 sale values, means and reading); planning calculation repeated; tests passed | December 28, 2026, 12:57 to 13:13 | authors | control.py, check2.py, results/planning.json, tests/test_us2.py |
| Second version of the protocol and the programs finished (commit a14c5e0); two files prepared for OSF at 13:18 and not filed | December 28, 2026, 13:17 | authors | commit a14c5e0 |
| Two reviews of draft v1.34 ask for small changes to the plan before it is registered. O - H keeps its interval but has no test any more; O - D is added without a test; the signs that we expect for the harvest of 2008 are written down; the protocol says whose choice the margin is. Crops, rules, forecasts, sales, the two steps and the margin stay | December 31, 2026, 09:00 | two reviewers; changes by the authors | "Changed before the registration" and Section 7 of the protocol |
| The changed program run on the three old crops: it gives the numbers of the paper (332 numbers, largest difference 0.00000004) and the numbers of 2008 in the protocol | December 31, 2026, 09:11, and with the final program 09:28 | authors | control.py, first_years.csv |
| The changed program run on the made-up prices of December 28: the second program finds the same 8,000 sale values, means, reading and numbers of 2008 | December 31, 2026, 09:20 | authors | made_up.py, check2.py |
| Tests of the changed program passed (8 checks) | December 31, 2026, 09:22 | authors | tests/test_us2.py |
| Third version of the protocol and the programs finished; two files prepared for OSF | December 31, 2026, 09:29 | authors | the commit is named in the registration |
| All five authors say yes to this sentence: "I have not looked at monthly U.S. farm prices of sorghum, barley, oats or spring wheat, and I will not look at them until the test has run." | December 31, 2026, 11:26 (time of the message) | told by M. Hashaam | the plan may be filed |
| Protocol and programs registered on OSF, before any price of the four crops was downloaded | December 31, 2026, between 11:31 (finished draft on the review page) and 11:32 (link received) | Muhammad Hashaam | https://osf.io/4tmd9, registration.txt with the checksums of both files |
| The four price files downloaded from Quick Stats, one for each crop. The first one was saved at 11:46, after the registration and after the registration was written into this log (commit a2c72eb, 11:32). The page of the site shows a table before a file can be saved; the first author was asked not to read it | December 31, 2026, 11:46 (told at 11:55) | Muhammad Hashaam | SHA-256, first 16 digits: sorghum 352961576411a731, barley ddedebb8a891d06c, oats e4da0e18113ff448, spring wheat 3ab12f6036101f6f |
| The files opened only to see that they are complete: items, states, years, months, number of entries without a value; no price was shown. Rows: sorghum 4,324, barley 6,169, oats 8,540, spring wheat 4,198 (count of December 28: 4,320, 6,162, 8,528 and 4,192; the new rows are those of November 2026). Entries without a value (withheld or not available): 305, 672, 1,175 and 144 | December 31, 2026, 11:55 | authors | data/nass_prices_received_*.csv |

## Departures from the protocol

None so far. A departure would be listed here with its date, its reason and the results it can affect.

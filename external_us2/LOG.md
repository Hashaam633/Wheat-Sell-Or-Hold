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
| The registered programs run once, in the order of run_us2.sh (panel, forecasts, test). No program stopped and no model failed to fit. All four crops entered by the first rule of Section 3: sorghum 3 states, barley 3, oats 5, spring wheat 5 | December 31, 2026, 11:56 to 12:42 | authors | results/run_times.txt, results/second_test_output.txt; code f72daca |
| Result: case 3, step 1 does not hold. N - H +0.39 (-0.17 to +0.84); step 2 is not read; none of the six other tests holds; N - Y lies above zero, O - H and O - D do not lie on one side; N - H for the harvest of 2008 does not have the expected sign | December 31, 2026, 12:38 (first seen), all numbers 12:42 | authors | results/second_test.json, RESULT.md |
| The second program, started from the forecasts of the seven models: 9,952 sale values compared, none differs; same means, same case | December 31, 2026, 12:43 | authors | results/check2.json, results/check2_output.txt |
| The second program once more, from the stored average (six decimals), which is what the repository holds: one of the 9,952 sale values falls on the other side of a tie (oats in Wisconsin, harvest of 1986, farmer Z with decisions a month earlier). It enters no registered comparison | December 31, 2026, 12:45, and with the final form of the program 12:51 | authors | check_average.py, results/check2_from_average.json |
| The first three crops put next to the new ones for a figure and a table | December 31, 2026, 12:43, and with the final form of the program 12:53 | authors | compare.py, results/compare.json |
| The months in which farmer N sold the oats in the three harvests with the largest losses, computed with the functions of check2.py. In the harvest of 2025 (Wisconsin only) 80 percent of the crop was sold three months after the harvest month, at 89 percent of the harvest price, and 20 percent after seven months, at 110 percent; in the month before and in the month after the first sale the price was above that of the harvest month | December 31, 2026, 13:13 | authors | behind one sentence each in Sections 7.4 and S43 of the paper |
| The result and the remark on the program below added to the page of the registration on OSF as an update; the email of OSF that the update was accepted came at 19:35 | January 2, 2027, 19:35 | M. Hashaam | https://osf.io/4tmd9 |

## Departures from the protocol

None. The programs ran as registered, once and without a change.

## Remarks on the registered programs, found after the run

- In the part "parts of the data" of results/second_test.json the comparison "size of today over the usual size" for the harvests of 2005 to 2025 starts the usual size again in 2005, because the program cuts the data before it computes the usual size. By the protocol the usual size is that of all earlier harvests of the crop. compare.py gives this number: +0.42 (+0.08 to +1.01) instead of +0.65 (-0.04 to +4.01). It is a description without a test; no other number is concerned (code/verify_numbers.py computes all of them again from the stored sales).

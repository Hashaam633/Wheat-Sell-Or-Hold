# What draft v1.25 adds from the two co-author computers

Date: December 25, 2026. The two checks themselves were defined before they were run, in `docs/analysis_spec_v1.23.md` (part 1, the new
training of DeepAR and the transformer; part 2, the whole analysis on another computer). Both came back on December 25. This file was
written **after** the results of part 1 had been computed by the rules written there and after the report of part 2 had been read. So it
does not plan anything in advance: it says which additions were made when the results were known. No new forecast and no new price is used.

## 1. The two neural networks trained again (`code/deep_refits.py`)

- Reported exactly as defined on December 23: all 15 runs and the three means of five starts, points 1 to 6 of the specification, and the
  reading rules given there (in how many runs the 90 percent interval contains zero, and in which direction it lies if it does not).
- **Added now:** the difference between recent errors and distribution without the harvest of 2025, the part of it that comes from the two
  sales in Lahore and Multan in 2025, and the sale months of 2025. Reason: the paper says that these two sales make up 78 percent of the
  difference, so a reader will ask whether that holds in the new runs.
- **Also added now:** the recent errors minus the median alone, with its interval. The two differences defined on December 23 add up to it, so any
  reader can work it out from them. It is positive in all 15 runs and its interval excludes zero in ten, which is a stronger result than the
  paper's own (+1.87, -0.33 to +4.21). We report it together with the fact that we looked for it only after we knew the other two.
- The 15 runs share the same 13 harvests and the same nine other models. They are not 15 independent pieces of evidence, and we do not test
  how many of them have the same sign.

## 2. The whole analysis on an Apple computer (`code/rerun_differences.py`, `docs/rerun_apple_m1/`)

- The run used commit a0ff63a (c57add1 in the present history): the code and results of draft v1.22 plus the two folders for the co-authors.
  The analyses added in v1.23 and v1.24 were not part of it. They need a run of the version that is submitted.
- **Comparison by field.** Every entry of `results/paper_numbers.json` of that commit against the same entry of the Mac run: value, absolute
  and relative difference; entries that only one side has, with the reason; the forecasting models whose scores or decisions differ at all.
- **Values near a limit.** All one- and two-sided p-values that lie on different sides of 0.05 on the two computers. An entry counts as a
  p-value if the name of its field says so (`p`, `p_...`, `..._p`, `...pvalue`, `p_value...`).
- **Lists sorted by a score** are first put into the same order. The report compares lists by position. In the two lists of the tests between
  models, the Markov-switching model and the ensemble, whose scores are nearly equal, trade places on the Mac. A first version of the
  comparison read this as two more p-values on the other side of 0.05 (27 instead of 25). A co-author's own count, 25, showed the mistake.
- **Three kinds of processor.** The paper already reports the main results with the matrix routines of an older processor type
  (`code/kernel_check.py`, `code/theory_checks.py`). M5 minus SARIMA and the scores are added there, so that the reference computer, the older
  routines and the Mac can be shown side by side.
- **Rule for the text.** Where a statement of the paper rests on a p-value that lies on the other side of 0.05 on the Mac, the statement is
  changed: it gives the values and no longer calls them significant. The stored results stay those of the reference computer.

## 3. The protocol of the U.S. test

`external_us/PROTOCOL.md` lists what we know when registering. It was finished on December 23 and has not been registered yet. Section 2 now also
says what the Pakistani data showed after that date (one paragraph). The other 20 files that the registration lists with their checksums, and all
other parts of the protocol, are unchanged, except for a note that the repository is private at present.

## 4. A tie in one list

`code/guarantee_diagnostics.py` lists the three harvests with the largest squared errors. For the forecast of no payment, 2016 and 2017 tie
exactly for the third place, and the two computers listed different ones. The later harvest now comes first in a tie. This
replaced 2016 by 2017, with the same number, in two entries of the stored file and changes nothing in the paper.

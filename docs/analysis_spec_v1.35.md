# Specification of the numbers added in draft v1.35

Written on December 31, 2026, 09:13 Pakistan time, before the program `code/versions_over_half.py` was written or run. All of it is exploratory and only reads sales that the paper already has again; the one exception is the discount of Equation 5 with
decisions a month before the sale, whose sales were computed for draft v1.32 but not stored. The registered tests are not touched, no price is downloaded, no model is fitted. Definitions that are not repeated here are those of
`docs/analysis_spec_v1.33.md` and `docs/analysis_spec_v1.34.md`.

## 1. Why

Two reviews of draft v1.34 arrived on December 31, 2026, at 09:00. The first says that the best supported result of the exploratory part, sales in parts by the size of the risk (**N**) against half at harvest (**H**), is almost hidden in the text, and that
the simpler versions of the advice differ from it mainly in one harvest, that of 2008. It asks that every version in the text is compared with the same rival, H, at both times of decision. The second asks for the direct difference between one sale by the size of
the risk (**O**) and the whole distribution in parts (**D**), with our own intervals, because similar gains over the same baseline do not show that two strategies are equally good.

**What was known when this was written.** The numbers of both reviews (United States, gamma 4; first review in points of scaled utility unless noted, second in sure amounts). Lead over H, month of the sale and a month earlier: N +0.39 and +0.27 (sure amounts, in
the paper), D +0.34 and +0.27, O +0.41 and +0.19, past errors in parts +0.36 and +0.07, the discount +0.25 (-0.28 to +0.69) and -0.06 (-1.04 to +0.51), a usual size of the same state and month +0.26 and -0.01. Without 2008: +0.34 to +0.43, and +0.21 to +0.29 a month
earlier. In 2008 alone: N +1.4 and +0.9, D +0.1 and +0.4, O -0.6 and -3.5, past errors -2.3 and -5.7, the discount -6.9 and -12.2, the usual size -6.8 and -12.5. The size of the forecast in 2008 was 1.5 times the usual one; in the nine other harvests with the most
unusual risk today's size led the usual one by +0.2 and +0.3. D minus O -0.07 (-0.22 to +0.08); the shape with one sale -0.10 (-0.19 to -0.01), with sales in parts -0.05 (-0.13 to +0.03), the difference between the two +0.05 (-0.03 to +0.14).

## 2. Every version against half at harvest

Versions: **N** the size of the risk from the forecast, sales in parts; **D** the whole recalibrated distribution, sales in parts; **O** the size from the forecast, one sale; **Z** the size of the errors of the last 36 months, sales in parts; **S** the discount of
Equation 5 with the variance of these errors, one sale; **Y** the usual size, sales in parts (mean variance of all earlier harvests of the crop). Each minus **H**, for gamma 1 to 5, both times of decision and both countries: the difference of the sure amounts with the
interval of the paper, the harvests ahead and behind, the range when one harvest is left out, one test over the five values of gamma.

For the United States also without the harvest of 2008, and the contribution of the harvest of 2008 on its own (c + c^gamma (U - mean U) for each farmer, as in the intervals). One harvest has no interval.

## 3. What was special about 2008

The standard deviation of the recalibrated distribution at harvest, four months ahead, divided by the usual size of farmer Y (averages over the states, then the crops), for every harvest; the lead of N over Y in the nine other harvests with the highest ratio among the ten; the
average price of U.S. winter wheat in the harvest month of 2008 and the eight months after it.

## 4. One sale by the size of the risk against the whole distribution

O minus D, for gamma 1 to 5, both times of decision and both countries, with the interval of the paper, and without 2008. For gamma 4 also the difference between the value of the shape with sales in parts (D minus N) and with one sale (the recalibrated distribution in one
sale, D1, minus O).

## 5. What changes in the paper

The text leads with N against H in both countries. A simpler version is mentioned only with its lead over H at both times of decision. No sentence says that one sale keeps the whole gain: the paper says that the estimated gains are similar and gives the direct difference. The list
of analyses is closed with this file: until the submission only the second registered U.S. test is added. New ideas go into a list for a revision.

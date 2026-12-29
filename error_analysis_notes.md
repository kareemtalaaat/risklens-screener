# Segment error analysis

Exploratory. Computed on **out-of-fold training predictions** (21,600 accounts),
never on the test set, at the cost-optimal threshold of 0.17. Every rate carries
a bootstrap 95% interval (2,000 resamples, seed 42) inside its own denominator:
recall among actual defaulters, precision among accounts reviewed. Segments
under 100 accounts are flagged.

| Segment | n | Default rate | Error rate | Recall (95% CI) | Precision (95% CI) | Flag |
| --- | --- | --- | --- | --- | --- | --- |
| EDUCATION 3 (high school) | 3,530 | 0.249 | 0.340 | 0.768 (0.740-0.795) | 0.404 (0.381-0.427) | |
| EDUCATION 2 (university) | 10,103 | 0.238 | 0.314 | 0.734 (0.715-0.752) | 0.410 (0.396-0.425) | |
| EDUCATION 1 (graduate) | 7,618 | 0.193 | 0.284 | 0.717 (0.694-0.739) | 0.376 (0.359-0.394) | |
| EDUCATION 5 (unknown) | 211 | 0.066 | 0.280 | 0.500 (0.286-0.786) | 0.119 (0.034-0.203) | |
| EDUCATION 4 (others) | 97 | 0.052 | 0.216 | 0.400 (0.000-0.800) | 0.100 (0.000-0.250) | small |
| EDUCATION 6 (unknown) | 41 | 0.146 | 0.439 | 0.167 (0.000-0.500) | 0.071 (0.000-0.214) | small |
| age band: 50+ | 1,938 | 0.251 | 0.330 | 0.764 (0.725-0.801) | 0.415 (0.384-0.448) | |
| age band: under 30 | 6,944 | 0.230 | 0.322 | 0.760 (0.740-0.780) | 0.396 (0.378-0.413) | |
| age band: 40-49 | 4,585 | 0.226 | 0.300 | 0.717 (0.689-0.744) | 0.407 (0.386-0.429) | |
| age band: 30-39 | 8,133 | 0.204 | 0.293 | 0.709 (0.687-0.731) | 0.382 (0.365-0.400) | |
| PAY_0: 1-2 months late | 4,633 | 0.491 | 0.461 | 0.985 (0.979-0.989) | 0.516 (0.500-0.530) | |
| PAY_0: 0 (undefined: not a delay) | 10,573 | 0.129 | 0.233 | 0.377 (0.351-0.403) | 0.240 (0.222-0.259) | |
| PAY_0: -1 paid in full (with -2 undefined) | 6,080 | 0.151 | 0.319 | 0.573 (0.541-0.605) | 0.254 (0.235-0.273) | |

## The finding that matters

**The misses are concentrated in the band the dataset does not define.** Code 0
is 10,573 accounts, the largest single band, and recall inside it is **0.377**
against **0.985** where there is a one-to-two month delay. The intervals do not
overlap. The earlier version of this note called the 6,080 paid-in-full accounts
the no-delay group, which was wrong twice: code 0 is also undefined and is a
separate, larger band, and the paid-in-full band's recall is 0.573, not 0.377.
The band that sets the overall miss rate is code 0.
The mechanism is visible in the threshold: an account that has not been late rarely
reaches a probability of 0.17 even when it defaults, so the screen does not see
it.

This matters for the lender because it is the segment where a screen is most
useful: a customer with a two-month delay is obvious to a human reviewer, while a
customer with a clean repayment record who is about to default is exactly what a
model is supposed to catch. **Reported as exploratory; the cause is not
established by this data.**

## Education and age

Education groups differ in default rate (0.052 to 0.249) and the model's recall
follows the group sizes: the two large groups are caught at 0.717 to 0.768, the
small "others" and "unknown" groups at 0.167 to 0.500 with intervals wide enough
to include almost anything. The two small groups carry the flag and should not be
read as findings.

Age bands are close to each other on recall (0.709 to 0.764) with overlapping
intervals, so no age finding is claimed here. The fairness section of the model
selection report is where the selection-rate gap is reported, and it is a
different question from recall.

## What is not claimed

- No cause is inferred for code 0's misses.
- The small education groups (41 and 97 accounts) are flagged and are not findings.
- This is out-of-fold training data. The test set was used once, for the numbers in `outputs/test_metrics.json`.

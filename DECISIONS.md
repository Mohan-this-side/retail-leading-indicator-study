# Decisions and validation

This file records the choices that shaped the analysis and, more importantly, the
validation gates that caught real bugs before they reached the conclusion. The headline
result (retail does not beat the baseline) is only trustworthy because several plausible
intermediate results turned out to be wrong, and the checks below are what surfaced that.

## Design decisions

### 1. Re-pull point-in-time data instead of using revised CSVs

The convenient retail CSV from FRED contains the *latest revised* values of every month.
Using it to evaluate a "leading indicator" is look-ahead bias: a forecaster in 2016 never
saw the 2016 numbers as they read today. I re-pulled RSXFS from ALFRED with full vintage
history and kept the **first publicly released** value per month, along with the date it
became available. Walmart revenue was re-pulled from SEC EDGAR to get the actual **filing
dates**, so revenue is only "known" on the day the 10-Q or 10-K was filed, not on the
period-end date.

First-release is a deliberate simplification of true point-in-time (the strictly correct
proxy is the latest vintage available as of each knowledge date). First-release is more
conservative, so it biases the test against finding signal, which is the safe direction for
a study whose conclusion is negative.

### 2. Day-weighted overlap, not resample

Walmart reports on a 52/53-week fiscal calendar, so a fiscal quarter does not equal a
calendar quarter and some fiscal years have 53 weeks. Aggregating monthly retail with a
naive `resample` would silently misalign quarters, especially Q4 in 53-week years. Instead
each monthly retail value is allocated to fiscal quarters by the number of days the month
overlaps the quarter window. `build_panel.py` ships with in-script tests, including a
hand-computed control quarter, a no-look-ahead check, and a revision-magnitude sanity check.

### 3. Baselines before models

Nothing is reported without first beating a baseline. Three are computed (naive,
seasonal-naive, seasonal-naive-with-drift), and the hardest (`yoy_drift`, at 1.71% MAPE)
is the floor every model must clear. A model that "explains 99% of variance" is meaningless
if a one-line seasonal rule already does that.

### 4. Forecast-accuracy claims rest on Diebold-Mariano, not nominal MAPE

A 0.1-point MAPE difference on 44 observations is well within noise. Every model-vs-baseline
claim is tested with the Diebold-Mariano statistic (Harvey-Leybourne-Newbold small-sample
correction), on both squared-error and absolute-error loss. A nominal MAPE edge that does
not survive DM is reported as a non-result.

## Validation gates that caught real bugs

These are ordered by how badly each would have damaged the conclusion if it had slipped through.

### Bug 1: spurious regression would have inverted the conclusion

The first SARIMAX was built on log-levels with zero differencing, order `(0,0,1)(1,0,0,4)`.
It produced an exogenous retail coefficient of **+1.82 with p < 0.0001 in all 44 walk-forward
folds**, standard deviation 0.007. That looks like an overwhelmingly significant positive
relationship and is exactly the kind of clean number it is tempting to lean into.

It is Granger-Newbold spurious regression. Both series are I(1) (ADF and KPSS agree). The
tell is that the coefficient is *too* stable: a genuine estimate refit on 44 expanding
windows does not hold to within sigma = 0.007. The Engle-Granger cointegration test on the
log-levels returned **p = 0.57**, so no-cointegration cannot be rejected and a level
regression is not licensed. Re-running with differencing (d >= 1, D >= 1) collapsed the
coefficient to **+0.19 +/- 0.23** with 22 positive and 22 negative folds: noise centered
near zero. An in-script sanity test now asserts that the post-differencing coefficient
standard deviation exceeds 0.05, so a silent reversion to the spurious specification fails
loudly.

### Bug 2: a 420-day filing lag, a silent look-ahead leak

The first EDGAR pull used the date the explicit XBRL Q4 tag appeared as the knowledge date
for Q4 rows. For FY2012 Q4 this produced a **420-day** lag, because the explicit Q4 tag was
not applied until the FY2013 10-K, even though Q4 was derivable from the FY2012 10-K filed a
year earlier. A 420-day lag is implausible on its face. The fix uses
`min(explicit_Q4_filed, FY_filed)`, since Q4 becomes knowable the moment the 10-K reveals
the FY total. The maximum Q4 lag dropped to 60 days, the SEC 10-K deadline for large
accelerated filers, which is the natural sanity ceiling that should have been set up front.

### Bug 3: a false-positive verdict on grocery

The grocery sub-sector check originally gated its verdict on "nominal MAPE < `yoy_drift`",
which is too lenient. It printed "SIGNAL DETECTED" on a 0.06-point edge (grocery 1.65% vs
baseline 1.71%) that the DM test showed was indistinguishable from noise (p = 0.36 on
squared loss, p = 0.50 on absolute loss). The verdict was retracted, and the lesson is that
a defensible verdict requires statistical significance against the proper apples-to-apples
baseline (`sarima_diff`), not a nominal edge over the floor. The episode is also a reminder
that automated retractions need verification too, not just automated detections.

## How outputs were verified

- **Hand-computed controls.** A spot fiscal quarter's day-weighted retail aggregate matches
  the sum of its constituent monthly RSXFS values to within 1%.
- **Reconciliation gates.** Every freshly-pulled value is reconciled against the committed
  reference CSVs (retail to 0.000%, revenue row-for-row) and the pipeline fails loudly on a
  mismatch beyond 0.01%.
- **Formal tests where intuition fails.** Engle-Granger for cointegration, Diebold-Mariano
  for forecast accuracy, ADF and KPSS for stationarity.
- **Sign-stability across folds.** A coefficient whose mean is positive but whose sign flips
  fold to fold is treated as noise, which is what killed the spurious +1.82.

## A note on AI-assisted workflow

I built this with heavy use of an AI coding assistant, which was genuinely good at the
mechanical work: the point-in-time join, the day-weighted aggregation, and the first drafts
of each model. It was also confidently wrong in ways that mattered, most notably presenting
the spurious +1.82 as a clean finding and emitting the grocery false positive. The value was
not in trusting it, but in pairing it with the validation gates above so that wrong
intermediate results were caught by tests and formal statistics rather than by faith.

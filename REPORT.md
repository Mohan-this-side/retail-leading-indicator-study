# Retail Sales as a Leading Indicator for Walmart Revenue

**Question:** Is the monthly retail-sales series from FRED (RSXFS) a useful leading indicator of Walmart's quarterly revenue, and does it beat a naive baseline?

## Bottom line

No. FRED retail sales do not predict Walmart's quarterly revenue better than a naive baseline. Walk-forward MAPE is 1.71% for the baseline versus 1.59% for the best retail-augmented model, a gap not statistically distinguishable from zero (Diebold-Mariano p = 0.18).

## What I did

I tested whether RSXFS predicts Walmart revenue better than a naive baseline, evaluated walk-forward across 44 quarters from FY2015 Q4 through FY2026 Q4. Each forecast respects point-in-time discipline: retail values are first-release vintages from ALFRED, revenue knowledge dates are actual 10-Q/10-K filing dates from SEC EDGAR, and FRED months are aggregated into Walmart's fiscal quarters by day-weighted overlap. The baseline is seasonal-naive-with-drift (last year's same quarter grown by the most recent year-over-year rate), the hardest of three baselines I tested. I compared several model specifications against it (OLS on YoY, level and differenced SARIMAX, lagged retail, and sub-sector aggregates) and judged every comparison with the Diebold-Mariano test rather than a nominal MAPE gap.

## What I found

The `yoy_drift` baseline gets **1.71% MAPE overall, 0.97% pre-COVID, 2.35% post-COVID**.

- **No retail-augmented specification beats this baseline** at conventional significance. Diebold-Mariano p >= 0.18 in every comparison, across both squared-error and absolute-error loss.
- **The non-obvious finding:** in the calm pre-COVID regime, adding retail to a properly-specified univariate model *significantly hurts* the forecast (DM p = 0.006 on absolute loss). Retail is not merely unhelpful in calm regimes, it is actively harmful in exactly the regime where a real predictive relationship would be most easily detectable.
- **Robust across aggregates.** Contemporaneous OLS betas fall within +/- 0.005 across all four alternatives tested (ex-motor-vehicles, general merchandise, nonstore, grocery). Grocery, Walmart's largest segment (NAICS 4451), is the most precisely zero: beta = -0.001, R-squared = 0.0001.
- **A trap worth understanding.** The first SARIMAX on log-levels with retail as exog produced a coefficient of +1.82 with p < 0.0001 in every one of 44 folds, which looks definitively positive. It is Granger-Newbold spurious regression: both series are I(1), and the Engle-Granger cointegration test gives p = 0.57 (not cointegrated). Differencing eliminates the significance entirely.

## What worries me

1. **Q4 filing-date convention.** Q4 knowledge dates use `min(explicit_filed, FY_filed)`, since Q4 becomes knowable when the 10-K reveals the FY total. Defensible, but a strict XBRL-as-published convention would shift dates for some Q4 rows.
2. **Point-in-time proxy.** I use first-release retail as the knowledge-date proxy; the strictly correct lookup is the latest vintage available at each forecast time. The proxy is more conservative and biases against finding signal.
3. **Sample size.** 44 walk-forward quarters is small for the breadth of specifications tested. Multiple-comparison risk works against a false positive, but power to detect a small real gain is limited.
4. **Revenue scope.** Walmart consolidated revenue includes ~17% international, FX-sensitive against a US-only retail aggregate. Walmart US plus Sam's Club segment revenue would be a cleaner comparison.
5. **Quarterly aggregation.** A MIDAS or month-level framework could surface within-quarter dynamics this test cannot see.

## What would change my mind

- **Abandon:** across the next 8 quarterly forecasts (FY2027 Q1 to FY2028 Q4), if an RSXFS-augmented SARIMAX fails to beat the univariate `sarima_diff` in at least 5 of 8 quarters on absolute-error loss, monthly RSXFS is confirmed unusable.
- **Reconsider:** a walk-forward test using Walmart US segment revenue with foot-traffic or card-panel data (not FRED aggregates) at weekly cadence is the cleanest path to a signal quarterly RSXFS cannot surface. A MAPE improvement of >= 50 bps with DM p < 0.10 versus `sarima_diff` would flip the conclusion for alt-data; FRED monthly aggregates would still be unusable.

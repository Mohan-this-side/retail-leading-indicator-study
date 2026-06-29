# Retail Sales as a Leading Indicator for Walmart Revenue

**Does the monthly retail-sales series from FRED predict Walmart's quarterly revenue better than a naive baseline?**

This is a self-contained study of a question I find genuinely interesting: alt-data and macro series are constantly pitched as "leading indicators" for company revenue, but the claim is rarely tested with the discipline it deserves. Here I take one concrete, public-data version of that claim (FRED's monthly retail-sales series, RSXFS, as a predictor of Walmart's quarterly revenue) and stress-test it end-to-end with point-in-time data, a real out-of-sample protocol, and formal significance testing.

**Headline result:** No. Across 44 walk-forward quarters, RSXFS does not beat a naive seasonal baseline at any conventional level of significance, and in the calm pre-COVID regime adding retail actively *hurts* the forecast. The data is public (FRED/ALFRED and SEC EDGAR); the notebook runs end-to-end.

---

## TL;DR

- **Baseline to beat:** a seasonal-naive-with-drift forecast ("last year's same quarter, grown by the most recent year-over-year rate") gets **1.71% MAPE** overall on walk-forward out-of-sample quarters.
- **Best retail-augmented model:** **1.59% MAPE**. The gap is **not statistically distinguishable from zero** (Diebold-Mariano p = 0.18).
- **The non-obvious finding:** pre-COVID, adding retail to a properly-specified univariate model *significantly degrades* it (DM p = 0.006 on absolute loss). Retail is not just unhelpful in calm regimes, it is harmful in exactly the regime where a real signal would be easiest to detect.
- **A trap I caught:** the first SARIMAX (on log-levels, no differencing) produced a coefficient of **+1.82 with p < 0.0001 in all 44 folds**, which looks definitively positive. It is textbook Granger-Newbold spurious regression. The Engle-Granger cointegration test gives p = 0.57 (not cointegrated); differencing collapses the coefficient to +0.19 +/- 0.23 with the sign flipping fold to fold.

---

## The question

I framed it the way a careful analyst should: not "does X correlate with Y" but **"does X beat a baseline that already exploits everything cheap and obvious about Y, out of sample, using only information that was actually available at forecast time?"**

The naive way to approach this would be: resample monthly retail to quarterly, compute year-over-year change on both series, run OLS, and report R-squared. That approach has four well-known failure modes, and the whole design of this study is a direct response to each:

| Pitfall in the naive approach | What this study does instead |
| --- | --- |
| **No baseline.** An R-squared of 0.7 means nothing if a seasonal-naive forecast already gets there. | Three explicit baselines (naive, seasonal-naive, seasonal-naive-with-drift); the hardest one is the floor every model must beat. |
| **In-sample evaluation.** Fitting on all history and reporting fit measures the past, not prediction. | Expanding-window walk-forward, one step ahead, 44 out-of-sample quarters. |
| **Look-ahead bias.** Walmart's Q3 revenue is reported in mid-Q4; retail values get revised for months. | Point-in-time everything: first-release retail vintages from ALFRED, real SEC filing dates from EDGAR, retail aggregated only up to the filing date. |
| **No story for "why."** Even a real signal needs a mechanism and a stability check. | Stationarity and cointegration diagnostics, sub-sector decomposition, and an explicit pre/post-COVID regime split. |

---

## Data

All public. The notebook pulls it live, then reconciles against committed reference CSVs so the result is reproducible even if an upstream vintage shifts.

| Source | Series | Cadence | Notes |
| --- | --- | --- | --- |
| FRED / ALFRED | RSXFS (retail and food services sales) | Monthly | Pulled with full vintage history; I keep the **first publicly released** value per month and the date it became available, so the forecast only ever sees real-time data. |
| SEC EDGAR (XBRL) | Walmart quarterly revenue | Quarterly | Pulled with real **filing dates**. Handles the ASC 606 concept switch and derives Q4 from the annual 10-K (details below). |
| FRED | Sub-sector retail: ex-motor-vehicles, general merchandise, nonstore, grocery (NAICS 4451) | Monthly | Robustness checks against Walmart-aligned aggregates. |
| Derived | `analysis_panel.csv` | Per fiscal quarter | One tidy row per Walmart fiscal quarter, with revenue plus the day-weighted retail aggregate for that exact quarter window. |

Two SEC-specific details that are easy to get wrong and that the pipeline handles explicitly:

1. **ASC 606 concept switch.** Walmart files revenue under `us-gaap:Revenues` through fiscal 2018 and under `us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax` from fiscal 2019 onward. Querying only one concept leaves an ~8-year hole; both are pulled and concatenated.
2. **Q4 is derived, not filed.** XBRL gives Q1, Q2, Q3 and the annual FY total, but no standalone Q4 fact. Q4 = FY - (Q1 + Q2 + Q3) on matching fiscal-year boundaries, and its knowledge date is the moment the 10-K reveals the FY total.

Walmart also reports on a 52/53-week fiscal calendar, so fiscal quarters do not line up with calendar quarters. Monthly retail is mapped into each fiscal quarter by **day-weighted overlap**, not a naive `resample`, so the alignment is correct even in 53-week years.

---

## Method

- **Target:** Walmart consolidated quarterly revenue (log scale).
- **Protocol:** expanding-window walk-forward, one-step-ahead, starting once 5 years of history are available. 44 scored quarters from FY2015 Q4 through FY2026 Q4. Partial-coverage quarters are kept in training but excluded from scoring.
- **Baselines:** `naive` (last value), `snaive` (same quarter last year), `yoy_drift` (same quarter last year grown by the latest YoY rate). `yoy_drift` is the hardest and becomes the floor.
- **Models:** contemporaneous OLS on YoY growth (HAC standard errors); SARIMA vs SARIMAX with log-retail as an exogenous regressor, in both a (wrong) level specification and a (correct) differenced specification; lagged-retail variants (lag 1 and lag 2 quarters, since the claim is that retail *leads*); and the same against each sub-sector aggregate.
- **Significance:** Diebold-Mariano with the Harvey-Leybourne-Newbold small-sample correction, on both squared-error and absolute-error loss. Forecast-accuracy claims rest on DM, not on a nominal MAPE gap.

---

## Results

### Figure 1: the two series share cycles but break in 2020

![Walmart revenue YoY vs FRED RSXFS YoY, 2011-2026](figures/fig1_walmart_vs_rsxfs_yoy.png)

The two series share broad quarterly cycles through the 2010s but decouple sharply in 2020. Any honest error metric has to be reported pre- and post-COVID separately, or the regime break contaminates the headline.

### Figure 2: the spurious-regression signature

![Exog coefficient by fold: level SARIMAX vs differenced SARIMAX](figures/fig2_spurious_regression.png)

A perfectly stable, deceptively clean +1.82 (left, naive level SARIMAX) collapses into sign-flipping noise (right, differenced SARIMAX using grocery, Walmart's most relevant retail measure). That flat positive line on the left is the visual signature of a spurious regression on two non-stationary series, not evidence of a real relationship.

### Figure 3: no model meaningfully beats the baseline

![Walk-forward MAPE by model and regime](figures/fig3_mape_by_model.png)

Within each regime, every retail-augmented model clusters at the same height as the `yoy_drift` baseline (red). No retail variant separates from the baseline in any regime.

### The numbers

Walk-forward MAPE (%), out-of-sample, by regime:

| Model | Overall | Pre-COVID | Post-COVID |
| --- | --- | --- | --- |
| `yoy_drift` (baseline) | **1.71** | **0.97** | **2.35** |
| `sarima_diff` (univariate) | 1.63 | 1.03 | 2.16 |
| `sarimax_diff` (+ retail) | 1.59 | 1.09 | 2.02 |
| `sarimax_lag1` | 1.71 | 1.12 | 2.28 |
| `sarimax_lag2` | 1.66 | 1.03 | 2.26 |
| `sarimax_grocery` | 1.65 | 1.08 | 2.20 |

Diebold-Mariano (HLN-corrected) significance tests:

| Comparison | Regime | Loss | p-value | Reading |
| --- | --- | --- | --- | --- |
| `sarimax_diff` vs `yoy_drift` | Overall | abs | 0.19 | retail does not beat the baseline |
| `sarimax_diff` vs `sarima_diff` | Pre-COVID | abs | **0.006** | adding retail significantly *hurts* |
| Contemporaneous OLS beta | Full | - | 0.36 | beta = -0.004, R-squared = 0.002 |
| Grocery (NAICS 4451) OLS beta | Full | - | 0.86 | beta = -0.001, R-squared = 0.0001 |

The grocery result is the cleanest tell: grocery is Walmart's largest segment, so if any retail aggregate were going to carry signal it would be this one, and it is the most precisely-zero of all of them.

---

## The catch worth reading (spurious regression)

The first SARIMAX I built used log-levels with zero differencing. It reported an exogenous retail coefficient of **+1.82 with p < 0.0001 in every one of the 44 walk-forward folds** (standard deviation across folds of 0.007). Taken at face value, that is an overwhelmingly significant positive relationship and would have inverted the conclusion of this study.

It is wrong, and it is wrong in a specific, classic way. Both `log(Walmart revenue)` and `log(retail)` are I(1) (ADF and KPSS agree). Regressing one trending series on another produces inflated, hyper-confident coefficients even when there is no relationship: Granger and Newbold's spurious regression. The diagnostic tells:

- The coefficient is *too* stable (sigma = 0.007 across 44 independent refits is not how a real estimate behaves).
- The Engle-Granger cointegration test on the log-levels gives **p = 0.57**: I cannot reject no-cointegration, so a level regression is not licensed.
- Differencing to stationary inputs collapses the coefficient to **+0.19 +/- 0.23**, with 22 positive and 22 negative folds. That is noise centered near zero, which is the real signal-to-noise ratio.

This is the single most important reason the study does not rest on a nominal MAPE comparison. See [DECISIONS.md](DECISIONS.md) for the full validation story, including two other bugs the validation gates caught.

---

## What would change the conclusion

I tried to state this as a falsifiable claim rather than a vibe.

- **Abandon for good:** across the next 8 quarterly forecasts (FY2027 Q1 - FY2028 Q4), if an RSXFS-augmented SARIMAX fails to beat the univariate `sarima_diff` in at least 5 of 8 quarters on absolute-error loss, monthly RSXFS is confirmed unusable for this target.
- **Reconsider:** a walk-forward test using Walmart US segment revenue plus foot-traffic or card-panel data (not FRED aggregates) at weekly cadence is the cleanest path to surfacing a signal that quarterly RSXFS cannot. A MAPE improvement of >= 50 bps with DM p < 0.10 vs `sarima_diff` would flip the conclusion for alt-data; FRED monthly aggregates would still be unusable.

---

## Caveats

1. **Q4 filing-date convention.** Q4 knowledge dates use `min(explicit_filed, FY_filed)`, because Q4 becomes knowable the moment the 10-K reveals the FY total. Defensible, but a strict XBRL-as-published convention would shift dates for some Q4 rows.
2. **Point-in-time proxy.** I use first-release retail values as the knowledge-date proxy. The strictly correct lookup uses the latest vintage available at each forecast time. The proxy is more conservative, biasing the test against finding signal.
3. **Sample size.** 44 walk-forward quarters is small for the number of specifications tested. Multiple-comparison risk works *against* finding a false positive, but power to detect a small real improvement is limited.
4. **Revenue scope.** Walmart consolidated revenue includes ~17% international, which is FX-sensitive against a US-only retail aggregate. Walmart US plus Sam's Club segment revenue would be a cleaner comparison.
5. **Quarterly aggregation.** A MIDAS or month-level framework could surface within-quarter dynamics a quarterly model cannot see.

---

## Repository layout

```
retail-leading-indicator-study/
  analysis.ipynb     # the full, self-contained analysis (runs end-to-end)
  audit.ipynb        # initial data-quality audit of the two raw series
  DECISIONS.md       # methodology and the validation gates that caught real bugs
  REPORT.md          # one-page summary for a non-technical reader
  memo.pdf           # the same summary, formatted
  scripts/           # the modular pipeline, also folded into analysis.ipynb
    data_pull.py     #   ALFRED + EDGAR point-in-time pull
    build_panel.py   #   day-weighted fiscal-quarter panel, with in-script tests
    baselines.py     #   naive / seasonal-naive / yoy-drift, walk-forward
    models.py        #   OLS, SARIMA, SARIMAX
    robustness.py    #   differenced + lagged specs, stationarity, cointegration
    grocery_check.py #   NAICS 4451 sub-sector check
  data/              # committed CSVs (raw reference + derived panel + predictions)
  figures/           # the three figures embedded above
  requirements.txt
```

## Reproducing

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# SEC EDGAR requires a contact email in the User-Agent; FRED needs a free API key.
export SEC_USER_AGENT="Your Name your.email@example.com"
export FRED_API_KEY="your_fred_api_key"

# Run the whole analysis top to bottom:
.venv/bin/jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

The notebook reconciles every freshly-pulled value against the committed reference CSVs and fails loudly on a mismatch, so a silent data drift cannot pass unnoticed. The committed outputs were produced with the pinned versions in `requirements.txt`.

## License

[MIT](LICENSE).

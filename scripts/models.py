"""models.py - OLS, SARIMA, SARIMAX vs the yoy_drift floor.

Walk-forward, expanding window, one-step-ahead. Same eval rows as
baselines.py: 44 non-partial-coverage rows from FY2015 Q4 → FY2026 Q4.

Models:
  1. OLS:     wmt_yoy = a + b * retail_initial_yoy   (HAC SE, maxlags=4)
              Prediction converts back to level: y_hat[t] = y[t-4]*(1+yoy_hat).
  2. SARIMA:  univariate on log walmart revenue. Order picked by AIC on the
              first training fold only (rows 0..19), then frozen.
  3. SARIMAX: same order, with log(retail_sum_initial) as exog. PIT-locked.

Then Diebold-Mariano (HLN-corrected) comparing SARIMAX to yoy_drift, and a
summary of the SARIMAX exog coefficient across folds.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy import stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

START = 20  # 5 years of training history before first eval


# ============================================================
# Load
# ============================================================

def load():
    panel = (pd.read_csv(DATA_DIR / "analysis_panel.csv",
                         parse_dates=["q_end", "q_start", "walmart_filed"])
               .sort_values("q_end").reset_index(drop=True))
    baselines = pd.read_csv(DATA_DIR / "baseline_predictions.csv",
                            parse_dates=["q_end"])
    return panel, baselines


# ============================================================
# 1. OLS - Walmart YoY ~ retail-initial YoY
# ============================================================

def ols_in_sample(panel):
    p = panel.copy()
    p["wmt_yoy"] = p["walmart_value"].pct_change(4)
    p["ret_yoy"] = p["retail_sum_initial"].pct_change(4)
    lag4_partial = p["partial_coverage"].shift(4).fillna(False)
    valid = (p["wmt_yoy"].notna() & p["ret_yoy"].notna()
             & ~p["partial_coverage"] & ~lag4_partial)
    pv = p[valid].copy()
    X = sm.add_constant(pv["ret_yoy"])
    res = sm.OLS(pv["wmt_yoy"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return res, pv


def ols_walk_forward(panel):
    p = panel.copy()
    p["wmt_yoy"] = p["walmart_value"].pct_change(4)
    p["ret_yoy"] = p["retail_sum_initial"].pct_change(4)
    lag4_partial = p["partial_coverage"].shift(4).fillna(False)
    valid = (p["wmt_yoy"].notna() & p["ret_yoy"].notna()
             & ~p["partial_coverage"] & ~lag4_partial)

    rows = []
    for t in range(START, len(p)):
        if p.loc[t, "partial_coverage"]:
            continue
        train = p[valid & (p.index < t)]
        if len(train) < 5:
            continue  # not enough valid rows
        ols = sm.OLS(train["wmt_yoy"],
                     sm.add_constant(train["ret_yoy"])).fit()
        x_t = float(p.loc[t, "ret_yoy"])
        yoy_hat = float(ols.params["const"]
                        + ols.params["ret_yoy"] * x_t)
        y_hat = float(p.loc[t - 4, "walmart_value"]) * (1.0 + yoy_hat)
        rows.append({
            "q_end": p.loc[t, "q_end"],
            "y_true": float(p.loc[t, "walmart_value"]),
            "ols_yoy": y_hat,
        })
    return pd.DataFrame(rows)


# ============================================================
# 2. SARIMA / SARIMAX
# ============================================================

def fit_sarimax(y_train, exog_train=None, order=(0,0,0), sorder=(0,0,0,4)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SARIMAX(y_train, exog=exog_train, order=order,
                    seasonal_order=sorder,
                    enforce_stationarity=False,
                    enforce_invertibility=False)
        return m.fit(disp=False)


def select_sarima_order(y_train):
    """Grid search SARIMA(p,d,q)(P,D,Q,4) on initial training fold by AIC."""
    results = []
    for p_ in (0, 1):
        for d_ in (0, 1):
            for q_ in (0, 1):
                for P in (0, 1):
                    for D in (0, 1):
                        for Q in (0, 1):
                            order = (p_, d_, q_)
                            sorder = (P, D, Q, 4)
                            try:
                                res = fit_sarimax(y_train, None, order, sorder)
                                aic = float(res.aic)
                                if np.isfinite(aic):
                                    results.append((aic, order, sorder))
                            except Exception:
                                pass
    results.sort(key=lambda r: r[0])
    return results  # sorted ascending by AIC


def walk_forward_sarima(panel, order, sorder, use_exog):
    p = panel.copy()
    # Work in log space - multiplicative seasonality + positive series.
    y_log = np.log(p["walmart_value"].to_numpy())
    exog_log = np.log(p["retail_sum_initial"].to_numpy()).reshape(-1, 1) \
        if use_exog else None

    rows = []
    for t in range(START, len(p)):
        if p.loc[t, "partial_coverage"]:
            continue
        y_tr = y_log[:t]
        ex_tr = exog_log[:t] if use_exog else None
        ex_t = exog_log[t:t+1] if use_exog else None
        try:
            res = fit_sarimax(y_tr, ex_tr, order, sorder)
            fc = res.forecast(steps=1, exog=ex_t)
            fc_val = float(fc.iloc[0] if hasattr(fc, "iloc") else fc[0])
            y_hat = float(np.exp(fc_val))
        except Exception as e:
            y_hat = np.nan
            res = None

        row = {
            "q_end": p.loc[t, "q_end"],
            "y_true": float(p.loc[t, "walmart_value"]),
            "y_hat": y_hat,
        }
        if use_exog and res is not None:
            # `res.params` may be a numpy array (not a Series) depending on
            # how exog was passed; use `param_names` to locate "x1".
            try:
                idx = list(res.param_names).index("x1")
                row["exog_coef"] = float(np.asarray(res.params)[idx])
                row["exog_pvalue"] = float(np.asarray(res.pvalues)[idx])
            except (ValueError, IndexError):
                row["exog_coef"] = np.nan
                row["exog_pvalue"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# Metrics + DM-HLN
# ============================================================

def metrics(y_true, y_hat, mase_scale):
    err = y_true - y_hat
    return {
        "MAE_B":    float(np.mean(np.abs(err)) / 1e9),
        "RMSE_B":   float(np.sqrt(np.mean(err ** 2)) / 1e9),
        "MAPE_pct": float(np.mean(np.abs(err / y_true)) * 100),
        "MASE":     float(np.mean(np.abs(err)) / mase_scale),
    }


def dm_hln(e1, e2, h=1, loss="se"):
    e1, e2 = np.asarray(e1, dtype=float), np.asarray(e2, dtype=float)
    if loss == "se":
        d = e1**2 - e2**2
    else:  # absolute error
        d = np.abs(e1) - np.abs(e2)
    n = len(d)
    d_bar = float(d.mean())
    var_d = float(d.var(ddof=1) / n)
    dm = d_bar / np.sqrt(var_d)
    hln = np.sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
    dm_corrected = hln * dm
    p_val = 2 * (1 - stats.t.cdf(abs(dm_corrected), df=n-1))
    return {"d_bar": d_bar, "DM": dm, "DM_HLN": dm_corrected,
            "p_value": float(p_val), "n": n,
            "favored": "model1" if d_bar < 0 else "model2"}


# ============================================================
# Main
# ============================================================

def main():
    panel, baselines = load()
    y_arr = panel["walmart_value"].to_numpy()
    mase_scale = float(np.mean(np.abs(y_arr[4:START] - y_arr[:START-4])))
    print(f"MASE scale (initial training, seasonal-naive MAE): "
          f"${mase_scale/1e9:.3f}B\n")

    # --- 1. OLS ---
    print("=" * 72)
    print("1. OLS in-sample: wmt_yoy ~ const + ret_yoy_initial (HAC, maxlags=4)")
    print("=" * 72)
    ols_res, ols_data = ols_in_sample(panel)
    print(ols_res.summary().tables[1])
    beta = float(ols_res.params["ret_yoy"])
    beta_se = float(ols_res.bse["ret_yoy"])
    pval = float(ols_res.pvalues["ret_yoy"])
    print(f"\n  N (in-sample, partial rows + lag-4-partial removed) = {len(ols_data)}")
    print(f"  R² (in-sample)        = {ols_res.rsquared:.3f}")
    print(f"  β on retail YoY        = {beta:.3f}  (SE {beta_se:.3f}, p={pval:.4f})")
    print(f"  Plain English: a 1 pp YoY change in same-quarter retail-sales\n"
          f"  is associated with a {beta*100:+.2f} basis-points change in\n"
          f"  Walmart's YoY revenue (β≈{beta:+.4f}, p={pval:.3f}).\n"
          f"  ==> Contemporaneous in-sample relationship is essentially zero.")

    # --- 2. SARIMA order selection ---
    print("\n" + "=" * 72)
    print("2a. SARIMA order selection on first training fold (rows 0..19)")
    print("=" * 72)
    y_init_log = np.log(panel["walmart_value"].to_numpy()[:START])
    results = select_sarima_order(y_init_log)
    print(f"Top 5 by AIC:")
    for r in results[:5]:
        print(f"  AIC={r[0]:7.3f}  order={r[1]}  seasonal={r[2]}")
    _, order, sorder = results[0]
    print(f"\nFrozen order: SARIMA{order} x {sorder}")

    # --- 2b. Walk-forward SARIMA + SARIMAX ---
    print("\n" + "=" * 72)
    print("2b. Walk-forward SARIMA (univariate) + SARIMAX (log retail exog)")
    print("=" * 72)
    sarima = walk_forward_sarima(panel, order, sorder, use_exog=False)
    sarimax = walk_forward_sarima(panel, order, sorder, use_exog=True)
    print(f"  SARIMA  rows: {len(sarima)}  (NaNs: {sarima['y_hat'].isna().sum()})")
    print(f"  SARIMAX rows: {len(sarimax)} (NaNs: {sarimax['y_hat'].isna().sum()})")

    # --- 3. Combined comparison table ---
    ols_wf = ols_walk_forward(panel)
    df = (baselines[["q_end", "y_true", "yoy_drift"]]
          .merge(ols_wf[["q_end", "ols_yoy"]], on="q_end")
          .merge(sarima[["q_end", "y_hat"]].rename(columns={"y_hat": "sarima"}),
                 on="q_end")
          .merge(sarimax[["q_end", "y_hat"]].rename(columns={"y_hat": "sarimax"}),
                 on="q_end"))
    df["era"] = "in_2020"
    df.loc[df["q_end"] < "2020-01-01", "era"] = "pre"
    df.loc[df["q_end"] > "2020-12-31", "era"] = "post"

    def build_table(sub):
        rows = []
        for col in ("yoy_drift", "ols_yoy", "sarima", "sarimax"):
            rows.append({"model": col, **metrics(sub["y_true"].to_numpy(),
                                                  sub[col].to_numpy(),
                                                  mase_scale)})
        return pd.DataFrame(rows).set_index("model")

    print("\n" + "=" * 72)
    print("3. Comparison vs the yoy_drift floor")
    print("=" * 72)
    for label, sub in [("OVERALL", df),
                       ("PRE-COVID (q_end < 2020-01-01)", df[df["era"]=="pre"]),
                       ("POST-COVID (q_end > 2020-12-31)", df[df["era"]=="post"])]:
        print(f"\n{label} (N={len(sub)})")
        print(build_table(sub).round(3).to_string())

    # --- 4. DM-HLN: SARIMAX vs yoy_drift ---
    print("\n" + "=" * 72)
    print("4. Diebold-Mariano (HLN-corrected): SARIMAX vs yoy_drift")
    print("=" * 72)
    e_sx = df["y_true"] - df["sarimax"]
    e_yd = df["y_true"] - df["yoy_drift"]
    for loss in ("se", "ae"):
        r = dm_hln(e_sx, e_yd, h=1, loss=loss)
        favored = "SARIMAX" if r["favored"] == "model1" else "yoy_drift"
        print(f"  loss={loss}: DM_HLN={r['DM_HLN']:+.3f}  p={r['p_value']:.4f}  "
              f"n={r['n']}  d_bar sign favors: {favored}")
    # And same split (post-COVID where it actually matters)
    print("\n  Post-COVID only:")
    sub = df[df["era"] == "post"]
    e_sx = sub["y_true"] - sub["sarimax"]
    e_yd = sub["y_true"] - sub["yoy_drift"]
    for loss in ("se", "ae"):
        r = dm_hln(e_sx, e_yd, h=1, loss=loss)
        favored = "SARIMAX" if r["favored"] == "model1" else "yoy_drift"
        print(f"  loss={loss}: DM_HLN={r['DM_HLN']:+.3f}  p={r['p_value']:.4f}  "
              f"n={r['n']}  d_bar sign favors: {favored}")

    # --- 5. SARIMAX exog coefficient by fold ---
    print("\n" + "=" * 72)
    print("5. SARIMAX exog coefficient by fold (log(retail_sum_initial))")
    print("=" * 72)
    c = sarimax[["q_end", "exog_coef", "exog_pvalue"]].copy()
    n_valid = int(c["exog_coef"].notna().sum())
    print(f"\n  n_folds with valid coef = {n_valid}/{len(c)}")
    print(f"  mean ± std              = {c['exog_coef'].mean():+.4f} "
          f"± {c['exog_coef'].std():.4f}")
    print(f"  min / median / max      = {c['exog_coef'].min():+.4f} / "
          f"{c['exog_coef'].median():+.4f} / {c['exog_coef'].max():+.4f}")
    pos = int((c["exog_coef"] > 0).sum())
    neg = int((c["exog_coef"] < 0).sum())
    print(f"  sign distribution        = {pos} positive, {neg} negative")
    sig = int((c["exog_pvalue"] < 0.05).sum())
    print(f"  folds with p<0.05        = {sig}/{n_valid}")
    print("\n  First 5 folds:")
    print(c.head().to_string(index=False))
    print("\n  Last 5 folds:")
    print(c.tail().to_string(index=False))

    out = DATA_DIR / "model_predictions.csv"
    df.to_csv(out, index=False)
    print(f"\nWrote {out}")

    # Per-fold exog coefficients (used by analysis.ipynb Fig 2).
    coefs_out = DATA_DIR / "coefs_sarimax_level.csv"
    sarimax[["q_end", "exog_coef", "exog_pvalue"]].to_csv(coefs_out, index=False)
    print(f"Wrote {coefs_out}")


if __name__ == "__main__":
    main()

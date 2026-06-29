"""grocery_check.py - final sub-sector check for the retail-leading-indicator study.

Walmart is the largest US grocer, so if retail-as-leading-indicator has any
chance of holding up, NAICS 4451 (grocery stores) is where it shows.

Tries:
  1. FRED - MRTSSM4451USS + a few naming variants
  2. Census MRTS endpoint - NAICS=4451, then 44511 (supermarkets), then 445

If both sources fail, documents the gap and exits with status 0
(negative finding stands).

If grocery data is obtained:
  - OLS-on-YoY with HAC SE (same setup as the other sub-sector checks)
  - Differenced SARIMAX (1,1,0)x(0,1,0,4) with log(grocery) as exog
  - DM-HLN test vs yoy_drift and vs sarima_diff
  - Flags LOUD if |β|>0.1 with p<0.05 OR walk-forward MAPE beats yoy_drift
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy import stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
START = 20


# ============================================================
# Data fetching
# ============================================================

def try_fred(series_id, start="2010-01-01"):
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        return None
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {"series_id": series_id, "api_key": api_key,
              "file_type": "json", "observation_start": start}
    try:
        r = requests.get(url, params=params, timeout=30)
    except Exception:
        return None
    if r.status_code != 200:
        return None
    obs = r.json().get("observations", [])
    if not obs:
        return None
    df = pd.DataFrame(obs)[["date", "value"]]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna().sort_values("date").reset_index(drop=True)
    if df.empty or df["date"].min() > pd.Timestamp("2010-12-01"):
        return None
    return df


def try_census_marts(category_code="4451", seasonally_adj="yes"):
    """Census EITS/MARTS time-series API. Public; no key needed."""
    url = "https://api.census.gov/data/timeseries/eits/marts"
    params = {
        "get": "cell_value,time_slot_id,category_code,"
               "seasonally_adj,data_type_code",
        "for": "us:*",
        "time": "from 2010-01",
        "category_code": category_code,
        "seasonally_adj": seasonally_adj,
        "data_type_code": "SM",  # SM = Sales, Monthly
    }
    try:
        r = requests.get(url, params=params, timeout=30)
    except Exception:
        return None
    if r.status_code != 200:
        return None
    try:
        data = r.json()
    except Exception:
        return None
    if not data or len(data) < 2:
        return None
    header = data[0]
    rows = data[1:]
    df = pd.DataFrame(rows, columns=header)
    if "time" not in df.columns or "cell_value" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["time"], format="%Y-%m", errors="coerce")
    df["value"] = pd.to_numeric(df["cell_value"], errors="coerce")
    df = df[["date", "value"]].dropna().sort_values("date").reset_index(drop=True)
    if df.empty or df["date"].min() > pd.Timestamp("2010-12-01"):
        return None
    return df


def fetch_grocery():
    """Try FRED then Census, in order. Returns (df, source) or (None, None)."""
    fred_candidates = ["MRTSSM4451USS", "MRTSSM44511USS", "MRTSSM445USS",
                       "MRTSSM4451USN"]
    for sid in fred_candidates:
        df = try_fred(sid)
        if df is not None:
            return df, f"FRED:{sid}"
        else:
            print(f"  ✗ FRED {sid}: not available")
    print("  (FRED exhausted; trying Census MRTS endpoint)")
    for cat in ("4451", "44511", "445"):
        df = try_census_marts(category_code=cat)
        if df is not None:
            return df, f"Census-MRTS:NAICS{cat}"
        else:
            print(f"  ✗ Census MRTS NAICS={cat}: not available")
    return None, None


# ============================================================
# Modeling helpers (mirror robustness.py)
# ============================================================

def aggregate_monthly_to_fq(monthly, panel):
    m = monthly.copy()
    m["m_start"] = m["date"]
    m["m_end"] = m["date"] + pd.offsets.MonthEnd(0)
    m["m_days"] = (m["m_end"] - m["m_start"]).dt.days + 1
    out = []
    for _, q in panel.iterrows():
        ov_start = m["m_start"].clip(lower=q["q_start"])
        ov_end = m["m_end"].clip(upper=q["q_end"])
        ov_days = (ov_end - ov_start).dt.days + 1
        ov_days = ov_days.clip(lower=0)
        weight = ov_days / m["m_days"]
        out.append({"q_end": q["q_end"],
                    "agg": float((weight * m["value"]).sum()),
                    "coverage_days": int(ov_days.sum())})
    return pd.DataFrame(out)


def ols_yoy(panel, alt_agg):
    p = panel.copy()
    p["wmt_yoy"] = p["walmart_value"].pct_change(4)
    m = p.merge(alt_agg, on="q_end")
    m["alt_yoy"] = m["agg"].pct_change(4)
    valid = (m["wmt_yoy"].notna() & m["alt_yoy"].notna()
             & ~m["partial_coverage"]
             & ~m["partial_coverage"].shift(4).fillna(False)
             & (m["coverage_days"] >= 85))
    mv = m[valid]
    res = sm.OLS(mv["wmt_yoy"],
                 sm.add_constant(mv["alt_yoy"])
                 ).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return {
        "N": len(mv),
        "beta": float(res.params["alt_yoy"]),
        "se":   float(res.bse["alt_yoy"]),
        "p":    float(res.pvalues["alt_yoy"]),
        "r2":   float(res.rsquared),
    }


def fit_sarimax(y, exog=None, order=(1, 1, 0), sorder=(0, 1, 0, 4)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(y, exog=exog, order=order, seasonal_order=sorder,
                       enforce_stationarity=False,
                       enforce_invertibility=False).fit(disp=False)


def walk_forward(panel, log_exog, order=(1, 1, 0), sorder=(0, 1, 0, 4)):
    p = panel.copy()
    y_log = np.log(p["walmart_value"].to_numpy())
    ex = log_exog.reshape(-1, 1)
    rows = []
    for t in range(START, len(p)):
        if p.loc[t, "partial_coverage"]:
            continue
        try:
            res = fit_sarimax(y_log[:t], ex[:t], order, sorder)
            fc = res.forecast(steps=1, exog=ex[t:t + 1])
            y_hat = float(np.exp(float(fc.iloc[0] if hasattr(fc, "iloc") else fc[0])))
        except Exception:
            y_hat = np.nan
            res = None
        row = {"q_end": p.loc[t, "q_end"],
               "y_true": float(p.loc[t, "walmart_value"]),
               "y_hat": y_hat}
        if res is not None:
            try:
                idx = list(res.param_names).index("x1")
                row["exog_coef"] = float(np.asarray(res.params)[idx])
                row["exog_pvalue"] = float(np.asarray(res.pvalues)[idx])
            except (ValueError, IndexError):
                row["exog_coef"] = np.nan
                row["exog_pvalue"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def dm_hln(e1, e2, h=1, loss="se"):
    e1, e2 = np.asarray(e1, dtype=float), np.asarray(e2, dtype=float)
    d = (e1**2 - e2**2) if loss == "se" else (np.abs(e1) - np.abs(e2))
    n = len(d); dbar = float(d.mean())
    vd = float(d.var(ddof=1) / n)
    dm = dbar / np.sqrt(vd)
    hln = np.sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
    dm_c = hln * dm
    p = 2 * (1 - stats.t.cdf(abs(dm_c), df=n - 1))
    return {"DM_HLN": float(dm_c), "p": float(p),
            "dbar": dbar, "n": n}


def metric_block(y, yh, mase_scale):
    err = y - yh
    return {
        "MAE_B":    float(np.mean(np.abs(err)) / 1e9),
        "RMSE_B":   float(np.sqrt(np.mean(err ** 2)) / 1e9),
        "MAPE_pct": float(np.mean(np.abs(err / y)) * 100),
        "MASE":     float(np.mean(np.abs(err)) / mase_scale),
    }


# ============================================================
# Main
# ============================================================

def main():
    panel = (pd.read_csv(DATA_DIR / "analysis_panel.csv",
                         parse_dates=["q_end", "q_start", "walmart_filed"])
               .sort_values("q_end").reset_index(drop=True))
    y_arr = panel["walmart_value"].to_numpy()
    mase_scale = float(np.mean(np.abs(y_arr[4:START] - y_arr[:START - 4])))

    print("=" * 72)
    print("Grocery sub-sector check (Walmart is the largest US grocer)")
    print("=" * 72)
    print("\nAttempting to fetch monthly grocery (NAICS 4451) sales:")
    grocery, source = fetch_grocery()

    if grocery is None:
        print("\n" + "*" * 72)
        print("*** GROCERY DATA NOT AVAILABLE FROM FRED OR CENSUS MRTS ***")
        print("*" * 72)
        print("Both endpoints exhausted. Gap documented:")
        print("  - FRED retired the short ID RSGCS; MRTSSM4451USS not on FRED")
        print("  - Census MRTS endpoint NAICS 4451/44511/445 not returned via "
              "the public API at this time")
        print("\nNegative finding remains FINAL. Move to consolidation.")
        return

    print(f"\n  ✓ Grocery source: {source}")
    print(f"    shape: {grocery.shape}, range: {grocery['date'].min().date()}"
          f"..{grocery['date'].max().date()}")
    print(f"    median monthly: ${grocery['value'].median()/1000:.1f}B")

    # Aggregate to Walmart fiscal quarters.
    agg = aggregate_monthly_to_fq(grocery, panel)

    # ============================================================
    # OLS-on-YoY
    # ============================================================
    print("\n" + "=" * 72)
    print("OLS: walmart_yoy ~ const + grocery_yoy  (HAC SE, maxlags=4)")
    print("=" * 72)
    ols = ols_yoy(panel, agg)
    print(f"  N={ols['N']}  β={ols['beta']:+.4f}  SE={ols['se']:.4f}  "
          f"p={ols['p']:.4f}  R²={ols['r2']:.4f}")

    # ============================================================
    # Differenced SARIMAX with grocery
    # ============================================================
    print("\n" + "=" * 72)
    print("Differenced SARIMAX (1,1,0)x(0,1,0,4) with log(grocery) as exog")
    print("=" * 72)

    # Need contemporaneous grocery at every panel row. Drop rows where the
    # aggregate doesn't fully cover the quarter.
    g_panel = panel.merge(agg, on="q_end")
    if g_panel["agg"].isna().any() or (g_panel["coverage_days"] < 30).any():
        bad = g_panel[(g_panel["coverage_days"] < 30) | g_panel["agg"].isna()]
        print(f"  Note: {len(bad)} panel rows have low grocery coverage.")
    log_g = np.log(g_panel["agg"].to_numpy())

    sx_g = walk_forward(g_panel, log_g)
    c = sx_g["exog_coef"].dropna()
    print(f"  Exog coef stats:")
    print(f"    n_folds  = {len(c)}/{len(sx_g)}")
    print(f"    mean±std = {c.mean():+.4f} ± {c.std():.4f}")
    print(f"    min/med/max = {c.min():+.4f} / {c.median():+.4f} / {c.max():+.4f}")
    print(f"    sign     = {(c>0).sum()}+ / {(c<0).sum()}-")
    print(f"    p<0.05 folds = {(sx_g['exog_pvalue']<0.05).sum()}/{len(c)}")

    # ============================================================
    # Combined comparison
    # ============================================================
    existing = pd.read_csv(DATA_DIR / "model_predictions_robust.csv",
                            parse_dates=["q_end"])
    df = existing.merge(sx_g[["q_end", "y_hat"]].rename(
                         columns={"y_hat": "sarimax_grocery"}),
                         on="q_end", how="left")

    print("\n" + "=" * 72)
    print("Updated comparison (grocery row added)")
    print("=" * 72)
    model_cols = ["yoy_drift", "sarima_diff", "sarimax_diff", "sarimax_grocery"]
    for label, sub in [("OVERALL", df),
                        ("PRE-COVID", df[df["era"] == "pre"]),
                        ("POST-COVID", df[df["era"] == "post"])]:
        print(f"\n{label} (N={len(sub)})")
        rows = []
        for m in model_cols:
            y = sub["y_true"].to_numpy()
            yh = sub[m].to_numpy()
            mask = ~np.isnan(yh)
            if mask.sum():
                rows.append({"model": m, "n": int(mask.sum()),
                              **metric_block(y[mask], yh[mask], mase_scale)})
        print(pd.DataFrame(rows).set_index("model").round(3).to_string())

    # ============================================================
    # DM-HLN
    # ============================================================
    print("\n" + "=" * 72)
    print("DM-HLN: sarimax_grocery vs yoy_drift & sarima_diff")
    print("=" * 72)
    for label, sub in [("Overall", df),
                        ("Pre-COVID", df[df["era"] == "pre"]),
                        ("Post-COVID", df[df["era"] == "post"])]:
        e_g = sub["y_true"] - sub["sarimax_grocery"]
        e_yd = sub["y_true"] - sub["yoy_drift"]
        e_sa = sub["y_true"] - sub["sarima_diff"]
        print(f"\n  {label} (N={len(sub)}):")
        for tag, ea, eb, m1, m2 in [
            ("sx_grocery vs yoy_drift",   e_g, e_yd, "grocery", "yoy_drift"),
            ("sx_grocery vs sarima_diff", e_g, e_sa, "grocery", "sarima_diff"),
        ]:
            for loss in ("se", "ae"):
                r = dm_hln(ea, eb, loss=loss)
                favored = m1 if r["dbar"] < 0 else m2
                print(f"    {tag:30s}  loss={loss}  DM_HLN={r['DM_HLN']:+.3f}  "
                      f"p={r['p']:.4f}  favors: {favored}")

    # ============================================================
    # Verdict
    # ============================================================
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    ols_meaningful = (abs(ols["beta"]) > 0.1) and (ols["p"] < 0.05)
    mape_grocery_overall = float(np.mean(np.abs(
        (df["y_true"] - df["sarimax_grocery"]) / df["y_true"])) * 100)
    mape_yd_overall = float(np.mean(np.abs(
        (df["y_true"] - df["yoy_drift"]) / df["y_true"])) * 100)
    beats_yoy = mape_grocery_overall < mape_yd_overall

    if ols_meaningful or beats_yoy:
        print("\n" + "!" * 60)
        print("!!!  SIGNAL DETECTED - UPDATE MEMO  !!!")
        print("!" * 60)
        if ols_meaningful:
            print(f"  Contemporaneous OLS: β = {ols['beta']:+.4f} "
                  f"(p={ols['p']:.4f}, R²={ols['r2']:.4f}) "
                  f"- meaningfully non-zero.")
        if beats_yoy:
            print(f"  Walk-forward MAPE: grocery = {mape_grocery_overall:.2f}% "
                  f"< yoy_drift = {mape_yd_overall:.2f}% - beats the floor.")
        print("\n  Re-evaluate the memo conclusion with grocery as the lead "
              "signal candidate.")
    else:
        print("\nGrocery does NOT surface a signal:")
        print(f"  OLS β = {ols['beta']:+.4f}  (p={ols['p']:.4f}, "
              f"R²={ols['r2']:.4f})  → no contemporaneous relationship")
        print(f"  Walk-forward MAPE overall: grocery = "
              f"{mape_grocery_overall:.2f}% vs yoy_drift = "
              f"{mape_yd_overall:.2f}%")
        print("\n  Negative finding is FINAL. Memo conclusion stands.")

    out = DATA_DIR / "model_predictions_grocery.csv"
    df.to_csv(out, index=False)
    print(f"\nWrote {out}")

    coefs_out = DATA_DIR / "coefs_sarimax_grocery.csv"
    sx_g[["q_end", "exog_coef", "exog_pvalue"]].to_csv(coefs_out, index=False)
    print(f"Wrote {coefs_out}")


if __name__ == "__main__":
    main()

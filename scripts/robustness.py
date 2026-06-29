"""robustness.py - robustness checks on the negative finding.

Four checks in one round:
  1. Differenced SARIMAX (d>=1, D>=1) - kill spurious regression.
  2. Lagged retail exog (lag 1 and lag 2) - test LEADING, not contemporaneous.
  3. ADF/KPSS + Engle-Granger - diagnose I(1)-ness and cointegration.
  4. Sub-sector retail OLS-on-YoY - Walmart-aligned alternatives.

Two in-script sanity tests:
  - After differencing, exog-coef std across folds must exceed 0.05
    (vs ~0.007 in the spurious case).
  - For lagged retail, first 5 rows of the panel with the shifted exog
    column are printed for eyeball-check.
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
from statsmodels.tsa.stattools import adfuller, kpss, coint
from scipy import stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
START = 20


# ============================================================
# Loading + helpers
# ============================================================

def load():
    panel = (pd.read_csv(DATA_DIR / "analysis_panel.csv",
                         parse_dates=["q_end", "q_start", "walmart_filed"])
               .sort_values("q_end").reset_index(drop=True))
    return panel


def fit_sarimax(y, exog=None, order=(1, 1, 1), sorder=(0, 1, 1, 4)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SARIMAX(y, exog=exog, order=order, seasonal_order=sorder,
                    enforce_stationarity=False,
                    enforce_invertibility=False)
        return m.fit(disp=False)


def select_order(y_train, d_set=(1,), D_set=(1,),
                  p_set=(0, 1), q_set=(0, 1),
                  P_set=(0, 1), Q_set=(0, 1)):
    """Grid SARIMA(p,d,q)(P,D,Q,4) by AIC."""
    out = []
    for p in p_set:
        for d in d_set:
            for q in q_set:
                for P in P_set:
                    for D in D_set:
                        for Q in Q_set:
                            try:
                                r = fit_sarimax(y_train, None, (p, d, q),
                                                (P, D, Q, 4))
                                a = float(r.aic)
                                if np.isfinite(a):
                                    out.append((a, (p, d, q), (P, D, Q, 4)))
                            except Exception:
                                pass
    out.sort(key=lambda r: r[0])
    return out


def walk_forward(panel, order, sorder, exog_series=None, exog_lag=0):
    """Walk-forward SARIMAX. exog_series must be the unshifted log values
    (we shift here by exog_lag so position t holds the value from t-lag)."""
    p = panel.copy()
    y_log = np.log(p["walmart_value"].to_numpy())

    if exog_series is not None:
        ex = np.full(len(p), np.nan)
        if exog_lag == 0:
            ex[:] = exog_series
        else:
            ex[exog_lag:] = exog_series[:-exog_lag]
        ex = ex.reshape(-1, 1)
        first_valid = int(np.argmax(~np.isnan(ex[:, 0])))
    else:
        ex = None
        first_valid = 0

    rows = []
    for t in range(START, len(p)):
        if p.loc[t, "partial_coverage"]:
            continue
        y_tr = y_log[first_valid:t]
        ex_tr = ex[first_valid:t] if ex is not None else None
        ex_t = ex[t:t + 1] if ex is not None else None
        try:
            res = fit_sarimax(y_tr, ex_tr, order, sorder)
            fc = res.forecast(steps=1, exog=ex_t)
            fc_val = float(fc.iloc[0] if hasattr(fc, "iloc") else fc[0])
            y_hat = float(np.exp(fc_val))
        except Exception:
            y_hat = np.nan
            res = None
        row = {"q_end": p.loc[t, "q_end"],
               "y_true": float(p.loc[t, "walmart_value"]),
               "y_hat": y_hat}
        if ex is not None and res is not None:
            try:
                idx = list(res.param_names).index("x1")
                row["exog_coef"] = float(np.asarray(res.params)[idx])
                row["exog_pvalue"] = float(np.asarray(res.pvalues)[idx])
            except (ValueError, IndexError):
                row["exog_coef"] = np.nan
                row["exog_pvalue"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def metric_block(y_true, y_hat, mase_scale):
    err = y_true - y_hat
    return {
        "MAE_B":    float(np.mean(np.abs(err)) / 1e9),
        "RMSE_B":   float(np.sqrt(np.mean(err ** 2)) / 1e9),
        "MAPE_pct": float(np.mean(np.abs(err / y_true)) * 100),
        "MASE":     float(np.mean(np.abs(err)) / mase_scale),
    }


# ============================================================
# Sub-sector retail (FRED current-vintage)
# ============================================================

def fred_current(series_id, start="2010-01-01"):
    try:
        api_key = os.environ["FRED_API_KEY"]
    except KeyError:
        sys.exit("FRED_API_KEY required.")
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {"series_id": series_id, "api_key": api_key,
              "file_type": "json", "observation_start": start}
    r = requests.get(url, params=params, timeout=60)
    if r.status_code != 200:
        # Treat any non-200 as "not found" - sub-sector check is exploratory,
        # so if any series is missing, skip it.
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


def aggregate_monthly_to_fq(monthly: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Day-weighted overlap, no PIT (current vintage is fine for the OLS check)."""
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


def ols_yoy_against(panel, alt_agg, label):
    p = panel.copy()
    p["wmt_yoy"] = p["walmart_value"].pct_change(4)
    m = p.merge(alt_agg, on="q_end")
    m["alt_yoy"] = m["agg"].pct_change(4)
    # Drop partial-coverage rows on either side.
    valid = (m["wmt_yoy"].notna() & m["alt_yoy"].notna()
             & ~m["partial_coverage"]
             & ~m["partial_coverage"].shift(4).fillna(False)
             & (m["coverage_days"] >= 85))  # alt aggregate must also be complete
    mv = m[valid]
    X = sm.add_constant(mv["alt_yoy"])
    res = sm.OLS(mv["wmt_yoy"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    beta = float(res.params["alt_yoy"])
    se = float(res.bse["alt_yoy"])
    pval = float(res.pvalues["alt_yoy"])
    r2 = float(res.rsquared)
    print(f"  {label:35s}: N={len(mv):3d}  β={beta:+.4f}  "
          f"SE={se:.4f}  p={pval:.4f}  R²={r2:.3f}")
    return {"label": label, "N": len(mv), "beta": beta, "se": se,
            "p": pval, "r2": r2}


# ============================================================
# Main
# ============================================================

def main():
    panel = load()
    y_arr = panel["walmart_value"].to_numpy()
    mase_scale = float(np.mean(np.abs(y_arr[4:START] - y_arr[:START - 4])))

    # ============================================================
    # 1. Differenced SARIMAX
    # ============================================================
    print("=" * 72)
    print("1. Differenced SARIMAX - order pick with d>=1 AND D>=1")
    print("=" * 72)
    y_init = np.log(y_arr[:START])
    results = select_order(y_init, d_set=(1,), D_set=(1,))
    print("Top 5 differenced orders by AIC on first fold:")
    for r in results[:5]:
        print(f"  AIC={r[0]:7.3f}  order={r[1]}  seasonal={r[2]}")
    if not results:
        sys.exit("No differenced order fit.")
    _, order_d, sorder_d = results[0]
    print(f"\nFrozen: SARIMA{order_d} x {sorder_d}")

    log_ret = np.log(panel["retail_sum_initial"].to_numpy())
    # Differenced UNIVARIATE - the apples-to-apples comparison for sarimax_diff.
    # If sarima_diff ≈ sarimax_diff, the retail exog adds nothing.
    sa_diff = walk_forward(panel, order_d, sorder_d, exog_series=None)
    sx_diff = walk_forward(panel, order_d, sorder_d,
                            exog_series=log_ret, exog_lag=0)
    c = sx_diff["exog_coef"].dropna()
    print(f"\nDifferenced SARIMAX (lag-0 exog) exog coef:")
    print(f"  n_valid_folds = {len(c)}/{len(sx_diff)}")
    print(f"  mean ± std    = {c.mean():+.4f} ± {c.std():.4f}")
    print(f"  min/med/max   = {c.min():+.4f} / {c.median():+.4f} / {c.max():+.4f}")
    print(f"  sign          = {(c>0).sum()} positive, {(c<0).sum()} negative")
    print(f"  p<0.05 folds  = {(sx_diff['exog_pvalue']<0.05).sum()}/{len(c)}")

    # SANITY TEST 1
    if c.std() < 0.05:
        sys.exit(f"SANITY FAILED: exog_coef std={c.std():.4f} < 0.05 - "
                 f"differencing didn't take, likely a bug.")
    print(f"  ✓ Sanity: coef std {c.std():.4f} > 0.05 - differencing took.")

    # ============================================================
    # 2. Lagged retail
    # ============================================================
    print("\n" + "=" * 72)
    print("2. Lagged retail (same differenced order)")
    print("=" * 72)

    # SANITY TEST 2 - print first 5 rows of panel with shifted exog cols.
    eye = panel[["q_end", "retail_sum_initial"]].copy()
    eye["log_retail"] = np.log(eye["retail_sum_initial"])
    eye["log_retail_lag1"] = eye["log_retail"].shift(1)
    eye["log_retail_lag2"] = eye["log_retail"].shift(2)
    print("First 5 rows of panel with lagged-exog (eyeball the shift):")
    print(eye[["q_end", "log_retail", "log_retail_lag1",
               "log_retail_lag2"]].head(5).to_string(index=False))

    sx_lag1 = walk_forward(panel, order_d, sorder_d,
                            exog_series=log_ret, exog_lag=1)
    sx_lag2 = walk_forward(panel, order_d, sorder_d,
                            exog_series=log_ret, exog_lag=2)
    for tag, sub in [("lag1", sx_lag1), ("lag2", sx_lag2)]:
        c = sub["exog_coef"].dropna()
        print(f"\n{tag} exog coef: mean ± std = {c.mean():+.4f} ± {c.std():.4f}, "
              f"sign {(c>0).sum()}+/{(c<0).sum()}-, "
              f"p<0.05 in {(sub['exog_pvalue']<0.05).sum()}/{len(c)} folds")

    # ============================================================
    # 3. Stationarity + cointegration
    # ============================================================
    print("\n" + "=" * 72)
    print("3. Stationarity + cointegration diagnostics")
    print("=" * 72)
    pc = panel[~panel["partial_coverage"]].copy()
    log_w = np.log(pc["walmart_value"].to_numpy())
    log_r = np.log(pc["retail_sum_initial"].to_numpy())
    wmt_yoy = pc["walmart_value"].pct_change(4).dropna().to_numpy()
    ret_yoy = pc["retail_sum_initial"].pct_change(4).dropna().to_numpy()

    print("\nADF (H0: unit root present; reject = stationary):")
    for name, x in [("log(walmart)", log_w),
                     ("log(retail_initial)", log_r),
                     ("walmart YoY", wmt_yoy),
                     ("retail YoY", ret_yoy)]:
        try:
            stat, pval, *_ = adfuller(x, autolag="AIC")
            verdict = "STATIONARY ✓" if pval < 0.05 else "unit root"
            print(f"  {name:22s}: stat={stat:+.3f}  p={pval:.4f}  → {verdict}")
        except Exception as e:
            print(f"  {name}: failed ({e})")

    print("\nKPSS (H0: stationary; reject = non-stationary):")
    for name, x in [("log(walmart)", log_w),
                     ("log(retail_initial)", log_r),
                     ("walmart YoY", wmt_yoy),
                     ("retail YoY", ret_yoy)]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stat, pval, *_ = kpss(x, regression="c", nlags="auto")
            verdict = "non-stationary ✗" if pval < 0.05 else "stationary ✓"
            print(f"  {name:22s}: stat={stat:+.3f}  p={pval:.4f}  → {verdict}")
        except Exception as e:
            print(f"  {name}: failed ({e})")

    print("\nEngle-Granger (H0: no cointegration; reject = cointegrated):")
    try:
        eg_stat, eg_p, _ = coint(log_w, log_r)
        verdict = ("COINTEGRATED ✓ (confirms spurious-β diagnosis)"
                   if eg_p < 0.05 else "not cointegrated")
        print(f"  log(walmart) ~ log(retail_initial): stat={eg_stat:+.3f}  "
              f"p={eg_p:.4f}  → {verdict}")
    except Exception as e:
        print(f"  Engle-Granger failed: {e}")

    # ============================================================
    # 4. Sub-sector retail
    # ============================================================
    print("\n" + "=" * 72)
    print("4. Sub-sector retail - OLS-on-YoY with alternative measures")
    print("=" * 72)

    # Try a few candidate FRED IDs per concept; first one that exists wins.
    candidates = [
        ("RSXFS (current; control)", ["RSXFS"]),
        ("ex-motor-vehicles",        ["RSFSXMV"]),
        ("general merchandise",      ["RSGMS", "MRTSSM4523USS", "MRTSSM452USS"]),
        ("grocery",                  ["RSGCS", "MRTSSM4451USS"]),
        ("nonstore",                 ["RSNSR", "MRTSSM454USS"]),
    ]
    print("\nPulling FRED series:")
    pulls = {}
    for label, ids in candidates:
        chosen = None
        for sid in ids:
            df = fred_current(sid)
            if df is not None:
                chosen = (sid, df)
                break
        if chosen:
            sid, df = chosen
            print(f"  {label:25s}: {sid} → {len(df)} obs, "
                  f"{df['date'].min().date()}..{df['date'].max().date()}")
            pulls[label] = df
        else:
            print(f"  {label:25s}: NOT FOUND (tried {ids})")

    print("\nOLS: walmart_yoy ~ const + alt_retail_yoy  (HAC SE, maxlags=4):")
    ols_results = []
    for label, df in pulls.items():
        agg = aggregate_monthly_to_fq(df, panel)
        ols_results.append(ols_yoy_against(panel, agg, label))

    # Composite: genmerch + grocery + nonstore
    parts = ["general merchandise", "grocery", "nonstore"]
    if all(p in pulls for p in parts):
        comp = pulls[parts[0]].rename(columns={"value": "v0"})
        for i, p in enumerate(parts[1:], 1):
            comp = comp.merge(pulls[p].rename(columns={"value": f"v{i}"}),
                               on="date", how="inner")
        comp["value"] = comp[["v0", "v1", "v2"]].sum(axis=1)
        comp = comp[["date", "value"]]
        print(f"\n  Composite (genmerch+grocery+nonstore): {len(comp)} months")
        agg_c = aggregate_monthly_to_fq(comp, panel)
        ols_results.append(
            ols_yoy_against(panel, agg_c, "Walmart-aligned composite"))
    else:
        missing = [p for p in parts if p not in pulls]
        print(f"\n  Composite skipped - missing: {missing}")

    # ============================================================
    # Final summary table
    # ============================================================
    print("\n" + "=" * 72)
    print("FINAL SUMMARY: model x metric x regime")
    print("=" * 72)

    existing = pd.read_csv(DATA_DIR / "model_predictions.csv",
                           parse_dates=["q_end"])
    df = existing[["q_end", "y_true", "yoy_drift", "ols_yoy",
                    "sarima", "sarimax", "era"]].copy()
    for col, src in [("sarima_diff", sa_diff),
                      ("sarimax_diff", sx_diff),
                      ("sarimax_lag1", sx_lag1),
                      ("sarimax_lag2", sx_lag2)]:
        df = df.merge(src[["q_end", "y_hat"]].rename(columns={"y_hat": col}),
                       on="q_end", how="left")
    model_cols = ["yoy_drift", "ols_yoy", "sarima", "sarimax",
                   "sarima_diff", "sarimax_diff",
                   "sarimax_lag1", "sarimax_lag2"]

    def table(sub):
        rows = []
        for m in model_cols:
            y = sub["y_true"].to_numpy()
            yh = sub[m].to_numpy()
            mask = ~np.isnan(yh)
            if mask.sum() == 0:
                rows.append({"model": m, "MAE_B": np.nan, "RMSE_B": np.nan,
                              "MAPE_pct": np.nan, "MASE": np.nan, "n": 0})
            else:
                rows.append({"model": m, "n": int(mask.sum()),
                             **metric_block(y[mask], yh[mask], mase_scale)})
        return pd.DataFrame(rows).set_index("model")[
            ["MAE_B", "RMSE_B", "MAPE_pct", "MASE", "n"]]

    for label, sub in [("OVERALL", df),
                        ("PRE-COVID", df[df["era"] == "pre"]),
                        ("POST-COVID", df[df["era"] == "post"])]:
        print(f"\n{label} (N={len(sub)})")
        print(table(sub).round(3).to_string())

    # ============================================================
    # Diebold-Mariano: differenced-spec significance tests
    # ============================================================
    def dm_hln(e1, e2, h=1, loss="se"):
        e1, e2 = np.asarray(e1, dtype=float), np.asarray(e2, dtype=float)
        d = (e1**2 - e2**2) if loss == "se" else (np.abs(e1) - np.abs(e2))
        n = len(d); dbar = float(d.mean())
        vd = float(d.var(ddof=1) / n)
        dm = dbar / np.sqrt(vd)
        hln = np.sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
        dm_c = hln * dm
        p = 2 * (1 - stats.t.cdf(abs(dm_c), df=n-1))
        return dm_c, float(p), dbar, n

    print("\n" + "=" * 72)
    print("DM-HLN (post-differencing): is the negative finding robust?")
    print("=" * 72)
    for label, sub in [("Overall", df), ("Pre-COVID", df[df["era"]=="pre"]),
                        ("Post-COVID", df[df["era"]=="post"])]:
        # sarimax_diff vs yoy_drift
        e_sx = sub["y_true"] - sub["sarimax_diff"]
        e_yd = sub["y_true"] - sub["yoy_drift"]
        # sarimax_diff vs sarima_diff (does retail exog add anything?)
        e_sa = sub["y_true"] - sub["sarima_diff"]
        print(f"\n{label} (N={len(sub)})")
        for tag, e_a, e_b, model_a, model_b in [
            ("sarimax_diff vs yoy_drift",   e_sx, e_yd, "sarimax_diff", "yoy_drift"),
            ("sarimax_diff vs sarima_diff", e_sx, e_sa, "sarimax_diff", "sarima_diff"),
        ]:
            for loss in ("se", "ae"):
                stat_v, p_v, dbar, n = dm_hln(e_a, e_b, loss=loss)
                favored = model_a if dbar < 0 else model_b
                print(f"  {tag:30s}  loss={loss}  DM_HLN={stat_v:+.3f}  "
                      f"p={p_v:.4f}  favors: {favored}")

    out = DATA_DIR / "model_predictions_robust.csv"
    df.to_csv(out, index=False)
    print(f"\nWrote {out}")

    coefs_out = DATA_DIR / "coefs_sarimax_diff.csv"
    sx_diff[["q_end", "exog_coef", "exog_pvalue"]].to_csv(coefs_out, index=False)
    print(f"Wrote {coefs_out}")


if __name__ == "__main__":
    main()

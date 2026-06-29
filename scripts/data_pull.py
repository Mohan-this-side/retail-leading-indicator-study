"""data_pull.py - point-in-time-aware data pull for the retail-leading-indicator study.

Outputs two CSVs into ../data/ relative to this script:
  - retail_sales_alfred.csv   : RSXFS with initial-release dates from ALFRED
  - walmart_revenue_edgar.csv : Walmart quarterly revenue with filed dates

Reproducible: re-running overwrites the outputs. Fails loud on missing
secrets, network errors, or reconciliation failures.

Initial-release proxy for point-in-time
---------------------------------------
`value_initial` (first publicly released value of each RSXFS month) is used
as the proxy for "what was known at knowledge_date" in walk-forward eval.
This is a deliberate simplification: a truly correct point-in-time lookup
would use the *latest vintage available as of knowledge_date* rather than
always the very first release. The simplification is conservative - it
ignores later revisions that would have been visible to a real-time
forecaster, biasing the test toward harder, not easier.

TODO(production): replace value_initial proxy with vintage lookup against
the full ALFRED revision history per knowledge_date.

Run with the project venv:
    FRED_API_KEY=<key> .venv/bin/python scripts/data_pull.py
"""

import os
import sys
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# SEC EDGAR requires a descriptive User-Agent that includes a contact email.
# Set it via the SEC_USER_AGENT env var; the default below is a placeholder.
SEC_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT",
    "retail-leading-indicator-study (set SEC_USER_AGENT env var with your email)",
)
WALMART_CIK = "0000104169"
RECON_TOLERANCE = 1e-4  # 0.01% absolute relative difference


# ============================================================
# ALFRED (FRED with vintages) - RSXFS
# ============================================================

def pull_alfred_rsxfs() -> pd.DataFrame:
    """Pull full vintage history of RSXFS, derive initial-release + current."""
    try:
        api_key = os.environ["FRED_API_KEY"]
    except KeyError:
        sys.exit("FRED_API_KEY environment variable not set. Get a key at "
                 "https://fred.stlouisfed.org/docs/api/api_key.html and "
                 "export FRED_API_KEY=<key> before running.")

    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": "RSXFS",
        "api_key": api_key,
        "file_type": "json",
        "observation_start": "2010-01-01",
        "realtime_start": "1776-07-04",
        "realtime_end": "9999-12-31",
        "limit": 100000,
    }
    r = requests.get(url, params=params, timeout=60)
    if r.status_code != 200:
        sys.exit(f"FRED/ALFRED request failed: status={r.status_code} "
                 f"url={r.url}")
    raw = pd.DataFrame(r.json().get("observations", []))
    if raw.empty:
        sys.exit(f"FRED/ALFRED returned no observations. url={r.url}")

    raw["date"] = pd.to_datetime(raw["date"])
    raw["realtime_start"] = pd.to_datetime(raw["realtime_start"])
    raw["realtime_end"] = pd.to_datetime(raw["realtime_end"])
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    raw = raw.dropna(subset=["value"])

    # Initial release per observation date = vintage row with min realtime_start.
    initial = (raw.sort_values("realtime_start")
                  .drop_duplicates("date", keep="first")
                  [["date", "value", "realtime_start"]]
                  .rename(columns={"value": "value_initial",
                                   "realtime_start": "available_on"}))

    # Current (latest) value per observation date = vintage row with max realtime_end.
    current = (raw.sort_values("realtime_end")
                  .drop_duplicates("date", keep="last")
                  [["date", "value"]]
                  .rename(columns={"value": "value_current"}))

    out = (initial.merge(current, on="date")
                  .sort_values("date")
                  .reset_index(drop=True))
    return out


def validate_alfred(out: pd.DataFrame) -> None:
    existing = pd.read_csv(DATA_DIR / "retail_sales_fred.csv",
                           parse_dates=["date"])
    merged = out.merge(existing, on="date", how="inner")
    if len(merged) != len(existing):
        sys.exit(f"ALFRED reconciliation: {len(merged)} of {len(existing)} "
                 f"existing CSV dates matched in ALFRED pull.")
    pct_diff = ((merged["value_current"] - merged["value"]).abs()
                / merged["value"].abs())
    worst = pct_diff.max()
    if worst > RECON_TOLERANCE:
        bad = merged[pct_diff > RECON_TOLERANCE]
        print(bad.to_string())
        sys.exit(f"ALFRED value_current vs existing CSV: worst diff = "
                 f"{worst:.6%} > 0.01%.")
    print(f"  reconciliation: {len(merged)} rows match within "
          f"{worst*100:.6f}% (tol 0.01%).")

    # RSXFS observation date is month-start. The "publication lag" we
    # care about is days-after-the-reference-period-ended,
    # so compute against month-end (date + MonthEnd offset), not month-start.
    month_end = out["date"] + pd.offsets.MonthEnd(0)
    lag = (out["available_on"] - month_end).dt.days
    med = float(lag.median())
    if not (12 <= med <= 20):
        sys.exit(f"ALFRED median publication lag (from month-end) = "
                 f"{med:.1f} days, expected 12-20.")
    print(f"  available_on lag from month-end (days): median={med:.0f}, "
          f"min={int(lag.min())}, max={int(lag.max())}.")


# ============================================================
# SEC EDGAR - Walmart revenue
# ============================================================

def pull_walmart_edgar() -> pd.DataFrame:
    """Pull Walmart revenue with filed dates. Handle ASC 606 concept switch
    and derive Q4 = FY − (Q1+Q2+Q3)."""
    frames = []
    for concept in ("Revenues",
                    "RevenueFromContractWithCustomerExcludingAssessedTax"):
        url = (f"https://data.sec.gov/api/xbrl/companyconcept/"
               f"CIK{WALMART_CIK}/us-gaap/{concept}.json")
        r = requests.get(url, headers={"User-Agent": SEC_USER_AGENT},
                         timeout=60)
        if r.status_code == 404:
            continue
        if r.status_code != 200:
            sys.exit(f"SEC EDGAR failed: status={r.status_code} url={url}")
        units = r.json().get("units", {}).get("USD", [])
        if units:
            df = pd.DataFrame(units)
            df["source_concept"] = concept
            frames.append(df)
    if not frames:
        sys.exit("SEC EDGAR returned no usable data for either concept.")
    raw = pd.concat(frames, ignore_index=True)
    for c in ("start", "end", "filed"):
        raw[c] = pd.to_datetime(raw[c])
    raw["days"] = (raw["end"] - raw["start"]).dt.days
    raw = raw[raw["days"].between(80, 100) | raw["days"].between(355, 375)].copy()
    raw["kind"] = raw["days"].apply(lambda d: "Q" if d <= 100 else "FY")
    raw["val"] = raw["val"].astype(float)

    # Dedupe amendments per (start, end, kind):
    #   value  = val from the LAST filing (authoritative, post-amendment)
    #   filed  = filed from the FIRST filing (when first publicly available)
    grouped = (raw.sort_values("filed")
                  .groupby(["start", "end", "kind"], as_index=False)
                  .agg(value=("val", "last"),
                       filed_initial=("filed", "first"),
                       source_concept=("source_concept", "last")))

    q_df = grouped[grouped["kind"] == "Q"][
        ["end", "value", "filed_initial", "source_concept"]].copy()
    fy_df = grouped[grouped["kind"] == "FY"].copy()

    # Q4 public-availability rule: once the FY 10-K is filed, Q4 is derivable
    # as FY - (Q1+Q2+Q3). So a Q4 was knowable on min(explicit_Q4_filed,
    # FY_filed). For Q4s that XBRL tagged late (e.g., FY2012 Q4 first tagged
    # in the FY2013 10-K), this prevents an artificially late filed date.
    fy_filed_by_end = dict(zip(fy_df["end"], fy_df["filed_initial"]))

    def adjust_q4_filed(row):
        if row["end"].month == 1:  # Walmart Q4 always ends in January
            fy_filed = fy_filed_by_end.get(row["end"])
            if fy_filed is not None and fy_filed < row["filed_initial"]:
                return fy_filed
        return row["filed_initial"]

    q_df["filed_initial"] = q_df.apply(adjust_q4_filed, axis=1)

    # Derive Q4 from FY for fiscal years where no explicit Q4 quarterly fact
    # exists (e.g., the earliest years where XBRL tagging didn't cover Q4).
    q4_rows = []
    for _, fy in fy_df.iterrows():
        in_fy_qs = q_df[(q_df["end"] > fy["start"]) & (q_df["end"] < fy["end"])]
        if len(in_fy_qs) == 3:
            q4_rows.append({
                "end": fy["end"],
                "value": float(fy["value"]) - float(in_fy_qs["value"].sum()),
                "filed_initial": fy["filed_initial"],
                "source_concept": "Q4=FY-(Q1+Q2+Q3)",
            })
    q4 = pd.DataFrame(q4_rows)

    # Concat q_df first so dedupe-by-date keeps the explicit quarterly fact
    # (and its already-corrected filed) over the derived fallback.
    quarterly = pd.concat([q_df, q4], ignore_index=True)
    quarterly = quarterly.rename(columns={"end": "date",
                                          "filed_initial": "filed"})
    quarterly = (quarterly.drop_duplicates("date")
                          .sort_values("date")
                          .query("date >= '2010-01-01'")
                          .reset_index(drop=True))

    quarterly["fiscal_year"] = quarterly["date"].apply(
        lambda d: d.year if d.month == 1 else d.year + 1)
    quarterly["fiscal_quarter"] = quarterly["date"].dt.month.map(
        {4: 1, 7: 2, 10: 3, 1: 4})

    return quarterly[["date", "value", "filed", "fiscal_year",
                      "fiscal_quarter", "source_concept"]]


def validate_walmart(out: pd.DataFrame) -> None:
    existing = pd.read_csv(DATA_DIR / "walmart_revenue.csv",
                           parse_dates=["date"])
    merged = out.merge(existing, on="date", how="inner",
                       suffixes=("_new", "_old"))
    if len(merged) != len(existing):
        sys.exit(f"EDGAR reconciliation: {len(merged)} of {len(existing)} "
                 f"existing CSV dates matched in pull.")
    pct_diff = ((merged["value_new"] - merged["value_old"]).abs()
                / merged["value_old"].abs())
    worst = pct_diff.max()
    if worst > RECON_TOLERANCE:
        bad = merged[pct_diff > RECON_TOLERANCE]
        print(bad.to_string())
        sys.exit(f"EDGAR value vs existing CSV: worst diff = "
                 f"{worst:.6%} > 0.01%.")
    print(f"  reconciliation: {len(merged)} rows match within "
          f"{worst*100:.6f}% (tol 0.01%).")

    per_fy = out.groupby("fiscal_year").size()
    # FY2010 is truncated (only Q4); every other FY should have 4 obs.
    bad = per_fy[(per_fy.index != 2010) & (per_fy != 4)]
    if len(bad):
        print(per_fy.to_string())
        sys.exit(f"EDGAR fiscal-year obs count off: {bad.to_dict()}")

    lag = (out["filed"] - out["date"]).dt.days
    q123 = lag[out["fiscal_quarter"].isin([1, 2, 3])]
    q4 = lag[out["fiscal_quarter"] == 4]
    print(f"  filed lag (days): "
          f"Q1-Q3 median={int(q123.median())} range=[{int(q123.min())},"
          f"{int(q123.max())}]; Q4 median={int(q4.median())} "
          f"range=[{int(q4.min())},{int(q4.max())}].")


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("Pulling RSXFS from ALFRED ...")
    alfred = pull_alfred_rsxfs()
    print(f"  got {len(alfred)} observations.")
    validate_alfred(alfred)
    out_path = DATA_DIR / "retail_sales_alfred.csv"
    alfred.to_csv(out_path, index=False)
    print(f"  wrote {out_path}")

    print("\nPulling Walmart revenue from SEC EDGAR ...")
    walmart = pull_walmart_edgar()
    print(f"  got {len(walmart)} quarterly observations.")
    validate_walmart(walmart)
    out_path = DATA_DIR / "walmart_revenue_edgar.csv"
    walmart.to_csv(out_path, index=False)
    print(f"  wrote {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()

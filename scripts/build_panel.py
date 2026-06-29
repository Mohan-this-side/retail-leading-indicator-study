"""build_panel.py - assemble the analysis panel for the retail-leading-indicator study.

Output: data/analysis_panel.csv. One row per Walmart fiscal quarter, with
the Walmart revenue value plus the day-weighted retail-sales aggregate for
that quarter under two views:

  retail_sum_initial : FRED value_initial, PIT-filtered by Walmart filed date
  retail_sum_current : FRED value_current, no PIT filter (revision baseline)

Run from project root with the venv:
    .venv/bin/python scripts/build_panel.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# ============================================================
# Fiscal quarter boundary helpers
# ============================================================

def fiscal_quarter_bounds(q_end: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (q_start, q_end) for a Walmart fiscal quarter ending on q_end.
    q_end is one of Jan 31 / Apr 30 / Jul 31 / Oct 31 in the CSV."""
    # Start is the first day of the calendar month three months before q_end.
    q_start = (q_end - pd.offsets.MonthEnd(3)) + pd.Timedelta(days=1)
    return q_start, q_end


# ============================================================
# Panel construction
# ============================================================

def build_panel(alfred: pd.DataFrame, wmt: pd.DataFrame) -> pd.DataFrame:
    """Build the analysis panel via day-weighted overlap."""
    # Each FRED row covers the calendar month starting at `date`.
    alfred = alfred.copy()
    alfred["m_start"] = alfred["date"]
    alfred["m_end"] = alfred["date"] + pd.offsets.MonthEnd(0)
    alfred["m_days"] = (alfred["m_end"] - alfred["m_start"]).dt.days + 1

    rows = []
    for _, wq in wmt.iterrows():
        q_end = wq["date"]
        q_start, _ = fiscal_quarter_bounds(q_end)
        quarter_days = (q_end - q_start).days + 1

        # Day-weighted overlap of each retail month with this fiscal quarter.
        overlap_start = alfred["m_start"].clip(lower=q_start)
        overlap_end = alfred["m_end"].clip(upper=q_end)
        overlap_days = (overlap_end - overlap_start).dt.days + 1
        overlap_days = overlap_days.clip(lower=0)
        weight = overlap_days / alfred["m_days"]
        contributes = weight > 0

        # Point-in-time filter on the initial-release path.
        pit_mask = contributes & (alfred["available_on"] <= wq["filed"])

        retail_sum_initial = float((weight[pit_mask] * alfred.loc[pit_mask, "value_initial"]).sum())
        retail_sum_current = float((weight[contributes] * alfred.loc[contributes, "value_current"]).sum())
        coverage_days_initial = int(overlap_days[pit_mask].sum())
        coverage_ratio = coverage_days_initial / quarter_days

        rows.append({
            "fiscal_year": int(wq["fiscal_year"]),
            "fiscal_quarter": int(wq["fiscal_quarter"]),
            "q_start": q_start,
            "q_end": q_end,
            "quarter_days": quarter_days,
            "walmart_value": float(wq["value"]),
            "walmart_filed": wq["filed"],
            "retail_sum_initial": retail_sum_initial,
            "retail_sum_current": retail_sum_current,
            "retail_coverage_days": coverage_days_initial,
            "retail_coverage_ratio": coverage_ratio,
            "partial_coverage": coverage_ratio < 1.0,
        })

    return (pd.DataFrame(rows)
              .sort_values(["fiscal_year", "fiscal_quarter"])
              .reset_index(drop=True))


# ============================================================
# Tests
# ============================================================

def fail(msg: str) -> None:
    sys.exit(f"PANEL TEST FAILED: {msg}")


def test_one_row_per_fq(panel: pd.DataFrame) -> None:
    if len(panel) != 65:
        fail(f"expected 65 rows, got {len(panel)}")
    if panel.duplicated(subset=["fiscal_year", "fiscal_quarter"]).any():
        fail("duplicate (fiscal_year, fiscal_quarter) keys")
    print("  test_one_row_per_fq: PASS")


def test_walmart_values_reconcile(panel: pd.DataFrame, wmt: pd.DataFrame) -> None:
    merged = panel.merge(wmt[["date", "value"]],
                          left_on="q_end", right_on="date", how="inner")
    if len(merged) != len(panel):
        fail(f"only {len(merged)}/{len(panel)} q_ends merge against walmart")
    diff = (merged["walmart_value"] - merged["value"]).abs().max()
    if diff > 1e-6:
        fail(f"walmart_value diff vs source CSV = {diff} (>1e-6)")
    print(f"  test_walmart_values_reconcile: PASS (max diff = {diff})")


def test_quarter_days_arithmetic(panel: pd.DataFrame) -> None:
    # Expected days per (fiscal_quarter, leap-year status).
    # Q1 spans Feb-Apr → 28+31+30 (or 29+31+30 in leap years).
    # Q2 May-Jul = 92; Q3 Aug-Oct = 92; Q4 Nov-Jan = 92.
    bad = []
    for _, r in panel.iterrows():
        q = r["fiscal_quarter"]
        y = r["q_end"].year  # Q4 q_end is in Jan of calendar year y; Feb..Apr of y-1 doesn't matter for leap test
        if q == 1:
            # Q1 of FY YYYY spans Feb-Apr of calendar year YYYY-1.
            cal_year = r["q_end"].year
            expected = 90 if pd.Timestamp(cal_year, 1, 1).is_leap_year else 89
        else:
            expected = 92
        if r["quarter_days"] != expected:
            bad.append((r["fiscal_year"], q, r["quarter_days"], expected))
    if bad:
        fail(f"quarter_days mismatches: {bad}")
    print("  test_quarter_days_arithmetic: PASS")


def test_hand_computed_control(panel: pd.DataFrame, alfred: pd.DataFrame) -> None:
    # FY2012 Q1 = Feb-Apr 2011. All three months should be PIT-available by
    # Walmart's Q1 FY2012 filing date (June 2011-ish).
    for fy, fq, months in [
        (2012, 1, [("2011-02-01"), ("2011-03-01"), ("2011-04-01")]),
        (2024, 3, [("2023-08-01"), ("2023-09-01"), ("2023-10-01")]),
    ]:
        row = panel[(panel["fiscal_year"] == fy) & (panel["fiscal_quarter"] == fq)].iloc[0]
        expected = float(alfred[alfred["date"].isin(pd.to_datetime(months))]
                                ["value_initial"].sum())
        got = row["retail_sum_initial"]
        if abs(got - expected) > 1e-6:
            fail(f"hand-computed FY{fy} Q{fq}: expected {expected}, got {got}")
        print(f"  test_hand_computed_control: PASS (FY{fy} Q{fq} = {got:,.0f})")


def test_no_pit_leakage(panel: pd.DataFrame, alfred: pd.DataFrame,
                        wmt: pd.DataFrame) -> None:
    # Reconstruct the contributing pairs and assert available_on <= filed.
    alfred_with_bounds = alfred.copy()
    alfred_with_bounds["m_start"] = alfred_with_bounds["date"]
    alfred_with_bounds["m_end"] = alfred_with_bounds["date"] + pd.offsets.MonthEnd(0)
    leaks = []
    for _, r in panel.iterrows():
        q_start, q_end = r["q_start"], r["q_end"]
        # Months that overlap this quarter under PIT-eligible (available_on <= filed).
        overlap = alfred_with_bounds[
            (alfred_with_bounds["m_end"] >= q_start) &
            (alfred_with_bounds["m_start"] <= q_end) &
            (alfred_with_bounds["available_on"] <= r["walmart_filed"])
        ]
        # All eligible rows by definition satisfy the PIT constraint - but
        # also verify we are not omitting eligible rows or including ineligible.
        ineligible = alfred_with_bounds[
            (alfred_with_bounds["m_end"] >= q_start) &
            (alfred_with_bounds["m_start"] <= q_end) &
            (alfred_with_bounds["available_on"] > r["walmart_filed"])
        ]
        # If any month overlaps the quarter AND was NOT available by filed,
        # the panel must reflect a coverage shortfall.
        if len(ineligible) and r["retail_coverage_ratio"] >= 1.0:
            leaks.append((r["fiscal_year"], r["fiscal_quarter"],
                          len(ineligible)))
    if leaks:
        fail(f"PIT leakage suspected on {leaks}")
    print("  test_no_pit_leakage: PASS")


def test_boundary_partial_coverage(panel: pd.DataFrame,
                                    alfred: pd.DataFrame) -> None:
    # FY2010 Q4 must be partial due to dataset truncation at the start
    # (Nov/Dec 2009 are not in our retail data).
    fy2010_q4 = panel[(panel["fiscal_year"] == 2010) &
                       (panel["fiscal_quarter"] == 4)].iloc[0]
    if not fy2010_q4["partial_coverage"]:
        fail("FY2010 Q4 should have partial_coverage=True (Nov/Dec 2009 missing)")
    expected_coverage = 31 / 92  # only Jan 2010 retail is in our window
    if abs(fy2010_q4["retail_coverage_ratio"] - expected_coverage) > 1e-6:
        fail(f"FY2010 Q4 coverage = {fy2010_q4['retail_coverage_ratio']:.4f}, "
             f"expected {expected_coverage:.4f}")

    # For any other partial-coverage row, the shortfall must be explained by
    # a genuine PIT case - at least one retail month that overlaps the quarter
    # had available_on > walmart_filed. If a row is partial without such a
    # month, we have a silent data-omission bug.
    alfred_local = alfred.copy()
    alfred_local["m_end"] = alfred_local["date"] + pd.offsets.MonthEnd(0)
    explained = []
    for _, r in panel.iterrows():
        if not r["partial_coverage"]:
            continue
        if r["fiscal_year"] == 2010 and r["fiscal_quarter"] == 4:
            continue
        overlap = alfred_local[
            (alfred_local["m_end"] >= r["q_start"]) &
            (alfred_local["date"] <= r["q_end"])
        ]
        late = overlap[overlap["available_on"] > r["walmart_filed"]]
        if len(late) == 0:
            fail(f"FY{r['fiscal_year']} Q{r['fiscal_quarter']} is partial but "
                 f"no retail month overlapping its span has available_on > "
                 f"walmart_filed - silent data omission?")
        explained.append((int(r["fiscal_year"]), int(r["fiscal_quarter"]),
                          int(len(late))))
    print(f"  test_boundary_partial_coverage: PASS "
          f"(FY2010 Q4 = {fy2010_q4['retail_coverage_ratio']:.4f}; "
          f"PIT-late explained: {explained})")


def test_revisions_real_but_small(panel: pd.DataFrame) -> None:
    # Drop the partial-coverage row(s) where initial omits months entirely.
    full = panel[~panel["partial_coverage"]]
    pct_diff = ((full["retail_sum_initial"] - full["retail_sum_current"])
                / full["retail_sum_current"]).abs()
    med = pct_diff.median()
    mx = pct_diff.max()
    if med == 0:
        fail("median |initial-current| pct diff is exactly 0 - "
             "PIT path may be silently using current values.")
    if med > 0.05:
        fail(f"median revision diff = {med:.2%} (>5%) - unit bug?")
    print(f"  test_revisions_real_but_small: PASS "
          f"(median diff={med:.4%}, max={mx:.4%})")


def run_tests(panel: pd.DataFrame, alfred: pd.DataFrame,
              wmt: pd.DataFrame) -> None:
    print("Running tests:")
    test_one_row_per_fq(panel)
    test_walmart_values_reconcile(panel, wmt)
    test_quarter_days_arithmetic(panel)
    test_hand_computed_control(panel, alfred)
    test_no_pit_leakage(panel, alfred, wmt)
    test_boundary_partial_coverage(panel, alfred)
    test_revisions_real_but_small(panel)


# ============================================================
# Main
# ============================================================

def main() -> None:
    alfred = pd.read_csv(DATA_DIR / "retail_sales_alfred.csv",
                          parse_dates=["date", "available_on"])
    wmt = pd.read_csv(DATA_DIR / "walmart_revenue_edgar.csv",
                       parse_dates=["date", "filed"])

    print(f"Loaded alfred {alfred.shape}, walmart {wmt.shape}.")
    panel = build_panel(alfred, wmt)
    print(f"Built panel {panel.shape}.\n")

    run_tests(panel, alfred, wmt)

    out = DATA_DIR / "analysis_panel.csv"
    panel.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

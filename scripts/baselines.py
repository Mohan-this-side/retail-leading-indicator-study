"""baselines.py - three Walmart-revenue baselines, walk-forward, one-step-ahead.

Baselines (revenue only; no retail signal used here):
  naive      : y_hat[t] = y[t-1]
  snaive     : y_hat[t] = y[t-4]
  yoy_drift  : y_hat[t] = y[t-4] * (y[t-1] / y[t-5])

Walk-forward:
  - expanding window starting when training history >= 5 years (20 quarters)
  - one step ahead
  - eval rows exclude partial_coverage; training history keeps them
    (revenue is fine on those rows; only the retail aggregate is partial)

MASE convention:
  - Single denominator, computed once on the initial training window
    (rows 0..START-1) as the in-sample seasonal-naive MAE. Walk-forward
    MASE is then mean(|error_t|) / that constant scale. MASE < 1 means we
    beat seasonal-naive on the initial training data.

Output:
  - prints overall table, then pre/post-COVID split (drops calendar 2020)
  - writes data/baseline_predictions.csv for downstream use
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

START = 20  # require >= 5 years of training history before first eval


def compute_baselines(panel: pd.DataFrame) -> pd.DataFrame:
    """Return a per-row predictions DataFrame for eval rows only."""
    panel = panel.sort_values("q_end").reset_index(drop=True)
    y = panel["walmart_value"].to_numpy()

    rows = []
    for t in range(START, len(panel)):
        if panel.loc[t, "partial_coverage"]:
            continue  # skip eval on partial-coverage rows
        rows.append({
            "fiscal_year": int(panel.loc[t, "fiscal_year"]),
            "fiscal_quarter": int(panel.loc[t, "fiscal_quarter"]),
            "q_end": panel.loc[t, "q_end"],
            "y_true": y[t],
            "naive": y[t - 1],
            "snaive": y[t - 4],
            "yoy_drift": y[t - 4] * (y[t - 1] / y[t - 5]),
        })
    return pd.DataFrame(rows)


def metrics(y_true: np.ndarray, y_hat: np.ndarray, mase_scale: float) -> dict:
    err = y_true - y_hat
    return {
        "MAE_B":   float(np.mean(np.abs(err)) / 1e9),
        "RMSE_B":  float(np.sqrt(np.mean(err ** 2)) / 1e9),
        "MAPE_pct": float(np.mean(np.abs(err / y_true)) * 100),
        "MASE":    float(np.mean(np.abs(err)) / mase_scale),
    }


def metric_table(preds: pd.DataFrame, mase_scale: float,
                 baselines=("naive", "snaive", "yoy_drift")) -> pd.DataFrame:
    y = preds["y_true"].to_numpy()
    rows = []
    for b in baselines:
        m = metrics(y, preds[b].to_numpy(), mase_scale)
        m = {"baseline": b, **m}
        rows.append(m)
    return pd.DataFrame(rows).set_index("baseline")


def print_table(title: str, df: pd.DataFrame, n: int) -> None:
    print(f"\n{title} (N={n})")
    print("-" * len(title))
    fmt = df.copy()
    fmt["MAE_B"] = fmt["MAE_B"].map(lambda x: f"{x:6.2f}")
    fmt["RMSE_B"] = fmt["RMSE_B"].map(lambda x: f"{x:6.2f}")
    fmt["MAPE_pct"] = fmt["MAPE_pct"].map(lambda x: f"{x:5.2f}")
    fmt["MASE"] = fmt["MASE"].map(lambda x: f"{x:5.3f}")
    print(fmt.to_string())


def main() -> None:
    panel = pd.read_csv(DATA_DIR / "analysis_panel.csv",
                        parse_dates=["q_end", "q_start", "walmart_filed"])
    panel = panel.sort_values("q_end").reset_index(drop=True)
    y = panel["walmart_value"].to_numpy()

    # MASE denominator: in-sample seasonal-naive MAE on the initial training
    # window (rows 0..START-1). Single scale for all eval rows.
    init = y[:START]
    mase_scale = float(np.mean(np.abs(init[4:] - init[:-4])))
    print(f"Initial training window: rows 0..{START-1} "
          f"(through {panel.loc[START-1, 'q_end'].date()})")
    print(f"MASE scale (in-sample seasonal-naive MAE on initial training) "
          f"= ${mase_scale/1e9:.3f}B")

    preds = compute_baselines(panel)
    preds["era"] = "in_2020"
    preds.loc[preds["q_end"] < "2020-01-01", "era"] = "pre"
    preds.loc[preds["q_end"] > "2020-12-31", "era"] = "post"

    # Sanity: first eval row should match the formulas exactly.
    first = preds.iloc[0]
    t = START
    assert abs(first["naive"] - y[t - 1]) < 1
    assert abs(first["snaive"] - y[t - 4]) < 1
    assert abs(first["yoy_drift"] - y[t - 4] * (y[t - 1] / y[t - 5])) < 1
    print(f"\nFirst eval row: FY{first['fiscal_year']} Q{first['fiscal_quarter']} "
          f"({first['q_end'].date()})")
    print(f"Last  eval row: FY{preds.iloc[-1]['fiscal_year']} "
          f"Q{preds.iloc[-1]['fiscal_quarter']} "
          f"({preds.iloc[-1]['q_end'].date()})")
    print(f"Eval rows: {len(preds)} "
          f"(pre={int((preds['era']=='pre').sum())}, "
          f"in_2020={int((preds['era']=='in_2020').sum())}, "
          f"post={int((preds['era']=='post').sum())})")

    overall = metric_table(preds, mase_scale)
    print_table("OVERALL", overall, n=len(preds))

    pre = preds[preds["era"] == "pre"]
    post = preds[preds["era"] == "post"]
    print_table("PRE-COVID (q_end < 2020-01-01)", metric_table(pre, mase_scale),
                n=len(pre))
    print_table("POST-COVID (q_end > 2020-12-31)", metric_table(post, mase_scale),
                n=len(post))

    out = DATA_DIR / "baseline_predictions.csv"
    preds.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

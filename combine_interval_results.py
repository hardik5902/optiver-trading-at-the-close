"""
Combine the per-stock result CSVs already produced by run_optiver_backtest.py
at each snapshot interval (optiver_backtest_results_{10,60,120,180,240,300}s.csv)
into one aggregate comparison table, without re-running any backtests.

Usage:
  python combine_interval_results.py
"""

import pandas as pd

INTERVAL_FILES = {
    10: "optiver_backtest_results_10s.csv",
    60: "optiver_backtest_results_60s.csv",
    120: "optiver_backtest_results_120s.csv",
    180: "optiver_backtest_results_180s.csv",
    240: "optiver_backtest_results_240s.csv",
    300: "optiver_backtest_results_300s.csv",
}
LABELS = {10: "10s", 60: "1min", 120: "2min", 180: "3min", 240: "4min", 300: "5min"}


def summarize(path: str, interval_s: int) -> dict:
    s = pd.read_csv(path)
    return {
        "interval_s": interval_s,
        "label": LABELS[interval_s],
        "n_stocks": len(s),
        "avg_rows_per_stock": s["n_rows"].mean(),
        "sum_pnl": s["total_pnl"].sum(),
        "mean_pnl": s["total_pnl"].mean(),
        "pct_profitable": (s["total_pnl"] > 0).mean(),
        "mean_sharpe": s["sharpe"].mean(),
        "worst_max_dd": s["max_dd"].min(),
        "mean_fill_rate": s["fill_rate"].mean(),
    }


if __name__ == "__main__":
    rows = [summarize(path, interval_s) for interval_s, path in INTERVAL_FILES.items()]
    overview = pd.DataFrame(rows)
    overview.to_csv("interval_comparison.csv", index=False)
    print(overview.to_string(index=False))
    print("\nSaved interval_comparison.csv")

"""
Compare the MarketMaking strategy's aggregate performance across snapshot
cadences: 10s (native), and 1/2/3/4/5 minutes. Coarser cadences mean quotes
rest longer before being refreshed -- extends the 10s-vs-60s comparison
across a wider range to see where (if anywhere) performance degrades or
breaks down.

Loads train.csv once and reuses it across all interval settings, instead
of re-reading the 640MB file six times.

Usage:
  python compare_intervals.py --data train.csv
  python compare_intervals.py --data train.csv --limit 20   # smoke test
"""

import argparse
import time

import numpy as np
import pandas as pd

from backtest import run_backtest, BacktestConfig
from prepare_data import USE_COLS
from run_optiver_backtest import prep_stock

INTERVALS_S = [10, 60, 120, 180, 240, 300]
INTERVAL_LABELS = {10: "10s", 60: "1min", 120: "2min", 180: "3min", 240: "4min", 300: "5min"}


def run_for_interval(df: pd.DataFrame, all_ids, interval_s: int) -> pd.DataFrame:
    rows = []
    for sid in all_ids:
        sub = prep_stock(df, sid, interval_s)
        if len(sub) < 10:
            continue
        cfg = BacktestConfig()
        res, price_increment = run_backtest(sub, cfg)

        pnl = res["pnl"].values
        returns = np.diff(pnl)
        sharpe = 0.0
        if returns.std() > 0:
            sharpe = returns.mean() / returns.std() * np.sqrt(len(res))
        running_max = np.maximum.accumulate(pnl)
        max_dd = (pnl - running_max).min()

        rows.append({
            "stock_id": sid, "n_rows": len(res),
            "total_pnl": pnl[-1], "sharpe": sharpe, "max_dd": max_dd,
            "fill_rate": (res["fills"] > 0).mean(),
        })
    return pd.DataFrame(rows)


def summarize(summary: pd.DataFrame, interval_s: int) -> dict:
    return {
        "interval_s": interval_s,
        "label": INTERVAL_LABELS.get(interval_s, f"{interval_s}s"),
        "n_stocks": len(summary),
        "avg_rows_per_stock": summary["n_rows"].mean(),
        "sum_pnl": summary["total_pnl"].sum(),
        "mean_pnl": summary["total_pnl"].mean(),
        "pct_profitable": (summary["total_pnl"] > 0).mean(),
        "mean_sharpe": summary["sharpe"].mean(),
        "worst_max_dd": summary["max_dd"].min(),
        "mean_fill_rate": summary["fill_rate"].mean(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="train.csv")
    p.add_argument("--limit", type=int, default=None, help="Only run the first N stock_ids (smoke test)")
    p.add_argument("--out", default="interval_comparison.csv")
    args = p.parse_args()

    print(f"Loading {args.data} once for all interval comparisons...")
    df = pd.read_csv(args.data, usecols=USE_COLS)
    all_ids = sorted(df["stock_id"].unique())
    if args.limit is not None:
        all_ids = all_ids[:args.limit]

    overview_rows = []
    for interval_s in INTERVALS_S:
        t0 = time.time()
        summary = run_for_interval(df, all_ids, interval_s)
        elapsed = time.time() - t0
        row = summarize(summary, interval_s)
        row["elapsed_s"] = elapsed
        overview_rows.append(row)
        print(f"  {row['label']:>5}: sum_pnl={row['sum_pnl']:>12,.2f}  "
              f"mean_sharpe={row['mean_sharpe']:>6.2f}  "
              f"pct_profitable={row['pct_profitable']:>6.1%}  "
              f"mean_fill_rate={row['mean_fill_rate']:>6.1%}  "
              f"({elapsed:.0f}s)")

    overview = pd.DataFrame(overview_rows)
    overview.to_csv(args.out, index=False)
    print(f"\nSaved comparison to {args.out}")
    print(overview.to_string(index=False))

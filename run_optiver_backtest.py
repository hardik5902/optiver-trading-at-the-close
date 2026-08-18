"""
Adapter: run backtest.py's MarketMaking strategy against the Optiver
"Trading at the Close" dataset (train.csv).

train.csv is NOT a single continuous order-book stream — it's 200 stocks x
481 auction days, single-level bid/ask (no L2/L3), interleaved by row. To
reuse backtest.py's run_backtest() (which assumes one continuous instrument
with persistent position/cash), we run it once per stock_id, concatenating
that stock's days in (date_id, seconds_in_bucket) order, then aggregate the
per-stock results. See prepare_data.py for the single-stock version of this
same slicing logic (useful if you just want one CSV to feed backtest.py
directly).

Usage:
  python run_optiver_backtest.py --data train.csv                 # all 200 stocks
  python run_optiver_backtest.py --data train.csv --stock-id 0     # single stock
  python run_optiver_backtest.py --data train.csv --limit 20       # first 20 stocks (smoke test)
"""

import argparse
import time

import numpy as np
import pandas as pd

from backtest import run_backtest, BacktestConfig
from prepare_data import USE_COLS, RENAME, NATIVE_INTERVAL_S, resample_snapshots


def prep_stock(df: pd.DataFrame, stock_id: int, interval_s: int = NATIVE_INTERVAL_S) -> pd.DataFrame:
    sub = df[df["stock_id"] == stock_id].sort_values(["date_id", "seconds_in_bucket"])
    sub = sub.rename(columns=RENAME).dropna(
        subset=["bid_px_1", "ask_px_1", "bid_vol_1", "ask_vol_1"])
    sub = resample_snapshots(sub, interval_s)
    return sub.reset_index(drop=True)


def run_all(data_path: str, stock_ids=None, limit=None, interval_s: int = NATIVE_INTERVAL_S):
    print(f"Loading {data_path} ...")
    df = pd.read_csv(data_path, usecols=USE_COLS)

    all_ids = sorted(df["stock_id"].unique())
    if stock_ids is not None:
        all_ids = [s for s in all_ids if s in stock_ids]
    if limit is not None:
        all_ids = all_ids[:limit]

    print(f"Running backtest for {len(all_ids)} stock(s) at {interval_s}s snapshot interval...")
    rows = []
    curves = {}
    t_start = time.time()

    for i, sid in enumerate(all_ids):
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
            "stock_id": sid, "n_rows": len(res), "price_increment": price_increment,
            "total_pnl": pnl[-1], "sharpe": sharpe, "max_dd": max_dd,
            "fill_rate": (res["fills"] > 0).mean(),
            "avg_abs_position": res["position"].abs().mean(),
            "final_position": res["position"].iloc[-1],
        })
        curves[sid] = pnl

        if (i + 1) % 10 == 0 or (i + 1) == len(all_ids):
            elapsed = time.time() - t_start
            print(f"  [{i+1}/{len(all_ids)}] stock {sid}: "
                  f"pnl={pnl[-1]:.2f}  ({elapsed:.0f}s elapsed)")

    summary = pd.DataFrame(rows)
    return summary, curves


def report(summary: pd.DataFrame):
    print("=" * 60)
    print("AGGREGATE OPTIVER BACKTEST REPORT")
    print("=" * 60)
    print(f"Stocks backtested     : {len(summary)}")
    print(f"Total rows processed  : {summary['n_rows'].sum():,}")
    print(f"Sum of total PnL      : {summary['total_pnl'].sum():,.2f}")
    print(f"Mean PnL / stock      : {summary['total_pnl'].mean():,.2f}")
    print(f"Median PnL / stock    : {summary['total_pnl'].median():,.2f}")
    print(f"Stocks profitable     : {(summary['total_pnl'] > 0).mean():.1%}")
    print(f"Mean Sharpe           : {summary['sharpe'].mean():.2f}")
    print(f"Worst max drawdown    : {summary['max_dd'].min():,.2f}")
    print(f"Mean fill rate        : {summary['fill_rate'].mean():.1%}")
    print(f"Best stock            : {summary.loc[summary['total_pnl'].idxmax(), 'stock_id']} "
          f"(pnl={summary['total_pnl'].max():.2f})")
    print(f"Worst stock           : {summary.loc[summary['total_pnl'].idxmin(), 'stock_id']} "
          f"(pnl={summary['total_pnl'].min():.2f})")
    print("=" * 60)


def plot_aggregate(curves: dict, out="optiver_equity_curve.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    min_len = min(len(c) for c in curves.values())
    stacked = np.stack([c[:min_len] for c in curves.values()])
    total_curve = stacked.sum(axis=0)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(total_curve)
    ax.set_title(f"Aggregate equity curve, summed across {len(curves)} stocks "
                 f"(common length {min_len})")
    ax.set_xlabel("Snapshot")
    ax.set_ylabel("Total PnL")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print(f"Saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="train.csv")
    p.add_argument("--stock-id", type=int, default=None, help="Run a single stock_id only")
    p.add_argument("--limit", type=int, default=None, help="Only run the first N stock_ids (smoke test)")
    p.add_argument("--interval-s", type=int, default=NATIVE_INTERVAL_S,
                   help="Snapshot cadence in seconds (10 = native resolution, 60 = 1-minute snapshots)")
    p.add_argument("--out", default="optiver_backtest_results.csv")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    stock_ids = [args.stock_id] if args.stock_id is not None else None
    summary, curves = run_all(args.data, stock_ids=stock_ids, limit=args.limit, interval_s=args.interval_s)
    summary.to_csv(args.out, index=False)
    print(f"Per-stock results saved to {args.out}")
    report(summary)
    if args.plot:
        plot_aggregate(curves)

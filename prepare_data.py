"""
Optiver data preparation — slice train.csv / test.csv into single-instrument
order-book CSVs that backtest.py can replay directly.

train.csv (and example_test_files/test.csv) hold 200 stocks x ~481 auction
days interleaved in one file, single-level bid/ask, plus auction-specific
fields backtest.py doesn't use (imbalance_size, reference_price, wap, ...).
backtest.py's run_backtest() assumes ONE continuous instrument with a
persistent position/cash state, so this script pulls out one stock_id,
sorts it into (date_id, seconds_in_bucket) order, and renames columns to
the schema backtest.py expects:
  bid_price -> bid_px_1, bid_size -> bid_vol_1
  ask_price -> ask_px_1, ask_size -> ask_vol_1

Usage:
  python prepare_data.py --stock-id 0 --out stock0_book.csv
  python backtest.py --data stock0_book.csv --plot

To backtest every stock at once instead of one at a time, use
run_optiver_backtest.py directly.
"""

import argparse

import pandas as pd

USE_COLS = ["stock_id", "date_id", "seconds_in_bucket",
            "bid_price", "bid_size", "ask_price", "ask_size"]
RENAME = {"bid_price": "bid_px_1", "bid_size": "bid_vol_1",
          "ask_price": "ask_px_1", "ask_size": "ask_vol_1"}
NATIVE_INTERVAL_S = 10  # Optiver's own snapshot cadence — can't go finer than this


def resample_snapshots(sub: pd.DataFrame, interval_s: int) -> pd.DataFrame:
    """
    Coarsen to one snapshot every interval_s seconds by keeping the LAST
    row in each (date_id, bucket) window — i.e. the most recent quote
    known as of that point, same idea as prepare_wrds_data.py's resampling.
    No-op at or below the data's native 10s resolution. Requires `sub` to
    already be sorted by (date_id, seconds_in_bucket).
    """
    if interval_s <= NATIVE_INTERVAL_S:
        return sub.reset_index(drop=True)
    bucket = sub["seconds_in_bucket"] // interval_s
    out = sub.assign(_bucket=bucket).drop_duplicates(subset=["date_id", "_bucket"], keep="last")
    return out.drop(columns="_bucket").reset_index(drop=True)


def prepare(data_path: str, stock_id: int, date_start=None, date_end=None,
            interval_s: int = NATIVE_INTERVAL_S) -> pd.DataFrame:
    df = pd.read_csv(data_path, usecols=USE_COLS)
    sub = df[df["stock_id"] == stock_id]
    if date_start is not None:
        sub = sub[sub["date_id"] >= date_start]
    if date_end is not None:
        sub = sub[sub["date_id"] <= date_end]

    sub = sub.sort_values(["date_id", "seconds_in_bucket"])
    sub = sub.rename(columns=RENAME).dropna(
        subset=["bid_px_1", "ask_px_1", "bid_vol_1", "ask_vol_1"])
    sub = resample_snapshots(sub, interval_s)
    return sub.reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="train.csv")
    p.add_argument("--stock-id", type=int, required=True)
    p.add_argument("--date-start", type=int, default=None, help="Inclusive date_id lower bound")
    p.add_argument("--date-end", type=int, default=None, help="Inclusive date_id upper bound")
    p.add_argument("--interval-s", type=int, default=NATIVE_INTERVAL_S,
                   help="Snapshot cadence in seconds (10 = native resolution, 60 = 1-minute snapshots)")
    p.add_argument("--out", default="book_data.csv")
    args = p.parse_args()

    out = prepare(args.data, args.stock_id, args.date_start, args.date_end, args.interval_s)
    out.to_csv(args.out, index=False)
    print(f"stock_id={args.stock_id}: {len(out)} rows -> {args.out} (interval={args.interval_s}s)")

"""
Event-driven market making backtester (equity / auction microstructure).

Replays recorded order book snapshots (from prepare_data.py, or any CSV in
the same schema) against the MarketMaking strategy and produces a full
performance report.

Fill model (conservative, avoids the classic MM backtest sins):
  - Your bid fills only if the market's best ASK trades AT OR BELOW your bid
    (i.e. price moved through you), plus a probabilistic fill when the best
    bid touches your price (queue position penalty).
  - One-snapshot latency: quotes computed on snapshot t execute against
    snapshot t+1. Never fill against the same snapshot you quoted on.
  - Fees + maker rebates configurable.

Usage:
  python prepare_data.py --stock-id 0 --out stock0_book.csv
  python backtest.py --data stock0_book.csv
  python backtest.py --data stock0_book.csv --plot   (saves equity_curve.png)

For a full run across every stock in the Optiver dataset at once, use
run_optiver_backtest.py instead of this file directly.
"""

import argparse
import numpy as np
import pandas as pd
from collections import deque

from mm_with_inventory_risk import (
    calculate_microprice, MarketMaking, inventory_aware_volume_limit,
)


# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
class BacktestConfig:
    position_limit = 5000      # sized for equity share counts, not crypto lot sizes
    max_post_volume = 250
    maker_fee = -0.0001        # negative = rebate (e.g. -1 bps); use 0.0002 for taker-ish venues
    touch_fill_prob = 0.25     # prob of fill when price only TOUCHES your quote (queue penalty)
    product_data = {
        "base_spread": None,           # set from data: 2 * median spread
        "inventory_risk_factor": 0.8,
        "history_window_size": 50,
        "volatility_factor": 1.0,
        "imbalance_factor": 0.3,
        "max_tick_deviation": 5,
    }


# ---------------------------------------------------------------------
# Core loop
# ---------------------------------------------------------------------
def run_backtest(df: pd.DataFrame, cfg: BacktestConfig, seed: int = 0):
    rng = np.random.default_rng(seed)

    # Smallest meaningful price step, derived from the market's own spread.
    # No discrete exchange tick grid is assumed here (that assumption is
    # what broke this on continuous-price equity data: inferring "tick size"
    # from the smallest observed float gap just picks up rounding noise).
    med_spread = float((df["ask_px_1"] - df["bid_px_1"]).median())
    price_increment = med_spread / 4.0
    cfg.product_data["base_spread"] = 2 * med_spread

    history = deque(maxlen=1000)
    position = 0
    cash = 0.0
    records = []
    my_bid = my_ask = None
    bid_post = ask_post = 0

    for t in range(len(df)):
        row = df.iloc[t]
        bid_px, ask_px = float(row["bid_px_1"]), float(row["ask_px_1"])
        bid_vol, ask_vol = float(row["bid_vol_1"]), float(row["ask_vol_1"])

        micro = calculate_microprice(bid_px, ask_px, bid_vol, ask_vol)
        history.append(micro)

        # ---- 1. Execute LAST period's quotes against THIS snapshot ----
        fills = 0
        if my_bid is not None:
            # Aggressive sellers crossed to (or through) our bid
            if ask_px <= my_bid and bid_post > 0:
                qty = min(bid_post, ask_vol)
                position += qty
                cash -= qty * my_bid
                cash -= abs(qty * my_bid) * cfg.maker_fee
                fills += 1
            # Best bid touched our level: probabilistic (queue position)
            elif bid_px >= my_bid and bid_post > 0 and rng.random() < cfg.touch_fill_prob:
                qty = min(bid_post, max(1, int(bid_vol * 0.1)))
                position += qty
                cash -= qty * my_bid
                cash -= abs(qty * my_bid) * cfg.maker_fee
                fills += 1

            if bid_px >= my_ask and ask_post > 0:
                qty = min(ask_post, bid_vol)
                position -= qty
                cash += qty * my_ask
                cash -= abs(qty * my_ask) * cfg.maker_fee
                fills += 1
            elif ask_px <= my_ask and ask_post > 0 and rng.random() < cfg.touch_fill_prob:
                qty = min(ask_post, max(1, int(ask_vol * 0.1)))
                position -= qty
                cash += qty * my_ask
                cash -= abs(qty * my_ask) * cfg.maker_fee
                fills += 1

        # ---- 2. Compute NEW quotes on this snapshot (used next period) ----
        my_bid, my_ask = MarketMaking(
            micro, position, cfg.position_limit, history, cfg.product_data,
            ask_volume=ask_vol, bid_volume=bid_vol, price_increment=price_increment)

        bid_post, ask_post = inventory_aware_volume_limit(
            position, cfg.position_limit, bid_vol, ask_vol, cfg.max_post_volume)

        pnl = cash + position * micro
        records.append({
            "t": t, "microprice": micro, "my_bid": my_bid, "my_ask": my_ask,
            "position": position, "pnl": pnl, "fills": fills,
            "spread_quoted": my_ask - my_bid, "mkt_spread": ask_px - bid_px,
        })

    return pd.DataFrame(records), price_increment


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def report(res: pd.DataFrame, price_increment: float, periods_per_year: float = None):
    pnl = res["pnl"].values
    returns = np.diff(pnl)
    total_pnl = pnl[-1]

    sharpe = 0.0
    sharpe_label = "Sharpe (per-run, not annualized)"
    if returns.std() > 0:
        if periods_per_year:
            sharpe = returns.mean() / returns.std() * np.sqrt(periods_per_year)
            sharpe_label = "Sharpe (annualized)"
        else:
            sharpe = returns.mean() / returns.std() * np.sqrt(len(returns))

    running_max = np.maximum.accumulate(pnl)
    drawdown = pnl - running_max
    max_dd = drawdown.min()

    fill_rate = (res["fills"] > 0).mean()

    print("=" * 48)
    print("BACKTEST REPORT")
    print("=" * 48)
    print(f"Snapshots            : {len(res)}")
    print(f"Price increment      : {price_increment}")
    print(f"Total PnL            : {total_pnl:,.2f}")
    print(f"{sharpe_label}: {sharpe:.2f}")
    print(f"Max drawdown         : {max_dd:,.2f}")
    print(f"Fill rate (per snap) : {fill_rate:.1%}")
    print(f"Avg |position|       : {res['position'].abs().mean():.1f}")
    print(f"Max |position|       : {res['position'].abs().max()}")
    print(f"Final position       : {res['position'].iloc[-1]}")
    print(f"Avg quoted spread    : {res['spread_quoted'].mean():.6f} "
          f"(mkt: {res['mkt_spread'].mean():.6f})")
    print("=" * 48)


def plot(res: pd.DataFrame, out="equity_curve.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(res["t"], res["pnl"]); axes[0].set_ylabel("PnL")
    axes[0].set_title("Equity curve")
    axes[1].plot(res["t"], res["position"], color="tab:orange")
    axes[1].axhline(0, color="gray", lw=0.5); axes[1].set_ylabel("Position")
    axes[2].plot(res["t"], res["microprice"], color="tab:green", lw=0.7)
    axes[2].plot(res["t"], res["my_bid"], color="tab:blue", lw=0.4, alpha=0.6)
    axes[2].plot(res["t"], res["my_ask"], color="tab:red", lw=0.4, alpha=0.6)
    axes[2].set_ylabel("Price"); axes[2].set_xlabel("Snapshot")
    plt.tight_layout(); plt.savefig(out, dpi=120)
    print(f"Saved {out}")


# ---------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="CSV from prepare_data.py (or matching schema)")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--periods-per-year", type=float, default=None,
                   help="If set, annualize Sharpe using this many snapshots/year. "
                        "Omit for a raw, non-annualized per-run Sharpe.")
    args = p.parse_args()

    df = pd.read_csv(args.data)
    cfg = BacktestConfig()
    res, price_increment = run_backtest(df, cfg)
    report(res, price_increment, periods_per_year=args.periods_per_year)
    if args.plot:
        plot(res)

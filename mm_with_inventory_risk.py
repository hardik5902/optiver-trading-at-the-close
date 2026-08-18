"""
Market Making with Inventory Risk — complete implementation
  - microprice calculation
  - volatility calculation (rolling log-returns)
  - order imbalance calculation
  - inventory risk (Avellaneda-Stoikov style quadratic skew)
  - inventory_aware_volume_limit
  - MarketMaking (main quoting function)
  - simple simulation harness to demo it end-to-end

Asset-agnostic: nothing here assumes a discrete exchange tick grid or a
24/7 market. The caller derives `price_increment` from the instrument's own
observed spread (see backtest.py), rather than passing in a fixed tick size.
"""

import numpy as np
from collections import deque

# =========================================================
# 1. Microprice
# =========================================================
def calculate_microprice(bid_price: float, ask_price: float,
                         bid_volume: float, ask_volume: float) -> float:
    """
    Stoikov microprice: volume-weighted mid, weighting each side's price
    by the OPPOSITE side's volume. Large bid volume -> price likely to
    tick up -> microprice sits closer to the ask.
    """
    total = bid_volume + ask_volume
    if total <= 0:
        return (bid_price + ask_price) / 2.0
    return (bid_price * ask_volume + ask_price * bid_volume) / total


# =========================================================
# 2. Volatility (rolling std of log-returns, in price units)
# =========================================================
def volatility_calculation(history_microprices, window_size: int) -> float:
    if history_microprices is None or len(history_microprices) < 2:
        return 0.0
    recent = list(history_microprices)[-window_size:]
    if len(recent) < 2:
        return 0.0
    prices = np.asarray(recent, dtype=float)
    if np.any(prices <= 0):
        returns = np.diff(prices)                     # fall back to raw diffs
        return float(np.std(returns))
    log_returns = np.diff(np.log(prices))
    return float(np.std(log_returns) * prices[-1])    # scale to price units


# =========================================================
# 3. Order imbalance (signed, scaled to price units)
# =========================================================
def order_imbalance_calculation(ask_volume: float, bid_volume: float,
                                price_increment: float) -> float:
    """
    (bid_vol - ask_vol) / total in [-1, 1], scaled by price_increment.
    Positive -> bid pressure -> shift both quotes up.
    """
    total = bid_volume + ask_volume
    if total <= 0:
        return 0.0
    return ((bid_volume - ask_volume) / total) * price_increment


# =========================================================
# 4. Inventory risk (quadratic penalty toward position limit)
# =========================================================
def calculate_inventory_risk(current_position: int, inventory_risk_factor: float,
                             position_limit: int, price_increment: float) -> float:
    """
    Returns a POSITIVE skew magnitude in price units.
    Direction is applied by the caller:
      long  (q > 0): shift both quotes DOWN  (unload inventory)
      short (q < 0): shift both quotes UP    (buy back)
    Quadratic in |q|/limit so the skew accelerates near the limit.
    Set inventory_risk_factor = 0 for flat/mean-reverting markets.
    """
    if position_limit == 0 or inventory_risk_factor == 0:
        return 0.0
    position_ratio = min(abs(current_position) / position_limit, 1.0)
    return inventory_risk_factor * (position_ratio ** 2) * price_increment


# =========================================================
# 5. Inventory-aware volume limits
# =========================================================
def inventory_aware_volume_limit(current_position: int, position_limit: int,
                                 market_bid_volume: float, market_ask_volume: float,
                                 max_post_volume: float):
    """
    Cap posted size on each side by remaining room to the position limit
    and by available market volume.
      bid fills INCREASE position  -> capacity = limit - position
      ask fills DECREASE position  -> capacity = limit + position
    """
    bid_capacity = max(position_limit - current_position, 0)
    ask_capacity = max(position_limit + current_position, 0)

    bid_volume_post = min(bid_capacity, market_bid_volume, max_post_volume)
    ask_volume_post = min(ask_capacity, market_ask_volume, max_post_volume)

    return bid_volume_post, ask_volume_post


# =========================================================
# 6. Main quoting function
# =========================================================
def MarketMaking(microprice: float, current_position: int, position_limit: int,
                 history_microprices: list, product_data: dict,
                 ask_volume: float, bid_volume: float, price_increment: float):
    """
    Returns (bid_price, ask_price) rounded to the price-increment grid.
    """
    inventory_risk = calculate_inventory_risk(
        current_position, product_data["inventory_risk_factor"],
        position_limit, price_increment)

    base_spread = product_data["base_spread"]

    volatility = volatility_calculation(
        history_microprices, product_data["history_window_size"]
    ) * product_data["volatility_factor"]

    order_imbalance = order_imbalance_calculation(
        ask_volume, bid_volume, price_increment
    ) * product_data["imbalance_factor"]

    # Base quotes: symmetric spread + vol widening + imbalance shift
    ask_price = microprice + base_spread / 2 + volatility + order_imbalance
    bid_price = microprice - base_spread / 2 - volatility + order_imbalance

    # Inventory skew (reservation-price shift):
    # long -> lower both quotes; short -> raise both.
    # Make inventory_risk_factor = 0 if market is flat or mean-reverting.
    if current_position > 0:
        ask_price -= inventory_risk
        bid_price -= inventory_risk
    elif current_position < 0:
        ask_price += inventory_risk
        bid_price += inventory_risk
    # else: leave quotes unchanged

    # Sanity bounds so skew can never push quotes absurdly far
    max_deviation = product_data["max_tick_deviation"] * price_increment

    # Ask bounded to [microprice - 1 increment, microprice + max_deviation]
    ask_price = max(ask_price, microprice - price_increment)
    ask_price = min(ask_price, microprice + max_deviation)

    # Bid bounded to [microprice - max_deviation, microprice + 1 increment]
    bid_price = max(bid_price, microprice - max_deviation)
    bid_price = min(bid_price, microprice + price_increment)

    # Never let the book cross / spread collapse below one increment
    min_spread = price_increment
    if bid_price >= ask_price - min_spread:
        bid_price = microprice - min_spread / 2
        ask_price = microprice + min_spread / 2

    # Snap to the price-increment grid
    round_ask = round(ask_price / price_increment) * price_increment
    round_bid = round(bid_price / price_increment) * price_increment

    # If rounding collapsed the spread, force one-increment separation
    if round_bid >= round_ask:
        round_bid = round_ask - price_increment

    return round_bid, round_ask


# =========================================================
# 7. Demo / simulation harness
# =========================================================
def run_demo(n_steps: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)

    price_increment = 0.5
    position_limit = 100
    max_post_volume = 20

    product_data = {
        "base_spread": 2 * price_increment,      # 1.0
        "inventory_risk_factor": 0.8,      # 0 for mean-reverting markets
        "history_window_size": 50,
        "volatility_factor": 1.0,
        "imbalance_factor": 0.3,
        "max_tick_deviation": 5,
    }

    # Simulated market state
    true_mid = 100.0
    history_microprices = deque(maxlen=500)
    current_position = 0
    cash = 0.0

    print(f"{'t':>4} {'micro':>8} {'bid':>7} {'ask':>7} {'pos':>5} "
          f"{'bidV':>5} {'askV':>5} {'pnl':>9}")
    print("-" * 55)

    for t in range(n_steps):
        # --- simulate a random-walk market with noisy book volumes ---
        true_mid += rng.normal(0, 0.15)
        half_spread = price_increment * rng.integers(1, 3)
        mkt_bid = true_mid - half_spread
        mkt_ask = true_mid + half_spread
        mkt_bid_vol = float(rng.integers(5, 100))
        mkt_ask_vol = float(rng.integers(5, 100))

        microprice = calculate_microprice(mkt_bid, mkt_ask, mkt_bid_vol, mkt_ask_vol)
        history_microprices.append(microprice)

        # --- our quotes ---
        my_bid, my_ask = MarketMaking(
            microprice, current_position, position_limit,
            history_microprices, product_data,
            ask_volume=mkt_ask_vol, bid_volume=mkt_bid_vol, price_increment=price_increment)

        bid_post, ask_post = inventory_aware_volume_limit(
            current_position, position_limit,
            mkt_bid_vol, mkt_ask_vol, max_post_volume)

        # --- naive fill model: fill if market trades through our quote ---
        trade_px = true_mid + rng.normal(0, 0.6)
        if trade_px <= my_bid and bid_post > 0:          # we get lifted on bid
            fill = min(bid_post, rng.integers(1, 10))
            current_position += fill
            cash -= fill * my_bid
        elif trade_px >= my_ask and ask_post > 0:        # we get hit on ask
            fill = min(ask_post, rng.integers(1, 10))
            current_position -= fill
            cash += fill * my_ask

        pnl = cash + current_position * microprice

        if t % 20 == 0:
            print(f"{t:>4} {microprice:>8.2f} {my_bid:>7.2f} {my_ask:>7.2f} "
                  f"{current_position:>5} {bid_post:>5.0f} {ask_post:>5.0f} "
                  f"{pnl:>9.2f}")

    print("-" * 55)
    print(f"Final position: {current_position}, "
          f"marked-to-market PnL: {cash + current_position * microprice:.2f}")


if __name__ == "__main__":
    run_demo()

"""
Download NASDAQ's public ITCH 5.0 raw order-by-order feed for Jan 30, 2020,
and stream-parse it directly into L1 (best bid/ask) snapshots for one or
more target tickers -- WITHOUT ever materializing the full decompressed
file (~13GB) or the full multi-stock CSV dump (~16GB) that cedardb's
reference parser produces (see https://github.com/cedardb/examples,
nasdaq/parser/parser.py, which this reuses the exact byte-level message
layout from). This machine has limited disk (~28GB free) and RAM (a few
GB free), so the .gz is read in chunks and full order-book state is kept
only for the tickers actually requested -- everything else is skipped
after a cheap 2-byte stockId check.

Order book reconstruction: ITCH is an L3 (order-by-order) feed. We replay
Add/Execute/Cancel/Delete/Replace messages in timestamp order, maintaining
each live order's (side, price, remaining_qty) plus an aggregate size per
price level, and emit a new L1 snapshot (best bid/ask price+size) whenever
a target stock's book changes.

Source: https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/01302020.NASDAQ_ITCH50.gz

Usage:
  python nasdaq_itch_to_book.py --tickers AAPL,TSLA --outdir nasdaq_data
  python backtest.py --data nasdaq_data/AAPL_book.csv --plot
"""

import argparse
import gzip
import os
import struct
import time
import urllib.request

import pandas as pd

DOWNLOAD_URL = "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/01302020.NASDAQ_ITCH50.gz"

ORDER_ADD_ID = b'A'
ORDER_ADD_WITH_MPID_ID = b'F'
ORDER_EXECUTE_ID = b'E'
ORDER_EXECUTE_WITH_PRICE_ID = b'C'
ORDER_CANCEL_ID = b'X'
ORDER_DELETE_ID = b'D'
ORDER_REPLACE_ID = b'U'
STOCK_DIRECTORY_ID = b'R'

ORDER_TYPES = {ORDER_ADD_ID, ORDER_ADD_WITH_MPID_ID, ORDER_EXECUTE_ID,
               ORDER_EXECUTE_WITH_PRICE_ID, ORDER_CANCEL_ID, ORDER_DELETE_ID,
               ORDER_REPLACE_ID}


def download(out_path: str):
    if os.path.exists(out_path):
        print(f"Found existing {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB), skipping download.")
        return
    print(f"Downloading {DOWNLOAD_URL} -> {out_path} ...")
    t0 = time.time()

    def report(block_num, block_size, total_size):
        done = block_num * block_size
        if total_size > 0 and block_num % 2000 == 0:
            pct = min(done / total_size * 100, 100)
            print(f"  {done/1e9:.2f} / {total_size/1e9:.2f} GB ({pct:.1f}%)", flush=True)

    urllib.request.urlretrieve(DOWNLOAD_URL, out_path, reporthook=report)
    print(f"Download complete in {time.time()-t0:.0f}s.")


def stream_messages(gz_path: str, chunk_size: int = 32 * 1024 * 1024):
    """Yield raw message bytes (pkg[0] is the 1-byte type) from the .gz file,
    decompressing in bounded chunks so we never hold the full ~13GB
    decompressed stream in memory at once."""
    with gzip.open(gz_path, "rb") as f:
        buf = b""
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            buf += chunk
            offset = 0
            n = len(buf)
            while True:
                if n - offset < 2:
                    break
                (msg_len,) = struct.unpack("!H", buf[offset:offset + 2])
                if n - offset < 2 + msg_len:
                    break
                yield buf[offset + 2: offset + 2 + msg_len]
                offset += 2 + msg_len
            buf = buf[offset:]


class Book:
    __slots__ = ("bids", "asks", "orders")

    def __init__(self):
        self.bids = {}   # price -> aggregate remaining qty
        self.asks = {}
        self.orders = {}  # orderId -> [side, price, remaining_qty]

    def level_map(self, side):
        return self.bids if side == "BUY" else self.asks

    def add(self, order_id, side, price, qty):
        self.orders[order_id] = [side, price, qty]
        lv = self.level_map(side)
        lv[price] = lv.get(price, 0) + qty

    def reduce(self, order_id, qty):
        o = self.orders.get(order_id)
        if o is None:
            return
        side, price, remaining = o
        lv = self.level_map(side)
        new_level = lv.get(price, 0) - qty
        if new_level <= 0:
            lv.pop(price, None)
        else:
            lv[price] = new_level
        o[2] -= qty
        if o[2] <= 0:
            self.orders.pop(order_id, None)

    def remove_all(self, order_id):
        o = self.orders.pop(order_id, None)
        if o is None:
            return None
        side, price, remaining = o
        lv = self.level_map(side)
        new_level = lv.get(price, 0) - remaining
        if new_level <= 0:
            lv.pop(price, None)
        else:
            lv[price] = new_level
        return side, price, remaining

    def best(self):
        bid_px = max(self.bids) if self.bids else None
        ask_px = min(self.asks) if self.asks else None
        bid_sz = self.bids.get(bid_px) if bid_px is not None else None
        ask_sz = self.asks.get(ask_px) if ask_px is not None else None
        return bid_px, bid_sz, ask_px, ask_sz


def parse(gz_path: str, tickers: set, progress_every: int = 20_000_000):
    name_to_id = {}
    target_ids = {}       # stockId -> ticker
    books = {}             # stockId -> Book
    snapshots = {t: [] for t in tickers}

    msg_count = 0
    t0 = time.time()

    for pkg in stream_messages(gz_path):
        msg_count += 1
        if msg_count % progress_every == 0:
            print(f"  {msg_count/1e6:.0f}M messages parsed "
                  f"({time.time()-t0:.0f}s, {len(target_ids)}/{len(tickers)} tickers located)",
                  flush=True)

        mtype = pkg[0:1]

        if mtype == STOCK_DIRECTORY_ID:
            (stock_id,) = struct.unpack("!H", pkg[1:3])
            (name,) = struct.unpack("!8s", pkg[11:19])
            name = name.decode("ascii").strip()
            if name in tickers and stock_id not in target_ids:
                target_ids[stock_id] = name
                books[stock_id] = Book()
                print(f"  Located {name} -> stockId {stock_id}")
            continue

        if mtype not in ORDER_TYPES:
            continue

        (stock_id,) = struct.unpack("!H", pkg[1:3])
        if stock_id not in target_ids:
            continue

        (timestamp,) = struct.unpack("!6s", pkg[5:11])
        timestamp = int.from_bytes(timestamp, byteorder="big")
        book = books[stock_id]

        if mtype in (ORDER_ADD_ID, ORDER_ADD_WITH_MPID_ID):
            (order_id,) = struct.unpack("!Q", pkg[11:19])
            (side,) = struct.unpack("!c", pkg[19:20])
            (qty,) = struct.unpack("!I", pkg[20:24])
            (price,) = struct.unpack("!I", pkg[32:36])
            side = "BUY" if side == b'B' else "SELL"
            book.add(order_id, side, price / 10000, qty)

        elif mtype == ORDER_REPLACE_ID:
            (old_id,) = struct.unpack("!Q", pkg[11:19])
            (new_id,) = struct.unpack("!Q", pkg[19:27])
            (qty,) = struct.unpack("!I", pkg[27:31])
            (price,) = struct.unpack("!I", pkg[31:35])
            old = book.remove_all(old_id)
            if old is not None:
                side = old[0]
                book.add(new_id, side, price / 10000, qty)
            else:
                continue  # no prior state for this order; nothing to snapshot

        elif mtype == ORDER_EXECUTE_ID:
            (order_id,) = struct.unpack("!Q", pkg[11:19])
            (qty,) = struct.unpack("!I", pkg[19:23])
            book.reduce(order_id, qty)

        elif mtype == ORDER_EXECUTE_WITH_PRICE_ID:
            (order_id,) = struct.unpack("!Q", pkg[11:19])
            (qty,) = struct.unpack("!I", pkg[19:23])
            book.reduce(order_id, qty)

        elif mtype == ORDER_CANCEL_ID:
            (order_id,) = struct.unpack("!Q", pkg[11:19])
            (qty,) = struct.unpack("!I", pkg[19:23])
            book.reduce(order_id, qty)

        elif mtype == ORDER_DELETE_ID:
            (order_id,) = struct.unpack("!Q", pkg[11:19])
            book.remove_all(order_id)

        bid_px, bid_sz, ask_px, ask_sz = book.best()
        if bid_px is not None and ask_px is not None:
            ticker = target_ids[stock_id]
            snapshots[ticker].append((timestamp, bid_px, bid_sz, ask_px, ask_sz))

    print(f"Done. {msg_count/1e6:.0f}M messages in {time.time()-t0:.0f}s.")
    return snapshots


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", required=True, help="Comma-separated, e.g. AAPL,TSLA")
    p.add_argument("--gz-path", default="01302020.NASDAQ_ITCH50.gz")
    p.add_argument("--outdir", default="nasdaq_data")
    args = p.parse_args()

    tickers = {t.strip().upper() for t in args.tickers.split(",")}
    os.makedirs(args.outdir, exist_ok=True)

    download(args.gz_path)
    snapshots = parse(args.gz_path, tickers)

    for ticker, rows in snapshots.items():
        if not rows:
            print(f"{ticker}: no snapshots found (ticker not in feed?)")
            continue
        df = pd.DataFrame(rows, columns=["timestamp_ns", "bid_px_1", "bid_vol_1", "ask_px_1", "ask_vol_1"])
        out_path = os.path.join(args.outdir, f"{ticker}_book.csv")
        df.to_csv(out_path, index=False)
        print(f"{ticker}: {len(df)} snapshots -> {out_path}")

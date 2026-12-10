"""Refresh price and valuation history for the deep stock universe."""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fetch_data import DATA, fetch_stock_price, fetch_stock_value  # noqa: E402


def job(code: str):
    px = fetch_stock_price(code)
    cols = [c for c in ["date", "open", "high", "low", "close", "volume", "turnover"] if c in px.columns]
    px[cols].to_parquet(DATA / "stocks" / "price" / f"{code}.parquet", index=False, compression="zstd")
    val = fetch_stock_value(code)
    vcols = [c for c in ["date", "pe_ttm", "pb", "float_mcap", "mcap"] if c in val.columns]
    val[vcols].to_parquet(DATA / "stocks" / "value" / f"{code}.parquet", index=False, compression="zstd")
    return code, len(px)


def main():
    codes = pd.read_csv(DATA / "meta" / "universe.csv", dtype={"code": str})["code"].tolist()
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(job, c): c for c in codes}
        for fut in as_completed(futures):
            done += 1
            try:
                code, n = fut.result()
            except Exception as exc:  # noqa: BLE001
                code, n = futures[fut], f"ERR {str(exc)[:30]}"
            if done % 50 == 0:
                print(f"{done}/{len(codes)} {time.time()-t0:.0f}s {code} {n}", flush=True)
    print("done", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

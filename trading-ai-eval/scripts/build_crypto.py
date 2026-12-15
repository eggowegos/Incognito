"""Convert official Binance spot kline zip files into one parquet per interval."""
import glob, os, re, zipfile, io
import pandas as pd

SRC = "/home/user/data/binance"
DST = "/home/user/data/crypto"
os.makedirs(DST, exist_ok=True)
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
        "taker_base", "taker_quote", "ignore"]

for itv in ["1d", "1h"]:
    frames = []
    for f in sorted(glob.glob(f"{SRC}/*-{itv}-*.zip")):
        sym = os.path.basename(f).split("-")[0]
        with zipfile.ZipFile(f) as z:
            raw = z.read(z.namelist()[0]).decode()
        first = raw.split("\n", 1)[0]
        df = pd.read_csv(io.StringIO(raw), header=0 if first.startswith("open_time") else None)
        df.columns = COLS
        t = df["open_time"].astype("int64")
        t = t.where(t < 10**14, t // 1000)          # Binance switched to microseconds in 2025
        df["ts"] = pd.to_datetime(t, unit="ms", utc=True)
        df["symbol"] = sym
        frames.append(df[["ts", "symbol", "open", "high", "low", "close", "volume", "quote_volume", "trades"]])
    out = pd.concat(frames).drop_duplicates(["symbol", "ts"]).sort_values(["symbol", "ts"])
    out.to_parquet(f"{DST}/klines_{itv}.parquet")
    print(itv, len(out), out.groupby("symbol").ts.agg(["min", "max", "count"]).to_string())

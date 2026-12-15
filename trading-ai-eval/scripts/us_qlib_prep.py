"""Turn the Yahoo Finance download into Qlib's binary format (current S&P 500 members + SPY as benchmark).
Prices are dividend/split adjusted, so factor = 1. VWAP is not published by Yahoo: approximated by (high+low+close)/3."""
import os, subprocess, shutil
import pandas as pd

SRC = "/home/user/data/us/us_daily.parquet"
CSV = "/home/user/data/us_qlib_csv"
QDIR = "/home/user/data/qlib_us"
shutil.rmtree(CSV, ignore_errors=True); os.makedirs(CSV)
df = pd.read_parquet(SRC)
df["date"] = pd.to_datetime(df["date"])
sp = pd.read_csv("/home/user/data/us/sp500.csv")
members = set(s.replace(".", "-") for s in sp.Symbol)
keep = members | {"SPY"}
df = df[df.symbol.isin(keep)].copy()
df["vwap"] = (df.high + df.low + df.close) / 3
df["factor"] = 1.0
df = df.sort_values(["symbol", "date"])
df["change"] = df.groupby("symbol").close.pct_change()
for s, g in df.groupby("symbol"):
    g[["date", "open", "high", "low", "close", "volume", "vwap", "factor", "change"]].assign(symbol=s).to_csv(
        f"{CSV}/{s}.csv", index=False)
shutil.rmtree(QDIR, ignore_errors=True)
subprocess.run(["/home/user/qenv/bin/python", "-I", "/home/user/trading-repos/qlib/scripts/dump_bin.py", "dump_all",
                f"--data_path={CSV}", f"--qlib_dir={QDIR}", "--freq=day", "--exclude_fields=date,symbol",
                "--max_workers=4"], check=True)
# universe file: S&P 500 members only (SPY excluded), each over its full available history
rng = df[df.symbol.isin(members)].groupby("symbol").date.agg(["min", "max"])
with open(f"{QDIR}/instruments/sp500.txt", "w") as f:
    for s, r in rng.iterrows():
        f.write(f"{s.upper()}\t{r['min']:%Y-%m-%d}\t{r['max']:%Y-%m-%d}\n")
print(len(rng), "members;", open(f"{QDIR}/calendars/day.txt").read().split()[-1])

"""Download adjusted daily prices from Yahoo Finance for current S&P 500 members, Dow 30 and key ETFs.
Last complete session: 2026-12-11 (end date is exclusive)."""
import time, pandas as pd, yfinance as yf

OUT = "/home/user/data/us"
sp = pd.read_csv(f"{OUT}/sp500.csv")
syms = sorted(set(s.replace(".", "-") for s in sp.Symbol))
etfs = ["SPY", "QQQ", "IWM", "DIA", "TLT", "GLD"]
dow30 = ["AXP", "AMGN", "AAPL", "BA", "CAT", "CSCO", "CVX", "GS", "HD", "HON", "IBM", "INTC", "JNJ", "KO", "JPM",
         "MCD", "MMM", "MRK", "MSFT", "NKE", "PG", "TRV", "UNH", "CRM", "VZ", "V", "WBA", "WMT", "DIS", "DOW"]
allsyms = sorted(set(syms) | set(etfs) | set(dow30))
frames = []
for i in range(0, len(allsyms), 60):
    chunk = allsyms[i:i + 60]
    for attempt in range(3):
        try:
            d = yf.download(chunk, start="2005-01-01", end="2026-12-12", auto_adjust=True, progress=False,
                            group_by="column", threads=True)
            break
        except Exception as e:
            print("retry", e); time.sleep(10)
    long = d.stack(level=1, future_stack=True).rename_axis(["date", "symbol"]).reset_index()
    frames.append(long)
    print(i, len(long), flush=True)
    time.sleep(2)
df = pd.concat(frames)
df.columns = [c.lower() for c in df.columns]
df = df.dropna(subset=["close"]).sort_values(["symbol", "date"])
df.to_parquet(f"{OUT}/us_daily.parquet")
print(df.symbol.nunique(), "symbols", df.date.min(), df.date.max(), len(df))
missing = sorted(set(allsyms) - set(df.symbol))
print("missing:", missing)

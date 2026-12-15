"""Build the list of official Binance spot kline files (served from Binance's public S3 bucket)."""
import datetime as dt, sys
BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/spot"
# Coins that were large and liquid on Binance in Jan 2020 (chosen as of then, not with hindsight).
SYMS = ["BTCUSDT","ETHUSDT","BNBUSDT","XRPUSDT","LTCUSDT","ADAUSDT","EOSUSDT","XLMUSDT","TRXUSDT","LINKUSDT","ETCUSDT","DOGEUSDT"]
out = []
for s in SYMS:
    for itv in ["1d", "1h"]:
        y, m = 2018, 1
        while (y, m) <= (2026, 11):
            out.append(f"{BASE}/monthly/klines/{s}/{itv}/{s}-{itv}-{y}-{m:02d}.zip")
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        d = dt.date(2026, 12, 1)
        while d <= dt.date(2026, 12, 13):
            out.append(f"{BASE}/daily/klines/{s}/{itv}/{s}-{itv}-{d.isoformat()}.zip")
            d += dt.timedelta(days=1)
print("\n".join(out))

"""Zero-shot next-day forecasts from time-series foundation models (Chronos-Bolt, Chronos-2, TimesFM 2.5, Kronos).
Every forecast uses only the 512 daily bars up to day t and predicts day t+1. Test days: 2025-01-01 .. latest.
All four models were released before 2026, so 2026 is data none of them could have seen in training."""
import os, sys, time
import numpy as np, pandas as pd, torch

os.environ.setdefault("HF_HOME", "/home/user/data/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
OUT = "/home/user/Incognito/trading-ai-eval/results/fm"
os.makedirs(OUT, exist_ok=True)
CTX = 512
ETFS = ["SPY", "QQQ", "IWM", "DIA", "TLT", "GLD"]
STOCKS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "JPM", "V", "LLY", "UNH", "XOM", "JNJ",
          "WMT", "PG", "HD", "KO", "BAC", "CVX"]
COINS = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT", "ADAUSDT"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_series():
    us = pd.read_parquet("/home/user/data/us/us_daily.parquet")
    us["date"] = pd.to_datetime(us["date"])
    cr = pd.read_parquet("/home/user/data/crypto/klines_1d.parquet")
    cr["date"] = cr["ts"].dt.tz_localize(None)
    out = {}
    for s in ETFS + STOCKS:
        g = us[us.symbol == s].set_index("date").sort_index()
        out[s] = ("etf" if s in ETFS else "stock", g[["open", "high", "low", "close", "volume"]].astype(float))
    for s in COINS:
        g = cr[cr.symbol == s].set_index("date").sort_index()
        out[s] = ("crypto", g[["open", "high", "low", "close", "volume"]].astype(float))
    return out


def build_tasks(series):
    rows = []
    for s, (cls, g) in series.items():
        dates = g.index
        for i in range(CTX - 1, len(dates) - 1):
            if dates[i] < pd.Timestamp("2025-01-01"):
                continue
            rows.append((s, cls, i, dates[i], dates[i + 1], g["close"].iat[i], g["close"].iat[i + 1]))
    return pd.DataFrame(rows, columns=["symbol", "cls", "i", "date", "next_date", "close", "next_close"])


def run_chronos(name, tasks, series):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(name, device_map="cpu", torch_dtype=torch.float32)
    q10, q50, q90 = [], [], []
    B = 256
    for b in range(0, len(tasks), B):
        chunk = tasks.iloc[b:b + B]
        ctx = [series[r.symbol][1]["close"].values[r.i - CTX + 1:r.i + 1].astype(np.float32) for r in chunk.itertuples()]
        if "chronos-2" in name:
            q, _ = pipe.predict_quantiles(ctx, prediction_length=1, quantile_levels=[0.1, 0.5, 0.9])
            q = np.stack([np.asarray(x, dtype=np.float32).reshape(-1, 3)[0] for x in q])
        else:
            q, _ = pipe.predict_quantiles([torch.tensor(c) for c in ctx], prediction_length=1, quantile_levels=[0.1, 0.5, 0.9])
            q = q.numpy().reshape(len(ctx), 3)
        q10 += list(q[:, 0]); q50 += list(q[:, 1]); q90 += list(q[:, 2])
    return np.array(q50), np.array(q10), np.array(q90)


def run_timesfm(tasks, series):
    import timesfm
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    m.compile(timesfm.ForecastConfig(max_context=CTX, max_horizon=128, normalize_inputs=True, per_core_batch_size=64,
                                     use_continuous_quantile_head=True, force_flip_invariance=True,
                                     infer_is_positive=True, fix_quantile_crossing=True))
    q10, q50, q90 = [], [], []
    B = 256
    for b in range(0, len(tasks), B):
        chunk = tasks.iloc[b:b + B]
        ctx = [series[r.symbol][1]["close"].values[r.i - CTX + 1:r.i + 1].astype(np.float32) for r in chunk.itertuples()]
        point, quant = m.forecast(horizon=1, inputs=ctx)
        q50 += list(point[:, 0]); q10 += list(quant[:, 0, 1]); q90 += list(quant[:, 0, 9])
    return np.array(q50), np.array(q10), np.array(q90)


def run_kronos(tasks, series):
    sys.path.insert(0, "/home/user/trading-repos/Kronos")
    from model import Kronos, KronosTokenizer, KronosPredictor
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    mdl = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    pred = KronosPredictor(mdl, tok, device="cpu", max_context=CTX)
    torch.manual_seed(0); np.random.seed(0)
    out = []
    B = 64
    for b in range(0, len(tasks), B):
        chunk = tasks.iloc[b:b + B]
        dfs, xts, yts = [], [], []
        for r in chunk.itertuples():
            g = series[r.symbol][1]
            w = g.iloc[r.i - CTX + 1:r.i + 1].copy()
            w["amount"] = w["volume"] * w[["open", "high", "low", "close"]].mean(axis=1)
            dfs.append(w.reset_index(drop=True)); xts.append(pd.Series(w.index)); yts.append(pd.Series([r.next_date]))
        res = pred.predict_batch(dfs, xts, yts, pred_len=1, T=1.0, top_p=0.9, sample_count=1, verbose=False)
        out += [float(d["close"].iloc[0]) for d in res]
        if b % (B * 20) == 0:
            log("kronos", b, "/", len(tasks))
    return np.array(out), None, None


def main():
    series = load_series()
    tasks = build_tasks(series)
    tasks.to_parquet(f"{OUT}/tasks.parquet")
    log("tasks", len(tasks), tasks.groupby("cls").size().to_dict())
    which = sys.argv[1:] or ["chronos-bolt", "chronos-2", "timesfm", "kronos"]
    for name in which:
        p = f"{OUT}/fc_{name}.parquet"
        if os.path.exists(p):
            continue
        t0 = time.time()
        if name == "chronos-bolt":
            q50, q10, q90 = run_chronos("amazon/chronos-bolt-base", tasks, series)
        elif name == "chronos-2":
            q50, q10, q90 = run_chronos("amazon/chronos-2", tasks, series)
        elif name == "timesfm":
            q50, q10, q90 = run_timesfm(tasks, series)
        else:
            # Kronos is slow on CPU: score it on 2026 (unseen by every model) for the 6 ETFs and 6 coins only
            sub = tasks[(tasks.date >= "2026-01-01") & (tasks.cls != "stock")]
            q50, _, _ = run_kronos(sub, series)
            q50 = pd.Series(q50, index=sub.index).reindex(tasks.index).values
            q10 = q90 = None
        df = pd.DataFrame({"q50": q50})
        if q10 is not None:
            df["q10"], df["q90"] = q10, q90
        df.to_parquet(p)
        log(name, "done", f"{time.time() - t0:.0f}s")
    log("ALL DONE")


if __name__ == "__main__":
    main()

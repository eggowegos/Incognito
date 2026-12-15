"""FreqAI-style ML crypto bot, tested walk-forward on Binance spot 1h candles (12 coins chosen as of Jan 2020).

Model: LightGBM regressor on technical features (FreqAI's default model family) + logistic-regression
classifier as a simpler comparison. Retrained every month on the trailing 365 days (pooled across coins),
with the last H hours purged so no training label overlaps the test month. Test: 2020-01-01 .. 2026-12-13.
"""
import os, sys, time, json
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

OUT = "/home/user/Incognito/trading-ai-eval/results/crypto"
os.makedirs(OUT, exist_ok=True)
H_LIST = [1, 4, 24]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build_features(k: pd.DataFrame) -> pd.DataFrame:
    frames = []
    full_idx = pd.date_range(k.ts.min(), k.ts.max(), freq="h", tz="UTC")
    btc = k[k.symbol == "BTCUSDT"].set_index("ts").reindex(full_idx)["close"].ffill()
    btc_lr = np.log(btc)
    for sym, g in k.groupby("symbol"):
        g = g.set_index("ts").reindex(pd.date_range(g.ts.min(), g.ts.max(), freq="h", tz="UTC"))
        g["close"] = g["close"].ffill()
        g["high"] = g["high"].fillna(g["close"]); g["low"] = g["low"].fillna(g["close"])
        g["quote_volume"] = g["quote_volume"].fillna(0)
        c = g["close"]; lc = np.log(c)
        f = pd.DataFrame(index=g.index)
        for n in [1, 2, 4, 8, 12, 24, 48, 72, 168, 336, 720]:
            f[f"r_{n}"] = lc - lc.shift(n)
        r1 = lc.diff()
        f["vol_24"] = r1.rolling(24).std(); f["vol_168"] = r1.rolling(168).std()
        f["vol_ratio"] = f["vol_24"] / f["vol_168"]
        f["rsi_14"] = rsi(c, 14); f["rsi_48"] = rsi(c, 48)
        for n in [24, 72, 168, 720]:
            f[f"dist_sma_{n}"] = c / c.rolling(n).mean() - 1
        f["bb_pos_24"] = (c - c.rolling(24).mean()) / (2 * c.rolling(24).std())
        qv = g["quote_volume"]
        f["vol_z"] = np.log1p(qv.rolling(24).sum()) - np.log1p(qv.rolling(168).sum() / 7)
        f["range_24"] = (g["high"].rolling(24).max() - g["low"].rolling(24).min()) / c
        f["hour"] = f.index.hour; f["dow"] = f.index.dayofweek
        b = btc_lr.reindex(f.index)
        for n in [1, 24, 168]:
            f[f"btc_r_{n}"] = b - b.shift(n)
        f["rel_r_24"] = f["r_24"] - f["btc_r_24"]
        for H in H_LIST:
            f[f"fwd_{H}"] = lc.shift(-H) - lc
        f["ret_next"] = c.shift(-1) / c - 1          # simple return of the next hour (for P&L)
        f["symbol"] = sym
        frames.append(f)
    return pd.concat(frames).rename_axis("ts").reset_index()


def main():
    k = pd.read_parquet("/home/user/data/crypto/klines_1h.parquet")
    fp = "/home/user/data/crypto/features_1h.parquet"
    if os.path.exists(fp):
        feats = pd.read_parquet(fp)
    else:
        feats = build_features(k)
        feats.to_parquet(fp)
    FEAT = [c for c in feats.columns if c not in ("ts", "symbol", "ret_next") and not c.startswith("fwd_")]
    log("features", feats.shape, len(FEAT))
    months = pd.date_range("2020-01-01", "2026-12-01", freq="MS", tz="UTC")
    for H in H_LIST:
        hp = f"{OUT}/predictions_H{H}.parquet"
        if os.path.exists(hp):
            continue
        preds = []
        tgt = f"fwd_{H}"
        for m0 in months:
            m1 = m0 + pd.offsets.MonthBegin(1)
            tr = feats[(feats.ts >= m0 - pd.Timedelta(days=365)) & (feats.ts < m0 - pd.Timedelta(hours=H))]
            tr = tr.dropna(subset=FEAT + [tgt])
            te = feats[(feats.ts >= m0) & (feats.ts < m1)].dropna(subset=FEAT)
            if len(te) == 0:
                continue
            Xtr, ytr = tr[FEAT].values, tr[tgt].values
            mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                    subsample_freq=1, colsample_bytree=0.8, min_child_samples=200,
                                    n_jobs=2, verbose=-1, random_state=0)
            mdl.fit(Xtr, ytr)
            sc = StandardScaler().fit(Xtr)
            lr = LogisticRegression(C=0.1, max_iter=300).fit(sc.transform(Xtr), (ytr > 0).astype(int))
            out = te[["ts", "symbol"]].copy()
            out["H"] = H
            out["pred_lgb"] = mdl.predict(te[FEAT].values)
            out["prob_up_logit"] = lr.predict_proba(sc.transform(te[FEAT].values))[:, 1]
            preds.append(out)
        pd.concat(preds).to_parquet(hp)
        log("H", H, "done")
    log("ALL DONE")


if __name__ == "__main__":
    main()

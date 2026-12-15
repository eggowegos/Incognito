"""Score the foundation-model next-day forecasts: direction accuracy, error vs a naive forecast, and after-cost P&L."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/user/Incognito/trading-ai-eval/scripts")
from metrics import perf, hit_rate_test, sharpe_ci

R = "/home/user/Incognito/trading-ai-eval/results/fm"
FEES = {"etf": 0.0005, "stock": 0.0005, "crypto": 0.0015}


def load_prev_closes(tasks):
    us = pd.read_parquet("/home/user/data/us/us_daily.parquet")
    cr = pd.read_parquet("/home/user/data/crypto/klines_1d.parquet")
    us["date"] = pd.to_datetime(us["date"]); cr["date"] = cr["ts"].dt.tz_localize(None)
    allp = pd.concat([us[["symbol", "date", "close"]], cr[["symbol", "date", "close"]]])
    allp = allp.sort_values(["symbol", "date"])
    allp["close_lag1"] = allp.groupby("symbol").close.shift(1)
    allp["close_lag20"] = allp.groupby("symbol").close.shift(20)
    return tasks.merge(allp[["symbol", "date", "close_lag1", "close_lag20"]], on=["symbol", "date"], how="left")


def strat_returns(df, pos_col):
    """df rows = (symbol, date) with next-day return 'r' and fee; returns daily portfolio returns per group."""
    df = df.sort_values(["symbol", "date"]).copy()
    df["trade"] = df.groupby("symbol")[pos_col].diff().abs().fillna(df[pos_col].abs())
    df["pnl"] = df[pos_col] * df["r"] - df["fee"] * df["trade"]
    return df.groupby("date")["pnl"].mean()


def main():
    T = pd.read_parquet(f"{R}/tasks.parquet")
    models = [m for m in ["chronos-bolt", "chronos-2", "timesfm", "kronos"] if os.path.exists(f"{R}/fc_{m}.parquet")]
    for m in models:
        T[m] = pd.read_parquet(f"{R}/fc_{m}.parquet")["q50"].values
    T = load_prev_closes(T)
    T["r"] = T.next_close / T.close - 1
    T["fee"] = T.cls.map(FEES)
    T["year"] = T.date.dt.year
    T["group"] = np.where(T.cls == "crypto", "crypto", "us")
    T["mom20"] = T.close / T.close_lag20 - 1
    T["rev1"] = -(T.close / T.close_lag1 - 1)
    T = T[T.r != 0].dropna(subset=["close_lag20"])
    up = T.r > 0
    signals = {m: (T[m] > T.close).where(T[m].notna()) for m in models}   # NaN = not forecast (Kronos subset)
    signals["always_up"] = pd.Series(True, index=T.index)
    signals["momentum_20d"] = T.mom20 > 0
    signals["reversal_1d"] = T.rev1 > 0
    out = {"n_forecasts": int(len(T)), "models": models, "accuracy": {}, "error_vs_naive": {}, "strategies": {}}
    for name, s in signals.items():
        acc = {}
        for scope, mask in [("all", T.index == T.index), ("us", T.group == "us"), ("crypto", T.group == "crypto"),
                            ("2025", T.year == 2025), ("2026", T.year == 2026),
                            ("us_2026", (T.group == "us") & (T.year == 2026)), ("crypto_2026", (T.group == "crypto") & (T.year == 2026))]:
            mask = mask & s.notna().values
            if mask.sum() == 0:
                continue
            c = (s[mask].astype(bool) == up[mask]).values
            base = up[mask].mean()
            r = hit_rate_test(c, p0=max(base, 1 - base))
            r["always_up_rate"] = float(base); r["share_called_up"] = float(s[mask].mean())
            acc[scope] = r
        out["accuracy"][name] = acc
    for m in models:
        e = {}
        for scope, mask in [("us", T.group == "us"), ("crypto", T.group == "crypto")]:
            e[scope] = float(np.abs(T.loc[mask, m] - T.loc[mask, "next_close"]).sum()
                             / np.abs(T.loc[mask, "close"] - T.loc[mask, "next_close"]).sum())
        out["error_vs_naive"][m] = e
    daily = {}
    for grp in ["us", "crypto"]:
        G = T[T.group == grp].copy()
        G["bh"] = 1.0
        bh = strat_returns(G, "bh")
        daily[f"{grp}_buy_hold"] = bh
        res = {"buy_hold": {"all": perf(bh, 252 if grp == "us" else 365),
                            "2026": perf(bh[bh.index.year == 2026], 252 if grp == "us" else 365)}}
        for name, s in signals.items():
            if name == "always_up":
                continue
            sg = s[G.index]
            H_ = G[sg.notna()].copy()
            H_["lo"] = sg[sg.notna()].astype(float)
            H_["ls"] = np.where(sg[sg.notna()].astype(bool), 1.0, -1.0)
            ppy = 252 if grp == "us" else 365
            if len(H_) < len(G):
                bh2 = strat_returns(H_.assign(bh=1.0), "bh")
                res[f"buy_hold_same_rows_as_{name}"] = {"all": perf(bh2, ppy), "2026": perf(bh2[bh2.index.year == 2026], ppy)}
            for mode in ["lo", "ls"]:
                d = strat_returns(H_, mode)
                daily[f"{grp}_{name}_{mode}"] = d
                res[f"{name}_{'long_flat' if mode == 'lo' else 'long_short'}"] = {
                    "all": perf(d, ppy), "2026": perf(d[d.index.year == 2026], ppy),
                    "sharpe_ci95": [float(x) for x in sharpe_ci(d, ppy, n_boot=500)]}
        out["strategies"][grp] = res
    pd.DataFrame(daily).to_csv(f"{R}/daily_returns.csv")
    json.dump(out, open(f"{R}/analysis.json", "w"), indent=1, default=float)
    rows = []
    for name, acc in out["accuracy"].items():
        rows.append({"signal": name, **{k: round(v["accuracy"], 4) for k, v in acc.items()},
                     "p_all": round(acc["all"]["p_value_vs_baseline"], 4), "always_up_all": round(acc["all"]["always_up_rate"], 4)})
    print(pd.DataFrame(rows).set_index("signal").to_string())
    print("error vs naive (<1 = better than 'tomorrow = today'):", json.dumps(out["error_vs_naive"]))
    for grp, res in out["strategies"].items():
        print("==", grp)
        print(pd.DataFrame({k: {"cagr": v["all"]["cagr"], "sharpe": v["all"]["sharpe"], "mdd": v["all"]["max_drawdown"],
                                "ret_2026": v["2026"].get("total_return"), "sharpe_2026": v["2026"].get("sharpe")}
                            for k, v in res.items()}).T.round(3).to_string())


if __name__ == "__main__":
    main()

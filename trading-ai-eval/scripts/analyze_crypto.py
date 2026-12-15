"""Accuracy and after-fee profitability of the FreqAI-style crypto bot vs simple baselines and random trading."""
import json, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, "/home/user/Incognito/trading-ai-eval/scripts")
from metrics import perf, sharpe_ci, psr, deflated_sr, hit_rate_test, by_year

R = "/home/user/Incognito/trading-ai-eval/results/crypto"
FEE = 0.0015          # per side: 0.10% Binance taker fee + 0.05% slippage
F = pd.read_parquet("/home/user/data/crypto/features_1h.parquet",
                    columns=["ts", "symbol", "ret_next", "fwd_1", "fwd_4", "fwd_24", "dist_sma_720"])
F = F[F.ts >= "2020-01-01"]


def portfolio(pos: pd.DataFrame, ret: pd.DataFrame, fee=FEE) -> pd.Series:
    """pos/ret: hourly (ts x symbol). Equal capital per listed coin; flat coins earn 0. Returns daily returns."""
    listed = ret.notna()
    pos = pos.where(listed, 0.0).fillna(0.0)
    trade = pos.diff().abs().fillna(pos.abs())
    pnl = (pos * ret.fillna(0.0) - fee * trade)
    n = listed.sum(axis=1).replace(0, np.nan)
    hourly = pnl.sum(axis=1) / n
    return (1 + hourly).groupby(hourly.index.floor("D")).prod() - 1


def main():
    preds = {H: pd.read_parquet(f"{R}/predictions_H{H}.parquet") for H in [1, 4, 24]}
    ret = F.pivot(index="ts", columns="symbol", values="ret_next")
    out = {"accuracy": {}, "strategies": {}, "baselines": {}}
    daily = {}
    # ---- baselines
    bh = portfolio(pd.DataFrame(1.0, index=ret.index, columns=ret.columns), ret, fee=0.0)
    btc = portfolio(pd.DataFrame(1.0, index=ret.index, columns=["BTCUSDT"]), ret[["BTCUSDT"]], fee=0.0)
    trend = portfolio((F.pivot(index="ts", columns="symbol", values="dist_sma_720") > 0).astype(float), ret)
    for nm, s in [("buy_hold_basket", bh), ("buy_hold_btc", btc), ("trend_30d_sma", trend)]:
        out["baselines"][nm] = {"all": perf(s, 365), "2026": perf(s[s.index.year == 2026], 365),
                                "by_year": by_year(s).round(4).to_dict()}
        daily[nm] = s
    # ---- accuracy
    for H, P in preds.items():
        M = P.merge(F[["ts", "symbol", f"fwd_{H}"]], on=["ts", "symbol"]).dropna(subset=[f"fwd_{H}"])
        M = M[M[f"fwd_{H}"] != 0]
        up = (M[f"fwd_{H}"] > 0).values
        base = up.mean()
        acc = {}
        for model, call in [("lgb", M.pred_lgb.values > 0), ("logit", M.prob_up_logit.values > 0.5)]:
            correct = call == up
            r = hit_rate_test(correct, p0=max(base, 1 - base))
            r["share_predicted_up"] = float(call.mean())
            yrs = M.ts.dt.year.values
            r["by_year"] = {int(y): float(correct[yrs == y].mean()) for y in np.unique(yrs)}
            r["always_up_by_year"] = {int(y): float(up[yrs == y].mean()) for y in np.unique(yrs)}
            conf = np.abs(M.pred_lgb.values) if model == "lgb" else np.abs(M.prob_up_logit.values - 0.5)
            top = conf >= np.quantile(conf, 0.9)
            r["accuracy_top10pct_confidence"] = float(correct[top].mean())
            r["always_up_on_top10pct"] = float(up[top].mean())
            acc[model] = r
        acc["always_up_accuracy"] = float(base)
        out["accuracy"][f"H{H}"] = acc
    # ---- strategies (24 variants)
    trial_sr = []
    for H, model, mode, thr in itertools.product([1, 4, 24], ["lgb", "logit"], ["long", "longshort"], ["zero", "hurdle"]):
        P = preds[H]
        if model == "lgb":
            sig = P.pivot(index="ts", columns="symbol", values="pred_lgb"); t = 0.0 if thr == "zero" else 2 * FEE
        else:
            sig = P.pivot(index="ts", columns="symbol", values="prob_up_logit") - 0.5; t = 0.0 if thr == "zero" else 0.05
        sig = sig.reindex(ret.index)
        pos = (sig > t).astype(float)
        if mode == "longshort":
            pos = pos - (sig < -t).astype(float)
        d = portfolio(pos, ret)
        gross = portfolio(pos, ret, fee=0.0)
        name = f"H{H}_{model}_{mode}_{thr}"
        p = perf(d, 365)
        trial_sr.append(p["sharpe"])
        out["strategies"][name] = {"all": p, "gross_all": perf(gross, 365), "2026": perf(d[d.index.year == 2026], 365),
                                   "by_year": by_year(d).round(4).to_dict(),
                                   "avg_exposure": float(pos.abs().where(ret.notna()).mean().mean()),
                                   "trades_per_coin_per_day": float(pos.diff().abs().where(ret.notna()).sum().sum()
                                                                    / ret.notna().sum().sum() * 24)}
        daily[name] = d
    sr_std = float(np.nanstd(trial_sr))
    best = max(out["strategies"], key=lambda k: out["strategies"][k]["all"]["sharpe"])
    bd = daily[best]
    out["best_variant"] = best
    out["best_sharpe_ci95"] = [float(x) for x in sharpe_ci(bd, 365)]
    out["best_psr_vs_0"] = psr(bd, 0.0, 365)
    out["best_deflated_sr"] = deflated_sr(bd, len(trial_sr), sr_std, 365)
    out["best_psr_vs_buyhold"] = psr(bd, out["baselines"]["buy_hold_basket"]["all"]["sharpe"], 365)
    out["n_trials"] = len(trial_sr); out["trial_sharpe_std"] = sr_std
    # ---- random trading with the best variant's exposure and trade frequency (200 runs)
    rng = np.random.default_rng(0)
    bH, bmodel, bmode, bthr = best.split("_")
    exp_ = out["strategies"][best]["avg_exposure"]
    tpd = out["strategies"][best]["trades_per_coin_per_day"]
    p_switch = min(1.0, tpd / 24 / max(1e-9, 2 * exp_ * (1 - exp_)))   # Markov chain matching exposure and churn
    rand_sr = []
    listed = ret.notna().values
    R_ = ret.fillna(0.0).values
    for k in range(200):
        n, c = R_.shape
        st = (rng.random(c) < exp_).astype(float)
        pos = np.empty((n, c))
        for i in range(n):
            flip = rng.random(c) < p_switch
            st = np.where(flip, (rng.random(c) < exp_).astype(float), st)
            pos[i] = st
        posdf = pd.DataFrame(pos, index=ret.index, columns=ret.columns)
        if bmode == "longshort":
            posdf = posdf * np.where(rng.random(posdf.shape) < 0.5, 1, -1)
        rand_sr.append(perf(portfolio(posdf, ret), 365)["sharpe"])
        if k == 49:
            break   # 50 runs keep the run time reasonable on this machine
    out["random_sharpes"] = {"n": len(rand_sr), "mean": float(np.mean(rand_sr)), "p95": float(np.percentile(rand_sr, 95)),
                             "max": float(np.max(rand_sr)), "share_ge_best": float(np.mean(np.array(rand_sr) >= out["strategies"][best]["all"]["sharpe"]))}
    pd.DataFrame(daily).to_csv(f"{R}/daily_returns.csv")
    json.dump(out, open(f"{R}/analysis.json", "w"), indent=1, default=float)
    # ---- print summary
    print(json.dumps(out["accuracy"], indent=1, default=lambda x: round(float(x), 4))[:6000])
    rows = []
    for k, v in {**out["baselines"], **out["strategies"]}.items():
        rows.append({"name": k, "cagr": v["all"]["cagr"], "sharpe": v["all"]["sharpe"], "mdd": v["all"]["max_drawdown"],
                     "cagr_2026": v["2026"].get("total_return"), "gross_cagr": v.get("gross_all", {}).get("cagr")})
    print(pd.DataFrame(rows).set_index("name").round(3).to_string())
    print("best", best, out["best_sharpe_ci95"], "PSR0", round(out["best_psr_vs_0"], 3), "DSR", round(out["best_deflated_sr"], 3),
          "PSR vs B&H", round(out["best_psr_vs_buyhold"], 3), "random", out["random_sharpes"])


if __name__ == "__main__":
    main()

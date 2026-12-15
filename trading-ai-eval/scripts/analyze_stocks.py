"""Summarise the Qlib stock results (China CSI300 and US S&P 500) into one JSON + daily series for charts."""
import json, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, "/home/user/Incognito/trading-ai-eval/scripts")
from metrics import perf, sharpe_ci, psr, by_year

R = "/home/user/Incognito/trading-ai-eval/results"


def ew_cn():
    """Equal-weight portfolio of point-in-time CSI300 members, dividend-adjusted closes."""
    p = f"{R}/qlib_cn/ew_universe.csv"
    if os.path.exists(p):
        return pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0]
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D
    qlib.init(provider_uri="/home/user/data/qlib_cn", region=REG_CN, kernels=2)
    inst = D.instruments("csi300")
    px = D.features(inst, ["$close"], start_time="2016-12-01", end_time="2026-12-14")["$close"]
    ret = px.unstack(level="instrument").sort_index().pct_change(fill_method=None)
    # membership mask: D.features already returns only rows inside each member's span
    mem = px.unstack(level="instrument").sort_index().notna()
    ew = ret.where(mem & mem.shift(1, fill_value=False)).mean(axis=1)
    ew.rename("ew_universe").to_csv(p)
    return ew


def summarise(market):
    d = f"{R}/qlib_{market}"
    out = {}
    ew = ew_cn() if market == "cn" else pd.read_csv(f"{d}/ew_universe.csv", index_col=0, parse_dates=True).iloc[:, 0]
    for name in ["lgb", "linear"]:
        rep = pd.read_csv(f"{d}/report_{name}.csv", index_col=0, parse_dates=True)
        net = rep["return"] - rep["cost"]
        bench = rep["bench"]
        ewa = ew.reindex(rep.index).fillna(0)
        ex_b = net - bench
        ex_ew = net - ewa
        res = {"strategy_net": perf(net, 252), "benchmark_index": perf(bench, 252), "ew_universe": perf(ewa, 252),
               "excess_vs_index_net": perf(ex_b, 252), "excess_vs_ew_net": perf(ex_ew, 252),
               "excess_vs_ew_gross": perf(rep["return"] - ewa, 252),
               "avg_daily_turnover": float(rep["turnover"].mean()), "avg_annual_cost": float(rep["cost"].mean() * 252)}
        lo, hi = sharpe_ci(ex_ew, 252)
        res["excess_vs_ew_sharpe_ci95"] = [float(lo), float(hi)]
        res["excess_vs_ew_psr_gt0"] = psr(ex_ew, 0.0, 252)
        # cost sensitivity: scale the charged costs (turnover is unchanged)
        res["excess_vs_ew_cagr_by_cost_multiple"] = {m: perf(rep["return"] - m * rep["cost"] - ewa, 252)["cagr"]
                                                    for m in [0, 1, 2, 3]}
        yr = pd.DataFrame({"strategy": by_year(net), "index": by_year(bench), "ew_universe": by_year(ewa)})
        yr["excess_vs_ew"] = yr["strategy"] - yr["ew_universe"]
        res["by_year"] = yr.round(4).to_dict(orient="index")
        ic = pd.read_csv(f"{d}/ic_{name}.csv", index_col=0, parse_dates=True)
        t = ic.ic.mean() / ic.ic.std() * np.sqrt(len(ic))
        res["ic_mean"] = float(ic.ic.mean()); res["ic_tstat"] = float(t); res["rank_ic"] = float(ic.rank_ic.mean())
        res["median_side_acc"] = float(ic.median_side_acc.mean()); res["top50_precision"] = float(ic.top50_precision.mean())
        res["ic_by_year"] = ic.groupby(ic.index.year).mean().round(4).to_dict(orient="index")
        y26 = ic[ic.index.year == 2026]
        res["ic_2026_tstat"] = float(y26.ic.mean() / y26.ic.std() * np.sqrt(len(y26)))
        out[name] = res
        pd.DataFrame({"strategy": (1 + net).cumprod(), "index": (1 + bench).cumprod(),
                      "ew_universe": (1 + ewa).cumprod()}).to_csv(f"{d}/equity_{name}.csv")
    json.dump(out, open(f"{d}/analysis.json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    for m in sys.argv[1:]:
        o = summarise(m)
        for name, res in o.items():
            print(f"== {m} {name}")
            for k in ["strategy_net", "benchmark_index", "ew_universe", "excess_vs_index_net", "excess_vs_ew_net"]:
                print(k, {kk: round(v, 4) for kk, v in res[k].items() if kk in ("cagr", "sharpe", "max_drawdown", "vol")})
            print("excess_vs_ew sharpe CI", np.round(res["excess_vs_ew_sharpe_ci95"], 3), "PSR", round(res["excess_vs_ew_psr_gt0"], 4))
            print("cost multiples", {k: round(v, 4) for k, v in res["excess_vs_ew_cagr_by_cost_multiple"].items()})
            print("IC", round(res["ic_mean"], 4), "t", round(res["ic_tstat"], 2), "acc", round(res["median_side_acc"], 4),
                  "top50", round(res["top50_precision"], 4), "IC2026 t", round(res["ic_2026_tstat"], 2))
            print(pd.DataFrame(res["by_year"]).T.round(3).to_string())

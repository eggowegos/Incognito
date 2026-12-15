"""Summarise FinRL agent runs across seeds vs the Dow ETF (DIA, dividends included) and an equal-weight Dow basket."""
import glob, json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/user/Incognito/trading-ai-eval/scripts")
from metrics import perf

R = "/home/user/Incognito/trading-ai-eval/results/finrl"
WIN = {"past": ("2023-01-01", "2025-12-31"), "current": ("2026-01-01", "2026-12-10")}


def main():
    us = pd.read_parquet("/home/user/data/us/us_daily.parquet")
    us["date"] = pd.to_datetime(us["date"])
    dia = us[us.symbol == "DIA"].set_index("date").close.pct_change()
    full = pd.read_parquet("/home/user/data/finrl/processed_full.parquet")
    full["date"] = pd.to_datetime(full["date"])
    px = full.pivot(index="date", columns="tic", values="close")
    mem = full.pivot(index="date", columns="tic", values="is_member").astype(bool)
    ew = px.pct_change(fill_method=None).where(mem.shift(1, fill_value=False)).mean(axis=1)
    runs = []
    curves = {}
    for f in sorted(glob.glob(f"{R}/runs/*.csv")):
        tag = os.path.basename(f)[:-4]
        w, algo, seed, steps = re.match(r"(\w+?)_(\w+?)_s(\d)_(\d+)k", tag).groups()
        a = pd.read_csv(f)
        a["date"] = pd.to_datetime(a["date"])
        r = a.set_index("date").account_value.pct_change().dropna()
        p = perf(r, 252)
        runs.append({"window": w, "algo": algo, "seed": int(seed), "steps_k": int(steps), **p})
        curves[tag] = (1 + r).cumprod()
    df = pd.DataFrame(runs)
    out = {"runs": df.to_dict(orient="records"), "benchmarks": {}, "summary": {}}
    for w, (a, b) in WIN.items():
        d = dia[(dia.index >= a) & (dia.index <= b)]
        e = ew[(ew.index >= a) & (ew.index <= b)].dropna()
        out["benchmarks"][w] = {"DIA": perf(d, 252), "equal_weight_dow": perf(e, 252)}
        curves[f"{w}_DIA"] = (1 + d).cumprod(); curves[f"{w}_EW"] = (1 + e).cumprod()
        sub = df[df.window == w]
        for (algo, steps), g in sub.groupby(["algo", "steps_k"]):
            out["summary"][f"{w}_{algo}_{steps}k"] = {
                "n_seeds": len(g), "median_total_return": float(g.total_return.median()),
                "min_total_return": float(g.total_return.min()), "max_total_return": float(g.total_return.max()),
                "median_sharpe": float(g.sharpe.median()), "median_mdd": float(g.max_drawdown.median()),
                "seeds_beating_DIA": int((g.total_return > out["benchmarks"][w]["DIA"]["total_return"]).sum())}
        allw = sub[sub.steps_k == 20]
        out["summary"][f"{w}_ALL_20k"] = {"n_runs": len(allw), "median_total_return": float(allw.total_return.median()),
                                          "share_beating_DIA": float((allw.total_return > out["benchmarks"][w]["DIA"]["total_return"]).mean()),
                                          "share_beating_EW": float((allw.total_return > out["benchmarks"][w]["equal_weight_dow"]["total_return"]).mean())}
    pd.DataFrame(curves).to_csv(f"{R}/equity_curves.csv")
    json.dump(out, open(f"{R}/analysis.json", "w"), indent=1, default=float)
    print(json.dumps(out["benchmarks"], indent=1, default=lambda x: round(float(x), 4)))
    print(pd.DataFrame(out["summary"]).T.round(3).to_string())


if __name__ == "__main__":
    main()

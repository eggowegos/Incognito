"""Qlib LightGBM + Alpha158 on US large caps (current S&P 500 members), walk-forward 2015..2026.
Same published hyperparameters as the CSI300 benchmark (no tuning). Retrained yearly:
train = 7 years ending 3 years before the test year, valid = the 2 years before it, test = the year.
Costs: 5 bps per side (no commissions at US retail brokers; this covers spread and slippage).
Caveat: today's S&P 500 members (survivorship bias) -> compared against an equal-weight portfolio of the same names."""
import os, time
import numpy as np, pandas as pd
import qlib
from qlib.constant import REG_US
from qlib.data import D
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.contrib.model.gbdt import LGBModel
from qlib.contrib.model.linear import LinearModel
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.backtest import backtest, executor as qexec

OUT = "/home/user/Incognito/trading-ai-eval/results/qlib_us"
os.makedirs(OUT, exist_ok=True)
LGB = dict(loss="mse", colsample_bytree=0.8879, learning_rate=0.2, subsample=0.8789, lambda_l1=205.6999,
           lambda_l2=580.9768, max_depth=8, num_leaves=210, num_threads=2)
EX = dict(limit_threshold=None, deal_price="close", open_cost=0.0005, close_cost=0.0005, min_cost=0, freq="day",
          trade_unit=1)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def daily_ic(pred, label):
    df = pd.concat([pred.rename("p"), label.rename("y")], axis=1).dropna()
    g = df.groupby(level="datetime")
    return pd.DataFrame({
        "ic": g.apply(lambda x: x["p"].corr(x["y"])),
        "rank_ic": g.apply(lambda x: x["p"].corr(x["y"], method="spearman")),
        "median_side_acc": g.apply(lambda x: ((x["p"] > x["p"].median()) == (x["y"] > x["y"].median())).mean()),
        "top50_precision": g.apply(lambda x: (x.nlargest(50, "p")["y"] > x["y"].median()).mean())})


def bt(pred, start, end):
    strat = TopkDropoutStrategy(signal=pred, topk=50, n_drop=5)
    ex_ = qexec.SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
    pm, _ = backtest(start_time=start, end_time=end, strategy=strat, executor=ex_, account=100_000_000,
                     benchmark="SPY", exchange_kwargs=EX)
    return pm["1day"][0]


def main():
    qlib.init(provider_uri="/home/user/data/qlib_us", region=REG_US, kernels=2)
    log("building Alpha158 for S&P 500 2005-2026 ...")
    h = Alpha158(instruments="sp500", start_time="2005-01-01", end_time="2026-12-11",
                 fit_start_time="2006-01-01", fit_end_time="2012-12-31")
    log("features built")
    preds = {"lgb": [], "linear": []}; labels = []
    for Y in range(2015, 2027):
        ds = DatasetH(h, segments={"train": (f"{Y-9}-01-01", f"{Y-3}-12-31"),
                                   "valid": (f"{Y-2}-01-01", f"{Y-1}-12-31"), "test": (f"{Y}-01-01", f"{Y}-12-31")})
        m = LGBModel(**LGB); m.fit(ds); preds["lgb"].append(m.predict(ds))
        lin = LinearModel(estimator="ols"); lin.fit(ds); preds["linear"].append(lin.predict(ds))
        labels.append(ds.prepare("test", col_set="label", data_key=DataHandlerLP.DK_R).iloc[:, 0])
        log("year", Y)
    label = pd.concat(labels); label.to_frame("label").to_parquet(f"{OUT}/label.parquet")
    # equal-weight portfolio of the same (survivor) universe, close-to-close, as the fair comparison
    px = D.features(D.instruments("sp500"), ["$close"], start_time="2014-12-01", end_time="2026-12-11")
    ew = px["$close"].unstack(level="instrument").sort_index().pct_change(fill_method=None).mean(axis=1)
    ew.rename("ew_universe").to_csv(f"{OUT}/ew_universe.csv")
    for name in ["lgb", "linear"]:
        pred = pd.concat(preds[name]); pred.to_frame("score").to_parquet(f"{OUT}/pred_{name}.parquet")
        daily_ic(pred, label).to_csv(f"{OUT}/ic_{name}.csv")
        bt(pred, "2015-01-02", "2026-12-10").to_csv(f"{OUT}/report_{name}.csv")
        log(name, "done")
    log("ALL DONE")


if __name__ == "__main__":
    main()

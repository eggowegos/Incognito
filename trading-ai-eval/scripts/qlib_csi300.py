"""Qlib LightGBM + Alpha158 on CSI300 (China A-shares).

1) Exact replication of Qlib's published benchmark window (train 2008-14, valid 2015-16, test 2017-01..2020-08).
2) Walk-forward: retrain every year with the SAME published hyperparameters (no tuning on test data),
   test years 2017..2026 strictly out of sample, then one continuous backtest 2017-01-03 .. 2026-12-11.
A Linear (OLS) model on the same features is run as a simpler comparison.
"""
import json, os, sys, time, pickle
import numpy as np, pandas as pd

import qlib
from qlib.constant import REG_CN
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.contrib.model.gbdt import LGBModel
from qlib.contrib.model.linear import LinearModel
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.backtest import backtest, executor as qexec

OUT = "/home/user/Incognito/trading-ai-eval/results/qlib_cn"
os.makedirs(OUT, exist_ok=True)
CACHE = "/home/user/data/cache"
os.makedirs(CACHE, exist_ok=True)
LGB_PARAMS = dict(loss="mse", colsample_bytree=0.8879, learning_rate=0.2, subsample=0.8789,
                  lambda_l1=205.6999, lambda_l2=580.9768, max_depth=8, num_leaves=210, num_threads=4)
EX = dict(limit_threshold=0.095, deal_price="close", open_cost=0.0005, close_cost=0.0015, min_cost=5, freq="day")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def daily_ic(pred: pd.Series, label: pd.Series):
    df = pd.concat([pred.rename("p"), label.rename("y")], axis=1).dropna()
    g = df.groupby(level="datetime")
    ic = g.apply(lambda x: x["p"].corr(x["y"]))
    ric = g.apply(lambda x: x["p"].corr(x["y"], method="spearman"))
    # "accuracy": does the model put a stock on the right side of the day's median return?
    acc = g.apply(lambda x: ((x["p"] > x["p"].median()) == (x["y"] > x["y"].median())).mean())
    # precision of the top-50 picks: share of them that beat the median stock
    def top_prec(x):
        top = x.nlargest(50, "p")
        return (top["y"] > x["y"].median()).mean()
    prec = g.apply(top_prec)
    return pd.DataFrame({"ic": ic, "rank_ic": ric, "median_side_acc": acc, "top50_precision": prec})


def run_backtest(pred: pd.Series, start, end, topk=50, n_drop=5, ex=EX):
    strat = TopkDropoutStrategy(signal=pred, topk=topk, n_drop=n_drop)
    ex_ = qexec.SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
    pm, _ = backtest(start_time=start, end_time=end, strategy=strat, executor=ex_, account=100_000_000,
                     benchmark="SH000300", exchange_kwargs=ex)
    report, _pos = pm["1day"]
    return report


def main():
    qlib.init(provider_uri="/home/user/data/qlib_cn", region=REG_CN, kernels=4)
    log("building Alpha158 features for CSI300 2008-2026 ...")
    handler = Alpha158(instruments="csi300", start_time="2008-01-01", end_time="2026-12-14",
                       fit_start_time="2008-01-01", fit_end_time="2014-12-31")
    log("features built")

    preds = {"lgb": [], "linear": []}
    labels = []
    rep_pred = None
    for Y in range(2017, 2027):
        seg = {"train": (f"{Y-9}-01-01", f"{Y-3}-12-31"), "valid": (f"{Y-2}-01-01", f"{Y-1}-12-31"),
               "test": (f"{Y}-01-01", f"{Y}-12-31")}
        ds = DatasetH(handler, segments=seg)
        m = LGBModel(**LGB_PARAMS)
        m.fit(ds)
        p = m.predict(ds)
        preds["lgb"].append(p)
        lin = LinearModel(estimator="ols")
        lin.fit(ds)
        preds["linear"].append(lin.predict(ds))
        lab = ds.prepare("test", col_set="label", data_key=DataHandlerLP.DK_R).iloc[:, 0]
        labels.append(lab)
        log(f"year {Y}: {len(p)} predictions")
        if Y == 2017:
            # exact benchmark replication: same model, test window extended through 2020-08-01
            ds_b = DatasetH(handler, segments={"train": ("2008-01-01", "2014-12-31"), "valid": ("2015-01-01", "2016-12-31"),
                                               "test": ("2017-01-01", "2020-08-01")})
            rep_pred = m.predict(ds_b)
            rep_lab = ds_b.prepare("test", col_set="label", data_key=DataHandlerLP.DK_R).iloc[:, 0]

    label = pd.concat(labels)
    summary = {}

    # ---- replication of the published window
    r = run_backtest(rep_pred, "2017-01-01", "2020-07-31")
    r.to_csv(f"{OUT}/replication_report.csv")
    ic_rep = daily_ic(rep_pred, rep_lab)
    summary["replication"] = {"IC": ic_rep.ic.mean(), "ICIR": ic_rep.ic.mean() / ic_rep.ic.std(),
                              "RankIC": ic_rep.rank_ic.mean(), "RankICIR": ic_rep.rank_ic.mean() / ic_rep.rank_ic.std()}
    ic_rep.to_csv(f"{OUT}/replication_ic.csv")

    # ---- walk-forward 2017..2026
    for name in ["lgb", "linear"]:
        pred = pd.concat(preds[name])
        pred.to_frame("score").to_parquet(f"{OUT}/pred_{name}.parquet")
        ic = daily_ic(pred, label)
        ic.to_csv(f"{OUT}/ic_{name}.csv")
        rep = run_backtest(pred, "2017-01-03", "2026-12-11")
        rep.to_csv(f"{OUT}/report_{name}.csv")
        log(name, "done")
    label.to_frame("label").to_parquet(f"{OUT}/label.parquet")
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    log("ALL DONE")


if __name__ == "__main__":
    main()

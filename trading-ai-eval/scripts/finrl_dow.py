"""FinRL's official 2026 stock-trading example (DJIA, point-in-time membership), run with its own code and settings,
then tested on two strictly out-of-sample windows and repeated over 5 random seeds per agent.

  past window:    train 2014-01-06 .. 2022-12-31, trade 2023-01-01 .. 2025-12-31
  current window: train 2014-01-06 .. 2025-12-31, trade 2026-01-01 .. 2026-12-11  (FinRL's own config, extended to today)
Agents: A2C, DDPG, PPO, TD3, SAC with FinRL's example hyperparameters and 20k timesteps (as in the example),
plus PPO trained 5x longer (100k timesteps, current window) to check whether more training helps.
"""
import itertools, os, sys, types, time, json
from multiprocessing import Pool
import numpy as np, pandas as pd

FINRL = "/home/user/trading-repos/FinRL"
pkg = types.ModuleType("finrl"); pkg.__path__ = [FINRL + "/finrl"]; sys.modules["finrl"] = pkg
OUT = "/home/user/Incognito/trading-ai-eval/results/finrl"
DATA = "/home/user/data/finrl"
os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True)

WINDOWS = {"past": ("2014-01-06", "2022-12-31", "2023-01-01", "2025-12-31"),
           "current": ("2014-01-06", "2025-12-31", "2026-01-01", "2026-12-12")}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build_data():
    p = f"{DATA}/processed_full.parquet"
    if os.path.exists(p):
        return pd.read_parquet(p)
    from finrl.config import INDICATORS
    from finrl.meta.preprocessor.preprocessors import FeatureEngineer
    import finrl.meta.preprocessor.dow as dow
    from finrl.meta.preprocessor.dow import DOW_30_HISTORICAL_UNIVERSE, add_dow_membership
    from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
    # FinRL bundles membership through 2026-03-20; assume the roster is unchanged after that (stated in the report).
    _orig = dow.get_dow_constituents
    dow.get_dow_constituents = lambda d: (tuple(sorted(dow.DOW_30_TICKER))
                                          if pd.Timestamp(d).normalize() > pd.Timestamp("2026-03-20") else _orig(d))
    df_raw = YahooDownloader(start_date="2014-01-06", end_date="2026-12-12",
                             ticker_list=list(DOW_30_HISTORICAL_UNIVERSE)).fetch_data()
    fe = FeatureEngineer(use_technical_indicator=True, tech_indicator_list=INDICATORS, use_vix=True,
                         use_turbulence=True, user_defined_feature=False, keep_incomplete_tickers=True)
    processed = fe.preprocess_data(df_raw)
    list_ticker = list(DOW_30_HISTORICAL_UNIVERSE)
    list_date = list(pd.date_range(processed["date"].min(), processed["date"].max()).astype(str))
    full = pd.DataFrame(list(itertools.product(list_date, list_ticker)), columns=["date", "tic"]).merge(
        processed, on=["date", "tic"], how="left")
    full = full[full["date"].isin(processed["date"])].sort_values(["date", "tic"])
    full = add_dow_membership(full)
    cols = [c for c in full.columns if c not in {"date", "tic", "is_member"}]
    full[cols] = full.groupby("tic", sort=False)[cols].transform(lambda v: v.ffill().bfill())
    full[cols] = full[cols].fillna(0)
    full["is_member"] = full["is_member"].astype(int)
    full.to_parquet(p)
    return full


def env_kwargs(df):
    from finrl.config import INDICATORS
    n = len(df.tic.unique())
    return {"hmax": 100, "initial_amount": 1000000, "num_stock_shares": [0] * n, "buy_cost_pct": [0.001] * n,
            "sell_cost_pct": [0.001] * n, "state_space": 1 + 2 * n + (len(INDICATORS) + 1) * n, "stock_dim": n,
            "tech_indicator_list": INDICATORS, "action_space": n, "reward_scaling": 1e-4, "member_col": "is_member",
            "print_verbosity": 10**9}


PARAMS = {"a2c": {"n_steps": 5, "ent_coef": 0.01, "learning_rate": 0.0007},
          "ddpg": {"batch_size": 128, "buffer_size": 50000, "learning_rate": 0.001},
          "ppo": {"n_steps": 2048, "ent_coef": 0.01, "learning_rate": 0.00025, "batch_size": 128},
          "td3": {"batch_size": 100, "buffer_size": 1000000, "learning_rate": 0.001},
          "sac": {"batch_size": 128, "buffer_size": 100000, "learning_rate": 0.0001, "learning_starts": 100,
                  "ent_coef": "auto_0.1"}}


def run_one(job):
    window, algo, seed, steps = job
    tag = f"{window}_{algo}_s{seed}_{steps // 1000}k"
    outp = f"{OUT}/runs/{tag}.csv"
    lock = outp + ".lock"
    if os.path.exists(outp) or os.path.exists(lock):
        return tag
    open(lock, "w").close()
    import torch; torch.set_num_threads(1)
    from finrl.agents.stablebaselines3.models import DRLAgent
    from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
    from finrl.meta.preprocessor.preprocessors import data_split
    full = pd.read_parquet(f"{DATA}/processed_full.parquet")
    tr0, tr1, te0, te1 = WINDOWS[window]
    train = data_split(full, tr0, tr1); trade = data_split(full, te0, te1)
    kw = env_kwargs(train)
    env_train, _ = StockTradingEnv(df=train, **kw).get_sb_env()
    agent = DRLAgent(env=env_train)
    model = agent.get_model(algo, model_kwargs=PARAMS[algo], seed=seed, verbose=0)
    t0 = time.time()
    model = agent.train_model(model=model, tb_log_name=tag, total_timesteps=steps)
    e_trade = StockTradingEnv(df=trade, turbulence_threshold=70, risk_indicator_col="vix", **kw)
    acct, _ = DRLAgent.DRL_prediction(model=model, environment=e_trade)
    acct.to_csv(outp, index=False)
    os.remove(lock)
    log(tag, f"{time.time() - t0:.0f}s", "final", round(acct.account_value.iloc[-1]))
    return tag


def main():
    full = build_data()
    log("data", full.shape, full.date.min(), full.date.max(), full.tic.nunique())
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    # current market first; on-policy agents (fast) get 5 seeds, off-policy agents (slow) get 3
    jobs = [(w, a, s, 20000) for s in range(5) for w in ["current", "past"] for a in PARAMS
            if a in ("a2c", "ppo") or s < 3]
    jobs += [("current", "ppo", s, 100000) for s in range(3)]
    nproc = int(os.environ.get("NPROC", "2"))
    with Pool(nproc) as pool:
        for t in pool.imap_unordered(run_one, jobs):
            pass
    log("ALL DONE")


if __name__ == "__main__":
    main()

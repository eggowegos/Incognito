"""Shared performance and significance statistics."""
import numpy as np, pandas as pd
from scipy import stats


def perf(r: pd.Series, periods_per_year: float) -> dict:
    """r = simple per-period returns (net of costs)."""
    r = r.dropna()
    if len(r) < 2:
        return {}
    eq = (1 + r).cumprod()
    years = len(r) / periods_per_year
    cagr = eq.iloc[-1] ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
    vol = r.std() * np.sqrt(periods_per_year)
    sharpe = r.mean() / r.std() * np.sqrt(periods_per_year) if r.std() > 0 else np.nan
    dd = eq / eq.cummax() - 1
    return {"total_return": eq.iloc[-1] - 1, "cagr": cagr, "vol": vol, "sharpe": sharpe,
            "max_drawdown": dd.min(), "calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
            "n": len(r), "years": years}


def sharpe_ci(r: pd.Series, periods_per_year: float, n_boot=2000, block=None, seed=0):
    """Stationary-block bootstrap 95% CI of the annualised Sharpe ratio."""
    r = r.dropna().values
    n = len(r)
    block = block or max(5, int(round(n ** (1 / 3))))
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, dtype=int)
        i = 0
        while i < n:
            start = rng.integers(n)
            L = rng.geometric(1 / block)
            seg = (start + np.arange(L)) % n
            idx[i:i + L] = seg[: n - i]
            i += L
        x = r[idx]
        out[b] = x.mean() / x.std() * np.sqrt(periods_per_year) if x.std() > 0 else 0
    return np.percentile(out, [2.5, 97.5])


def psr(r: pd.Series, sr_benchmark_ann: float, periods_per_year: float) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado): P(true SR > benchmark SR)."""
    r = r.dropna()
    n = len(r)
    sr = r.mean() / r.std()
    srb = sr_benchmark_ann / np.sqrt(periods_per_year)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    den = np.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    return float(stats.norm.cdf((sr - srb) * np.sqrt(n - 1) / den))


def deflated_sr(r: pd.Series, n_trials: int, trial_sr_std_ann: float, periods_per_year: float) -> float:
    """Deflated Sharpe ratio: PSR against the best SR expected by luck among n_trials."""
    emc = 0.5772156649
    z = (1 - emc) * stats.norm.ppf(1 - 1 / n_trials) + emc * stats.norm.ppf(1 - 1 / (n_trials * np.e))
    sr0_ann = trial_sr_std_ann * z
    return psr(r, sr0_ann, periods_per_year)


def hit_rate_test(correct: np.ndarray, p0: float = 0.5) -> dict:
    """Binomial test of directional accuracy vs a baseline accuracy p0."""
    correct = np.asarray(correct, dtype=bool)
    k, n = int(correct.sum()), len(correct)
    res = stats.binomtest(k, n, p0, alternative="greater")
    lo, hi = res.proportion_ci(0.95)
    return {"accuracy": k / n, "n": n, "p_value_vs_baseline": res.pvalue, "ci_low": lo, "ci_high": hi, "baseline": p0}


def by_year(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.year).prod() - 1

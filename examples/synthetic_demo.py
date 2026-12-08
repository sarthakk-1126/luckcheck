"""Runs luckcheck on made-up data so you can see the output. No real market data is used."""
import numpy as np
import pandas as pd

from luckcheck import luck_check

rng = np.random.default_rng(42)
dates = pd.bdate_range("2021-01-01", periods=1000)
universe = pd.DataFrame(rng.normal(0.0004, 0.018, size=(1000, 200)), index=dates,
                        columns=[f"STOCK{i:03d}" for i in range(200)])

# A "strategy" that tried 8 lookback windows and kept the one with the best past result.
best = None
for lookback in (20, 40, 60, 90, 120, 150, 200, 250):
    mom = universe.rolling(lookback).sum().shift(1)
    is_month_start = pd.Series(dates.month, index=dates).diff().ne(0).to_numpy()
    picks = mom[is_month_start].reindex(dates).ffill()
    weights = picks.rank(axis=1, ascending=False).le(20).astype(float)
    weights = weights.div(weights.sum(axis=1).replace(0, np.nan), axis=0)
    ret = (weights.shift(1) * universe).sum(axis=1)
    sharpe = ret.mean() / ret.std() * np.sqrt(252)
    if best is None or sharpe > best[0]:
        best = (sharpe, lookback, ret)

print(f"Best of 8 lookbacks: {best[1]} days")
print(luck_check(best[2], universe, n_holdings=20, rebalance="M", n_random=1000, metric="sharpe",
                 cost_bps=10, tries=8).summary())

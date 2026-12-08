"""Core of luckcheck: compare a strategy against random portfolios drawn from the same universe.

The question it answers: "If I had picked the same number of stocks at random, on the same
rebalance dates, how often would I have done at least as well?" A strategy that cannot beat
most random baskets built the same way has not shown skill, whatever its headline return.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

METRICS = ("total_return", "cagr", "sharpe", "max_drawdown")
PERIODS_PER_YEAR = {"D": 252, "W": 52, "M": 12}


@dataclass(frozen=True)
class LuckResult:
    """Outcome of a luck check. All shares are fractions between 0 and 1."""

    metric: str
    strategy_value: float
    random_median: float
    random_p5: float
    random_p95: float
    beat_share: float
    """Share of random portfolios the strategy did better than (ties count half)."""
    beat_share_ci95: tuple[float, float]
    """95% Wilson interval for beat_share, from the finite number of random portfolios."""
    p_value: float
    """Chance a random portfolio does at least as well: (count + 1) / (n_random + 1)."""
    p_value_after_tries: float
    """p_value adjusted for the number of strategy variants tried (Sidak): 1 - (1 - p) ** tries."""
    tries: int
    n_random: int
    n_holdings: int
    rebalance: str
    periods: int
    random_values: np.ndarray = field(repr=False)

    def summary(self) -> str:
        """Plain-words summary. Describes the test; it is not advice."""
        lo, hi = self.beat_share_ci95
        lines = [
            f"Metric: {self.metric}",
            f"Strategy: {_fmt(self.metric, self.strategy_value)}",
            f"Random portfolios ({self.n_random}, {self.n_holdings} holdings, rebalance {self.rebalance}): "
            f"median {_fmt(self.metric, self.random_median)}, middle 90% "
            f"{_fmt(self.metric, self.random_p5)} to {_fmt(self.metric, self.random_p95)}",
            f"Strategy beat {self.beat_share:.1%} of random portfolios (95% interval {lo:.1%} to {hi:.1%}).",
            f"Chance a random portfolio did at least as well: p = {self.p_value:.3f}",
        ]
        if self.tries > 1:
            lines.append(
                f"After {self.tries} variants tried: p = {self.p_value_after_tries:.3f} "
                "(the more versions you try, the easier it is for one to look good by luck)."
            )
        lines.append("Historical test only. Past results do not indicate future results.")
        return "\n".join(lines)


def _fmt(metric: str, v: float) -> str:
    if metric == "sharpe":
        return f"{v:.2f}"
    return f"{v:.1%}"


def _wilson(k: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _metric(returns: np.ndarray, metric: str, periods_per_year: int) -> np.ndarray:
    """Metric for each column of a (T x N) array of periodic returns."""
    r = np.asarray(returns, dtype=float)
    if r.ndim == 1:
        r = r[:, None]
    growth = np.cumprod(1.0 + r, axis=0)
    if metric == "total_return":
        return growth[-1] - 1.0
    if metric == "cagr":
        years = r.shape[0] / periods_per_year
        return np.where(growth[-1] > 0, growth[-1] ** (1.0 / years) - 1.0, -1.0)
    if metric == "sharpe":
        mu = r.mean(axis=0)
        sd = r.std(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(sd > 0, mu / sd * math.sqrt(periods_per_year), 0.0)
        return s
    if metric == "max_drawdown":
        peak = np.maximum.accumulate(np.vstack([np.ones((1, r.shape[1])), growth]), axis=0)[1:]
        return (growth / peak - 1.0).min(axis=0)  # closer to 0 is better
    raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")


def _period_labels(index: pd.DatetimeIndex, rebalance: str) -> np.ndarray:
    rebalance = rebalance.upper()
    if rebalance == "M":
        return (index.year * 100 + index.month).to_numpy()
    if rebalance == "W":
        iso = index.isocalendar()
        return (iso["year"].to_numpy() * 100 + iso["week"].to_numpy())
    if rebalance == "Q":
        return (index.year * 10 + index.quarter).to_numpy()
    if rebalance in ("Y", "A"):
        return index.year.to_numpy()
    if rebalance == "D":
        return np.arange(len(index))
    raise ValueError("rebalance must be one of D, W, M, Q, Y")


def random_portfolio_returns(
    asset_returns: pd.DataFrame,
    n_holdings: int,
    rebalance: str = "M",
    n_random: int = 1000,
    cost_bps: float = 0.0,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Daily (or per-row) returns of n_random equal-weight random portfolios.

    asset_returns: rows are dates (DatetimeIndex, ascending), columns are assets, values are simple
    returns for that row. NaN means the asset is not tradable on that row.

    At each rebalance date, each portfolio picks n_holdings assets at random from those with a
    return on that first row, holds them equal-weighted (weights drift with prices) until the next
    rebalance. A NaN later in the period counts as a 0% return for that asset. cost_bps is charged
    on traded value at each rebalance (buying the first basket counts as a 100% one-way trade).
    """
    if not isinstance(asset_returns.index, pd.DatetimeIndex):
        raise TypeError("asset_returns must have a DatetimeIndex")
    if n_holdings < 1:
        raise ValueError("n_holdings must be at least 1")
    df = asset_returns.sort_index()
    values = df.to_numpy(dtype=float)
    labels = _period_labels(df.index, rebalance)
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    ends = np.r_[starts[1:], len(df)]
    rng = np.random.default_rng(seed)
    out = np.empty((len(df), n_random))
    prev = None  # previous holdings, (n_random, k) bool membership over assets
    n_assets = values.shape[1]
    for s, e in zip(starts, ends):
        block = values[s:e]
        eligible = np.flatnonzero(~np.isnan(block[0]))
        if len(eligible) < n_holdings:
            raise ValueError(
                f"only {len(eligible)} assets tradable on {df.index[s].date()}, fewer than n_holdings={n_holdings}"
            )
        # random choice without replacement for every portfolio
        keys = rng.random((n_random, len(eligible)))
        pick = eligible[np.argpartition(keys, n_holdings - 1, axis=1)[:, :n_holdings]]
        growth = np.cumprod(1.0 + np.nan_to_num(block, nan=0.0), axis=0)  # (T, assets)
        basket = growth[:, pick].mean(axis=2)  # (T, n_random)
        prev_level = np.vstack([np.ones((1, n_random)), basket[:-1]])
        rets = basket / prev_level - 1.0
        if cost_bps:
            member = np.zeros((n_random, n_assets), dtype=bool)
            np.put_along_axis(member, pick, True, axis=1)
            if prev is None:
                turnover = np.ones(n_random)
            else:
                changed = (member & ~prev).sum(axis=1) / n_holdings
                turnover = 2.0 * changed
            rets[0] = (1.0 + rets[0]) * (1.0 - cost_bps / 1e4 * turnover) - 1.0
            prev = member
        out[s:e] = rets
    return pd.DataFrame(out, index=df.index)


def luck_check(
    strategy_returns: pd.Series,
    asset_returns: pd.DataFrame,
    n_holdings: int,
    rebalance: str = "M",
    n_random: int = 1000,
    metric: str = "sharpe",
    cost_bps: float = 0.0,
    tries: int = 1,
    seed: int | None = 0,
    periods_per_year: int = 252,
) -> LuckResult:
    """How often do random portfolios from the same universe do at least as well as the strategy?

    strategy_returns: per-row simple returns of your strategy (after its own costs), same frequency
    as asset_returns. Only dates present in both are used.
    tries: how many variants of the idea you tested before picking this one. Used to adjust p.
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
    if tries < 1:
        raise ValueError("tries must be at least 1")
    common = strategy_returns.index.intersection(asset_returns.index).sort_values()
    if len(common) < 2:
        raise ValueError("strategy_returns and asset_returns share fewer than 2 dates")
    strat = strategy_returns.reindex(common).fillna(0.0).to_numpy(dtype=float)
    rand = random_portfolio_returns(asset_returns.reindex(common), n_holdings, rebalance, n_random, cost_bps, seed)
    s_val = float(_metric(strat, metric, periods_per_year)[0])
    r_vals = _metric(rand.to_numpy(), metric, periods_per_year)
    below = float((r_vals < s_val).sum())
    ties = float((r_vals == s_val).sum())
    beat = (below + 0.5 * ties) / n_random
    at_least = int((r_vals >= s_val).sum())
    p = (at_least + 1) / (n_random + 1)
    return LuckResult(
        metric=metric,
        strategy_value=s_val,
        random_median=float(np.median(r_vals)),
        random_p5=float(np.percentile(r_vals, 5)),
        random_p95=float(np.percentile(r_vals, 95)),
        beat_share=beat,
        beat_share_ci95=_wilson(below + 0.5 * ties, n_random),
        p_value=p,
        p_value_after_tries=1.0 - (1.0 - p) ** tries,
        tries=tries,
        n_random=n_random,
        n_holdings=n_holdings,
        rebalance=rebalance.upper(),
        periods=len(common),
        random_values=r_vals,
    )

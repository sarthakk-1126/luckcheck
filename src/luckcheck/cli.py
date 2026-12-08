"""Command line: luckcheck --strategy strategy.csv --universe universe.csv --holdings 20"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .core import METRICS, luck_check


def _read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise SystemExit(f"{path}: first column must be dates")
    return df.sort_index()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="luckcheck", description="Compare a strategy with random portfolios from the same universe.")
    p.add_argument("--strategy", required=True, help="CSV: date, then one column of strategy returns (or prices with --prices)")
    p.add_argument("--universe", required=True, help="CSV: date, then one column per asset with returns (or prices with --prices)")
    p.add_argument("--holdings", type=int, required=True, help="number of assets the strategy holds")
    p.add_argument("--rebalance", default="M", choices=["D", "W", "M", "Q", "Y"])
    p.add_argument("--n", type=int, default=1000, help="number of random portfolios (default 1000)")
    p.add_argument("--metric", default="sharpe", choices=METRICS)
    p.add_argument("--cost-bps", type=float, default=0.0, help="cost per unit traded, in basis points")
    p.add_argument("--tries", type=int, default=1, help="how many variants you tested before this one")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prices", action="store_true", help="inputs are prices; convert to returns")
    p.add_argument("--periods-per-year", type=int, default=252)
    a = p.parse_args(argv)
    strat, uni = _read(a.strategy), _read(a.universe)
    if a.prices:
        strat, uni = strat.pct_change(fill_method=None).iloc[1:], uni.pct_change(fill_method=None).iloc[1:]
    res = luck_check(strat.iloc[:, 0], uni, a.holdings, a.rebalance, a.n, a.metric, a.cost_bps, a.tries, a.seed, a.periods_per_year)
    print(res.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())

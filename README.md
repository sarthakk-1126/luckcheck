# luckcheck

**Did your backtest beat random portfolios, or did it just get lucky?**

`luckcheck` compares any strategy with thousands of random portfolios built from the same universe,
with the same number of holdings and the same rebalance dates. If your strategy cannot beat most of
them, its headline return is not evidence of skill, however good it looks.

It also adjusts for **how many versions you tried**. Test 20 variants of an idea and keep the best
one, and something will look good by chance alone. `luckcheck` tells you how much that matters.

```
pip install luckcheck
```

## Quick start

```python
import pandas as pd
from luckcheck import luck_check

# rows = dates, columns = assets, values = daily returns (NaN = not tradable that day)
universe = pd.read_csv("universe_returns.csv", index_col=0, parse_dates=True)
# your strategy's daily returns, after its own costs
strategy = pd.read_csv("strategy_returns.csv", index_col=0, parse_dates=True).iloc[:, 0]

res = luck_check(
    strategy, universe,
    n_holdings=20,      # how many names your strategy holds
    rebalance="M",      # D, W, M, Q or Y
    n_random=1000,      # random portfolios to draw
    metric="sharpe",    # total_return, cagr, sharpe or max_drawdown
    cost_bps=10,        # charged on traded value at each rebalance
    tries=8,            # variants you tested before picking this one
)
print(res.summary())
```

Example output, from `examples/synthetic_demo.py`. That script makes up 200 stocks of pure noise
(no stock has any edge), tries 8 momentum lookbacks and keeps the best one:

```
Best of 8 lookbacks: 250 days
Metric: sharpe
Strategy: 1.71
Random portfolios (1000, 20 holdings, rebalance M): median 1.18, middle 90% 0.47 to 1.97
Strategy beat 84.5% of random portfolios (95% interval 82.1% to 86.6%).
Chance a random portfolio did at least as well: p = 0.156
After 8 variants tried: p = 0.742 (the more versions you try, the easier it is for one to look good by luck).
Historical test only. Past results do not indicate future results.
```

A Sharpe of 1.71 looks impressive. But the data has no signal at all, about one random portfolio in
six did as well, and once you count the eight versions tried, a result this good is what luck alone
would give you most of the time.

## Command line

```
luckcheck --strategy strategy.csv --universe universe.csv --holdings 20 --rebalance M --tries 8
```

Add `--prices` if your CSVs hold prices instead of returns.

## How the random portfolios are built

- At each rebalance date, each portfolio picks `n_holdings` assets at random from those that have a
  return on that date (NaN = not tradable, never picked).
- Holdings are equal-weighted at the rebalance and drift with prices until the next one.
- A NaN later in the period counts as 0% for that asset.
- `cost_bps` is charged on traded value at each rebalance; the first purchase counts as a full trade.
- `beat_share` counts ties as half. `p_value` is `(count + 1) / (n_random + 1)`, so it is never 0.
- `p_value_after_tries` uses the Sidak adjustment: `1 - (1 - p) ** tries`.
- `beat_share_ci95` is a Wilson interval: it shows how much the answer could move with a different set
  of random draws, not how sure we are about the future.

## What it does not do

- It does not fix survivorship bias. If your universe is today's index members applied to the past,
  both your strategy and the random portfolios inherit the same bias. Use point-in-time membership.
- It does not check your strategy for look-ahead bias. That is on the backtest.
- It is not advice and does not say a strategy will work.

## Hosted version

[MarketDeck Research Desk](https://marketdeck.in/desk/) runs this check automatically on Indian
market strategies (Nifty 500, with costs and held-back months), and you can drive it from Claude or
other AI assistants. `luckcheck` is the same idea, open source, for your own data.

Background reading: [we tested how often one simple rule looks great only because it was tried many
times](https://marketdeck.in/intelligence/issues/tries-until-stock-rule-looks-great-india-2026/).

## Licence

MIT. Built by [MarketDeck](https://marketdeck.in).

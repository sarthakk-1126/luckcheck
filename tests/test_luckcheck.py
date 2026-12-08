import numpy as np
import pandas as pd
import pytest

from luckcheck import luck_check, random_portfolio_returns
from luckcheck.cli import main


def universe(n_assets=60, days=500, seed=1, drift_spread=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=days)
    drift = np.linspace(-drift_spread, drift_spread, n_assets)
    r = rng.normal(0.0004 + drift, 0.02, size=(days, n_assets))
    return pd.DataFrame(r, index=idx, columns=[f"A{i}" for i in range(n_assets)])


def test_single_holding_period_matches_hand_calculation():
    idx = pd.bdate_range("2024-01-01", periods=3)
    df = pd.DataFrame({"X": [0.10, 0.0, 0.0], "Y": [-0.10, 0.0, 0.0]}, index=idx)
    out = random_portfolio_returns(df, n_holdings=2, rebalance="Y", n_random=5)
    # both assets held equal-weight: day 1 return is the average
    assert np.allclose(out.iloc[0], 0.0)
    assert np.allclose(out.iloc[1:], 0.0)


def test_weights_drift_within_period():
    idx = pd.bdate_range("2024-01-01", periods=2)
    df = pd.DataFrame({"X": [1.0, 0.10], "Y": [0.0, 0.0]}, index=idx)
    out = random_portfolio_returns(df, n_holdings=2, rebalance="Y", n_random=3)
    # after day 1 X is worth 2, Y 1: day 2 basket return = (2*0.1)/3
    assert np.allclose(out.iloc[1], 0.2 / 3)


def test_deterministic_with_seed():
    u = universe()
    a = random_portfolio_returns(u, 10, n_random=50, seed=7)
    b = random_portfolio_returns(u, 10, n_random=50, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_random_strategy_lands_mid_distribution():
    u = universe()
    strat = random_portfolio_returns(u, 10, n_random=1, seed=123).iloc[:, 0]
    res = luck_check(strat, u, 10, n_random=500, seed=1)
    assert 0.02 < res.beat_share < 0.98
    assert res.p_value > 0.02


def test_hindsight_strategy_beats_almost_all():
    u = universe(drift_spread=0.001)
    best = u.mean().nlargest(10).index  # cheating with hindsight
    strat = u[best].mean(axis=1)
    res = luck_check(strat, u, 10, n_random=500, metric="total_return")
    assert res.beat_share > 0.99
    assert res.p_value < 0.01


def test_tries_adjustment_raises_p():
    u = universe()
    strat = u.iloc[:, :10].mean(axis=1)
    one = luck_check(strat, u, 10, n_random=300, tries=1)
    many = luck_check(strat, u, 10, n_random=300, tries=20)
    assert many.p_value_after_tries >= one.p_value_after_tries
    assert many.p_value_after_tries == pytest.approx(1 - (1 - many.p_value) ** 20)


def test_costs_lower_random_returns():
    u = universe()
    free = random_portfolio_returns(u, 10, n_random=100, cost_bps=0, seed=3)
    paid = random_portfolio_returns(u, 10, n_random=100, cost_bps=50, seed=3)
    assert (paid.add(1).prod() < free.add(1).prod()).all()


def test_nan_assets_never_picked_on_rebalance_day():
    u = universe(n_assets=12, days=60)
    u.iloc[:, :6] = np.nan  # half the universe not tradable
    out = random_portfolio_returns(u, 6, n_random=20)
    assert np.isfinite(out.to_numpy()).all()
    with pytest.raises(ValueError, match="fewer than n_holdings"):
        random_portfolio_returns(u, 7, n_random=5)


@pytest.mark.parametrize("metric", ["total_return", "cagr", "sharpe", "max_drawdown"])
def test_all_metrics_run(metric):
    u = universe(days=120)
    res = luck_check(u.iloc[:, 0], u, 5, n_random=100, metric=metric)
    assert 0.0 <= res.beat_share <= 1.0
    assert res.beat_share_ci95[0] <= res.beat_share <= res.beat_share_ci95[1]
    assert "Past results do not indicate future results" in res.summary()


def test_bad_inputs():
    u = universe(days=30)
    with pytest.raises(ValueError):
        luck_check(u.iloc[:, 0], u, 5, metric="alpha")
    with pytest.raises(ValueError):
        luck_check(u.iloc[:, 0], u, 5, tries=0)
    with pytest.raises(TypeError):
        random_portfolio_returns(u.reset_index(drop=True), 5)


def test_cli(tmp_path, capsys):
    u = universe(days=120)
    u.to_csv(tmp_path / "u.csv")
    u.iloc[:, :5].mean(axis=1).rename("strategy").to_csv(tmp_path / "s.csv")
    assert main(["--strategy", str(tmp_path / "s.csv"), "--universe", str(tmp_path / "u.csv"), "--holdings", "5", "--n", "200", "--tries", "3"]) == 0
    out = capsys.readouterr().out
    assert "beat" in out and "After 3 variants tried" in out

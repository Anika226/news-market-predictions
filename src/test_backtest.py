"""Checks for the backtest and threshold selection.

Run from the project folder:   python src/test_backtest.py
"""
import numpy as np
import pandas as pd

from backtest import ALWAYS_CASH, experiment_files, performance, strategy_returns, wealth_and_drawdown
from strategy_optimization import select_threshold


def test_net_return_charges_cost_only_on_active_days():
    returns, active = strategy_returns([True, False, True], [0.01, 0.02, -0.01], cost=0.0005, invested_fraction=0.5)
    assert np.allclose(returns, [0.5 * 0.0095, 0.0, 0.5 * -0.0105])
    assert active.sum() == 2


def test_returns_compound_and_drawdown_counts_starting_wealth():
    wealth, drawdown = wealth_and_drawdown([-0.10, 0.05, 0.10])
    assert np.allclose(wealth, [0.9, 0.945, 1.0395])
    assert np.isclose(drawdown.min(), -0.10)      # first-day loss is a drawdown from the starting value of 1


def test_always_cash_metrics():
    returns, active = strategy_returns([False] * 4, [0.01, -0.02, 0.03, 0.0], 0.0005, 1.0)
    metrics = performance(returns, active)
    assert metrics["cumulative_return"] == 0 and metrics["daily_volatility"] == 0
    assert metrics["max_drawdown"] == 0 and metrics["n_trades"] == 0
    assert np.isnan(metrics["avg_return_per_active_day"])


def test_ties_go_to_always_cash_when_no_threshold_trades():
    probabilities = pd.Series([0.40, 0.45, 0.49])
    best = select_threshold(probabilities, pd.Series([0.01, 0.02, 0.03]), 0.0005, 1.0, 1.0)
    assert best["threshold"] == ALWAYS_CASH


def test_volatility_limit_excludes_riskier_thresholds():
    probabilities = pd.Series([0.505, 0.505, 0.555, 0.555])
    intraday_return = pd.Series([0.05, -0.04, 0.01, 0.01])
    unlimited = select_threshold(probabilities, intraday_return, 0.0, 1.0, 1.0)
    limited = select_threshold(probabilities, intraday_return, 0.0, 0.01, 1.0)
    assert unlimited["threshold"] == 0.50                         # trades all four days, highest return
    assert limited["threshold"] == 0.55                           # only the two calm days fit the limit
    assert limited["daily_volatility"] <= 0.01


def test_extended_run_keeps_original_policies_and_writes_separate_files():
    original, extended = experiment_files(), experiment_files(extended=True)
    assert original["policies"].items() <= extended["policies"].items()
    for key in ["validation", "test", "thresholds"]:
        assert original[key] != extended[key]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("all backtest tests passed")

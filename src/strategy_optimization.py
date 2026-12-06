"""Choose each policy's probability threshold using the 2014 validation predictions only.

Run from the project folder:   python src/strategy_optimization.py
                               python src/strategy_optimization.py --extended   (TA-feedback models)

For every scenario, each policy gets the threshold with the highest compounded 2014 net
return whose daily volatility stays within the limit. Ties go to lower volatility, then
fewer trades, then the higher threshold. Always-cash (zero volatility) is always allowed.

Scenarios = the baseline plus one changed assumption at a time:
  baseline           0.05% round-trip cost, volatility limit 100%, 100% of capital invested
  trading cost       0%, 0.025%, 0.10%, 0.20%
  volatility limit   50%, 75% of 2014 always-long volatility
  capital invested   50%

Creates
  outputs/tables/selected_thresholds.csv            fixed rules used by backtest.py
  outputs/tables/selected_thresholds_extended.csv   same, with --extended
"""
import argparse

import pandas as pd

from backtest import ALWAYS_CASH, experiment_files, performance, strategy_returns

THRESHOLDS = [round(0.50 + 0.01 * i, 2) for i in range(11)] + [ALWAYS_CASH]   # 0.50, 0.51, ..., 0.60, cash

BASELINE = {"cost": 0.0005, "vol_limit_share": 1.0, "invested_fraction": 1.0}
COSTS = [0.0, 0.00025, 0.0005, 0.001, 0.002]
VOL_LIMIT_SHARES = [0.5, 0.75, 1.0]
INVESTED_FRACTIONS = [0.5, 1.0]


def make_scenarios():
    """Baseline plus one changed assumption at a time."""
    scenarios = [{"scenario": "Baseline", "analysis": "baseline", **BASELINE}]
    for cost in COSTS:
        if cost != BASELINE["cost"]:
            scenarios.append({"scenario": f"Cost {cost:.3%}", "analysis": "cost", **BASELINE, "cost": cost})
    for share in VOL_LIMIT_SHARES:
        if share != BASELINE["vol_limit_share"]:
            scenarios.append({"scenario": f"Volatility limit {share:.0%}", "analysis": "volatility",
                              **BASELINE, "vol_limit_share": share})
    for fraction in INVESTED_FRACTIONS:
        if fraction != BASELINE["invested_fraction"]:
            scenarios.append({"scenario": f"{fraction:.0%} invested", "analysis": "allocation",
                              **BASELINE, "invested_fraction": fraction})
    return scenarios


def select_threshold(probabilities, intraday_return, cost, vol_limit, invested_fraction):
    """Best threshold in THRESHOLDS for one policy, with its validation metrics."""
    grid = []
    for threshold in THRESHOLDS:
        returns, active = strategy_returns(probabilities > threshold, intraday_return, cost, invested_fraction)
        grid.append({"threshold": threshold, **performance(returns, active)})
    grid = pd.DataFrame(grid)

    feasible = grid[grid["daily_volatility"] <= vol_limit + 1e-12].copy()    # tolerance for rounding error
    feasible["rounded_return"] = feasible["cumulative_return"].round(12)
    best = feasible.sort_values(
        ["rounded_return", "daily_volatility", "n_trades", "threshold"],
        ascending=[False, True, True, False],
    )
    return best.iloc[0].drop("rounded_return")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true", help="use the TA-feedback models and _extended files")
    files = experiment_files(parser.parse_args().extended)

    validation = pd.read_csv(files["validation"], parse_dates=["session_date"])
    assert validation["session_date"].dt.year.eq(2014).all(), "threshold selection must use 2014 only"

    # Limits are shares of the 2014 always-long volatility at 100% invested (cost does not change it).
    always_long_volatility = validation["intraday_return"].std()

    rows = []
    for scenario in make_scenarios():
        vol_limit = scenario["vol_limit_share"] * always_long_volatility
        for policy, column in files["policies"].items():
            best = select_threshold(validation[column], validation["intraday_return"],
                                    scenario["cost"], vol_limit, scenario["invested_fraction"])
            rows.append({
                **scenario, "vol_limit": vol_limit, "policy": policy, "probability_column": column,
                "threshold": best["threshold"],
                **best.drop("threshold").add_prefix("validation_"),
            })

    selected = pd.DataFrame(rows)
    selected.to_csv(files["thresholds"], index=False)
    print(selected[["scenario", "policy", "threshold", "validation_cumulative_return",
                    "validation_daily_volatility", "validation_n_trades"]].to_string(index=False))

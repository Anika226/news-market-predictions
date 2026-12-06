"""Backtest the trading rules chosen by strategy_optimization.py.

Run from the project folder, after strategy_optimization.py:
    python src/backtest.py              2014 validation only
    python src/backtest.py --test       also the 2015 - July 2016 test period (final run only)
    python src/backtest.py --extended   same, for the TA-feedback models (adds news-only and
                                        sentiment models); every output file gets an _extended suffix

Rule: buy the Dow at the open and sell at the close when the predicted probability
of an up day is above the threshold, otherwise hold cash (earning zero).
    net daily return = invested fraction * (intraday return - round-trip cost) on active days

Creates
  outputs/tables/strategy_results.csv           baseline assumptions, every strategy
  outputs/tables/trading_cost_sensitivity.csv   one row per cost and strategy
  outputs/tables/risk_sensitivity.csv           volatility-limit and capital-allocation cases
  outputs/figures/cumulative_returns.png
  outputs/figures/drawdown_plot.png
  outputs/figures/cost_sensitivity.png
  (with --extended, the same files with an _extended suffix)
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SHUFFLE_SEEDS = [42, 43, 44, 45, 46]
POLICIES = {
    "Price Only": "p_price",
    "Price + News": "p_combined",
    **{f"Shuffled News (seed {seed})": f"p_shuffled_{seed}" for seed in SHUFFLE_SEEDS},
}
EXTENDED_POLICIES = {
    **POLICIES,
    "News Only": "p_news_only",
    "News + Sentiment": "p_news_sentiment",
    "Price + News + Sentiment": "p_combined_sentiment",
}
ALWAYS_CASH = 1.0   # probabilities are never above 1, so this threshold never trades


def experiment_files(extended=False):
    """Policies and file paths; the extended run writes *_extended files so the original results stay unchanged."""
    suffix = "_extended" if extended else ""
    return {
        "suffix": suffix,
        "policies": EXTENDED_POLICIES if extended else POLICIES,
        "validation": f"outputs/predictions/validation_predictions_2014{suffix}.csv",
        "test": f"outputs/predictions/test_predictions{suffix}.csv",
        "thresholds": f"outputs/tables/selected_thresholds{suffix}.csv",
    }


# ---------------------------------------------------------------- Core calculations
def strategy_returns(active, intraday_return, cost, invested_fraction):
    """Daily net returns: invested fraction * (intraday return - cost) on active days, 0 otherwise."""
    active = np.asarray(active, dtype=bool)
    returns = np.where(active, invested_fraction * (np.asarray(intraday_return) - cost), 0.0)
    return returns, active


def wealth_and_drawdown(returns):
    """Portfolio value (starting at 1) and drawdown from the running peak after each day."""
    wealth = np.cumprod(1 + np.asarray(returns))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]   # starting wealth counts as a peak
    return wealth, wealth / peak - 1


def performance(returns, active):
    """Summary metrics for one strategy's daily net returns."""
    returns = np.asarray(returns)
    wealth, drawdown = wealth_and_drawdown(returns)
    n_trades = int(active.sum())
    return {
        "cumulative_return": wealth[-1] - 1,
        "daily_volatility": returns.std(ddof=1),
        "max_drawdown": drawdown.min(),
        "n_trades": n_trades,
        "pct_days_invested": n_trades / len(returns),
        "avg_return_per_active_day": returns[active].mean() if n_trades > 0 else np.nan,
    }


# ---------------------------------------------------------------- Apply the fixed rules to one period
def load_predictions(path):
    """Prediction file plus the close-to-close return needed for buy-and-hold."""
    predictions = pd.read_csv(path, parse_dates=["session_date"])
    prices = pd.read_csv("data/processed/session_master.csv", parse_dates=["session_date"])
    prices["close_to_close"] = prices["close"].pct_change()
    return predictions.merge(
        prices[["session_date", "close_to_close"]], on="session_date", how="left", validate="one_to_one"
    )


def run_period(predictions, period, selected):
    """Metrics for every scenario and strategy, plus the baseline daily returns for the figures."""
    rows = []
    baseline_returns = pd.DataFrame(index=predictions["session_date"])
    n_days = len(predictions)

    for scenario, rules in selected.groupby("scenario", sort=False):
        settings = rules.iloc[0]
        cost, fraction = settings["cost"], settings["invested_fraction"]

        strategies = {
            "Always Cash": (np.zeros(n_days, dtype=bool), np.nan),
            "Always Long (intraday)": (np.ones(n_days, dtype=bool), np.nan),
        }
        for rule in rules.itertuples():
            strategies[rule.policy] = (predictions[rule.probability_column] > rule.threshold, rule.threshold)

        daily = {}
        for strategy, (active, threshold) in strategies.items():
            returns, active = strategy_returns(active, predictions["intraday_return"], cost, fraction)
            daily[strategy] = returns
            rows.append({"scenario": scenario, "strategy": strategy, "threshold": threshold,
                         **performance(returns, active)})

        # Buy-and-hold also earns overnight moves; it pays one round trip, on the first day.
        returns = fraction * predictions["close_to_close"].to_numpy()
        returns[0] -= fraction * cost
        daily["Buy and Hold (includes overnight)"] = returns
        rows.append({
            "scenario": scenario, "strategy": "Buy and Hold (includes overnight)", "threshold": np.nan,
            **performance(returns, np.ones(n_days, dtype=bool)), "n_trades": 1,
        })

        if settings["analysis"] == "baseline":
            for strategy, returns in daily.items():
                baseline_returns[strategy] = returns

    results = pd.DataFrame(rows).merge(
        selected[["scenario", "analysis", "cost", "vol_limit_share", "invested_fraction"]].drop_duplicates(),
        on="scenario",
    )
    results.insert(0, "period", period)
    return add_shuffled_summary(results), baseline_returns


def add_shuffled_summary(results):
    """Mean, min and max over the five shuffled-news runs, and the news-minus-price return gap."""
    keys = ["period", "scenario", "analysis", "cost", "vol_limit_share", "invested_fraction"]
    metrics = ["cumulative_return", "daily_volatility", "max_drawdown",
               "n_trades", "pct_days_invested", "avg_return_per_active_day"]
    shuffled = results[results["strategy"].str.startswith("Shuffled News (seed")]
    summaries = [
        shuffled.groupby(keys, sort=False)[metrics].agg(stat).reset_index().assign(strategy=f"Shuffled News ({stat} of 5)")
        for stat in ["mean", "min", "max"]
    ]
    scenario_order = {scenario: i for i, scenario in enumerate(results["scenario"].unique())}
    results = pd.concat([results, *summaries], ignore_index=True).sort_values(
        "scenario", key=lambda s: s.map(scenario_order), kind="stable")

    returns = results.pivot_table(index="scenario", columns="strategy", values="cumulative_return")
    news_value = returns["Price + News"] - returns["Price Only"]
    results["news_minus_price_return"] = results["scenario"].map(news_value)
    return results


# ---------------------------------------------------------------- Figures
BLUE = "#257de0"
LINES = {
    "Always Long (intraday)": {"color": "black"},
    "Buy and Hold (includes overnight)": {"color": "gray", "linestyle": "--"},
    "Price Only": {"color": "#e0892b"},
    "Price + News": {"color": BLUE, "linewidth": 2},
    "News Only": {"color": "#228833"},
    "News + Sentiment": {"color": "#CC6677"},
    "Price + News + Sentiment": {"color": "#882255", "linewidth": 2},
}


def plot_paths(baseline_returns, ylabel, title, path, drawdown=False):
    """One panel per period with the baseline wealth (or drawdown) path of each strategy."""
    fig, axes = plt.subplots(1, len(baseline_returns), figsize=(8 * len(baseline_returns), 5),
                             layout="constrained", squeeze=False)
    for ax, (period, daily) in zip(axes[0], baseline_returns.items()):
        for strategy in daily.columns:
            wealth, dd = wealth_and_drawdown(daily[strategy])
            values = 100 * (dd if drawdown else wealth - 1)
            if strategy.startswith("Shuffled News"):
                label = "Shuffled News (5 runs)" if strategy.endswith("42)") else None
                ax.plot(daily.index, values, color="lightgray", linewidth=1, label=label)
            elif strategy in LINES:
                ax.plot(daily.index, values, label=strategy, **LINES[strategy])
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set(title=period, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(title, fontsize=14)
    fig.savefig(path, dpi=150)


def plot_cost_sensitivity(results, path):
    periods = results["period"].unique()
    fig, axes = plt.subplots(1, len(periods), figsize=(8 * len(periods), 5), layout="constrained", squeeze=False)
    for ax, period in zip(axes[0], periods):
        by_cost = results[results["period"] == period].pivot_table(
            index="cost", columns="strategy", values="cumulative_return") * 100
        x = by_cost.index * 100
        ax.fill_between(x, by_cost["Shuffled News (min of 5)"], by_cost["Shuffled News (max of 5)"],
                        color="lightgray", label="Shuffled News (range of 5)")
        ax.plot(x, by_cost["Shuffled News (mean of 5)"], color="gray", marker="o", label="Shuffled News (mean of 5)")
        for strategy in LINES:
            if strategy in by_cost.columns and strategy != "Buy and Hold (includes overnight)":
                ax.plot(x, by_cost[strategy], marker="o", label=strategy, **LINES[strategy])
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set(title=period, xlabel="Round-trip trading cost (%)", ylabel="Cumulative net return (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Net return by trading cost (thresholds re-chosen on 2014 for each cost)", fontsize=14)
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------- Run
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="also evaluate the 2015 - July 2016 test period")
    parser.add_argument("--extended", action="store_true", help="use the TA-feedback models and _extended files")
    args = parser.parse_args()
    files = experiment_files(args.extended)
    suffix = files["suffix"]

    selected = pd.read_csv(files["thresholds"])
    periods = {"Validation 2014 (thresholds chosen on this year)": files["validation"]}
    if args.test:
        periods["Test 2015 - July 2016"] = files["test"]

    all_results, baseline_returns = [], {}
    for period, path in periods.items():
        results, baseline_returns[period] = run_period(load_predictions(path), period, selected)
        all_results.append(results)
    results = pd.concat(all_results, ignore_index=True)

    main_strategies = ~results["strategy"].str.startswith("Shuffled News (seed")
    results[results["analysis"] == "baseline"].to_csv(f"outputs/tables/strategy_results{suffix}.csv", index=False)
    period_order = {period: i for i, period in enumerate(periods)}
    cost_results = results[results["analysis"].isin(["baseline", "cost"]) & main_strategies].sort_values(
        ["period", "cost"], key=lambda col: col.map(period_order) if col.name == "period" else col, kind="stable")
    cost_results.to_csv(f"outputs/tables/trading_cost_sensitivity{suffix}.csv", index=False)
    results[results["analysis"].isin(["baseline", "volatility", "allocation"]) & main_strategies].to_csv(
        f"outputs/tables/risk_sensitivity{suffix}.csv", index=False)

    plot_paths(baseline_returns, "Cumulative net return (%)",
               "Cumulative net return, baseline assumptions (0.05% cost, 100% invested)",
               f"outputs/figures/cumulative_returns{suffix}.png")
    plot_paths(baseline_returns, "Drawdown from previous peak (%)",
               "Drawdown, baseline assumptions (0.05% cost, 100% invested)",
               f"outputs/figures/drawdown_plot{suffix}.png", drawdown=True)
    plot_cost_sensitivity(cost_results, f"outputs/figures/cost_sensitivity{suffix}.png")

    columns = ["period", "strategy", "threshold", "cumulative_return", "daily_volatility", "max_drawdown", "n_trades"]
    print(results.loc[(results["analysis"] == "baseline") & main_strategies, columns].to_string(index=False))

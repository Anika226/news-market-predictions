"""Checks for the data-preparation step.

Run from the repository root with either

    python -m tests.test_prepare_data
    pytest tests
"""
import numpy as np
import pandas as pd

from src import config
from src.prepare_data import (
    attach_sessions,
    build_session_master,
    build_trading_calendar,
    clean_headline_text,
    load_headlines,
    load_kaggle_label,
    load_prices,
)
from src.price_features import PRICE_FEATURE_COLUMNS, RETURN_VOL_FEATURES, add_price_features
from src.splits import assign_splits, expanding_window_folds


def _build():
    prices = load_prices()
    headlines = load_headlines()
    calendar = build_trading_calendar(prices["session_date"], headlines["news_date"].min())
    headline_map = attach_sessions(headlines, calendar, prices["session_date"])
    master = build_session_master(prices, headline_map, load_kaggle_label())
    return prices, calendar, headline_map, master


def test_features_never_use_the_current_or_future_sessions():
    """Scrambling prices from session k onward must not change features up to k."""
    prices = load_prices()
    baseline = add_price_features(prices)
    rng = np.random.default_rng(0)
    for k in (25, 400, 1200, len(prices) - 1):
        scrambled = prices.copy()
        noise = rng.uniform(0.5, 1.5, size=len(prices) - k)
        for column in ("open", "high", "low", "close"):
            scrambled.loc[k:, column] = scrambled.loc[k:, column].to_numpy() * noise
        scrambled.loc[k:, "volume"] = 1
        changed = add_price_features(scrambled)
        pd.testing.assert_frame_equal(
            baseline.loc[:k, PRICE_FEATURE_COLUMNS], changed.loc[:k, PRICE_FEATURE_COLUMNS]
        )


def test_feature_values_match_a_hand_calculation():
    prices = load_prices()
    features = add_price_features(prices)
    close = prices["close"].to_numpy()
    for t in (21, 500, 1988):
        daily = close[t - 20:t] / close[t - 21:t - 1] - 1      # the 20 returns ending at t-1
        expected = {
            "ret_1d": close[t - 1] / close[t - 2] - 1,
            "ret_5d": close[t - 1] / close[t - 6] - 1,
            "ret_20d": close[t - 1] / close[t - 21] - 1,
            "vol_5d": np.std(daily[-5:], ddof=1),
            "vol_20d": np.std(daily, ddof=1),
        }
        for name, value in expected.items():
            assert np.isclose(features.loc[t, name], value, rtol=1e-12, atol=1e-15), (t, name)
    # the first 21 sessions lack a full 20-day history, every later one has it
    assert not features.loc[:20, "features_complete"].any()
    assert features.loc[21:, "features_complete"].all()
    assert features.loc[21:, RETURN_VOL_FEATURES].notna().all().all()


def test_headlines_map_to_the_next_session_strictly_after_their_date():
    prices, calendar, headline_map, _ = _build()
    assert (headline_map["session_date"] > headline_map["news_date"]).all()
    assert (headline_map["session_date_delayed"] > headline_map["session_date"]).all()

    # no trading day is skipped between a headline's date and its session
    calendar_values = calendar.values
    news = headline_map["news_date"].to_numpy()
    session = headline_map["session_date"].to_numpy()
    after_news = np.searchsorted(calendar_values, news, side="right")
    at_session = np.searchsorted(calendar_values, session, side="left")
    assert (after_news == at_session).all()
    # the delayed session is exactly one trading day later
    at_delayed = np.searchsorted(calendar_values, headline_map["session_date_delayed"].to_numpy(), side="left")
    assert (at_delayed == at_session + 1).all()

    def session_for(date):
        rows = headline_map.loc[headline_map["news_date"] == pd.Timestamp(date), "session_date"].unique()
        assert len(rows) == 1
        return pd.Timestamp(rows[0])

    assert session_for("2015-01-05") == pd.Timestamp("2015-01-06")   # Monday -> Tuesday
    assert session_for("2015-01-09") == pd.Timestamp("2015-01-12")   # Friday -> Monday
    assert session_for("2015-01-10") == pd.Timestamp("2015-01-12")   # Saturday -> Monday
    assert session_for("2015-01-11") == pd.Timestamp("2015-01-12")   # Sunday -> Monday
    assert session_for("2014-11-26") == pd.Timestamp("2014-11-28")   # day before Thanksgiving
    assert session_for("2014-11-27") == pd.Timestamp("2014-11-28")   # Thanksgiving (closed)
    for day in ("2012-10-26", "2012-10-27", "2012-10-28", "2012-10-29", "2012-10-30"):
        assert session_for(day) == pd.Timestamp("2012-10-31")        # Hurricane Sandy closure
    assert session_for("2008-08-07") == prices["session_date"].min()  # first session's news
    # edges are flagged, not silently attached to the first or last session
    assert not headline_map.loc[headline_map["news_date"] < "2008-08-07", "session_in_sample"].any()
    assert not headline_map.loc[headline_map["news_date"] == "2016-07-01", "session_in_sample"].any()


def test_outcome_and_backtest_return():
    _, _, _, master = _build()
    assert (master["target_up"] == (master["close"] > master["open"]).astype(int)).all()
    assert np.allclose(master["intraday_return"], (master["close"] - master["open"]) / master["open"])
    # the sign of the return and the label agree; a flat session is labelled 0
    assert ((master["intraday_return"] > 0) == (master["target_up"] == 1)).all()


def test_master_has_one_row_per_trading_session():
    prices, _, _, master = _build()
    assert len(master) == len(prices) == 1989
    assert master["session_date"].is_unique and master["session_date"].is_monotonic_increasing
    assert (master["n_headlines"] > 0).all()
    assert (master["news_window_end"] < master["session_date"]).all()
    # every session's news window starts on the previous session's date
    previous_session = master["session_date"].shift(1)
    assert (master["news_window_start"].iloc[1:] == previous_session.iloc[1:]).all()


def test_splits_are_fixed_by_session_date():
    _, _, _, master = _build()
    development = master[master["split"] == "development"]
    test = master[master["split"] == "test"]
    assert development["session_date"].max() == pd.Timestamp("2014-12-31")
    assert test["session_date"].min() == pd.Timestamp("2015-01-02")
    assert len(development) + len(test) == len(master)
    assert set(master["validation_year"].dropna().astype(int)) == set(config.VALIDATION_YEARS)
    assert master.loc[master["split"] == "test", "validation_year"].isna().all()

    for year, train_index, validation_index in expanding_window_folds(master):
        train, validation = master.loc[train_index], master.loc[validation_index]
        assert train["session_date"].max() < validation["session_date"].min()
        assert (validation["session_date"].dt.year == year).all()
        assert (train["split"] == "development").all() and (validation["split"] == "development").all()


def test_headline_cleaning():
    assert clean_headline_text("b'BREAKING: Musharraf to be impeached.'") == "BREAKING: Musharraf to be impeached."
    assert clean_headline_text('b"Georgia \'downs two Russian warplanes\'"') == "Georgia 'downs two Russian warplanes'"
    assert clean_headline_text(r"b'Man arrested under new G20 \r\nlaw'") == "Man arrested under new G20 law"
    assert clean_headline_text("S&amp;P cuts rating\r\n") == "S&P cuts rating"
    assert clean_headline_text("  two   spaces\there ") == "two spaces here"
    assert clean_headline_text("b'        '") == ""
    assert clean_headline_text("Plain headline") == "Plain headline"


def test_saved_csv_files_load_back_with_the_same_values():
    from src.load_data import load_headline_map, load_session_master

    _, _, headline_map, master = _build()
    saved = load_session_master()
    assert list(saved.columns) == list(master.columns) and len(saved) == len(master)
    assert (saved["session_date"] == master["session_date"]).all()
    assert (saved["target_up"] == master["target_up"]).all()
    assert (saved["split"] == master["split"]).all()
    for column in ["intraday_return"] + RETURN_VOL_FEATURES:
        assert np.allclose(saved[column], master[column], rtol=1e-12, atol=0, equal_nan=True), column

    saved_headlines = load_headline_map()
    assert len(saved_headlines) == len(headline_map)
    assert (saved_headlines["headline"] == headline_map["headline"]).all()
    assert (saved_headlines["session_date"] == headline_map["session_date"]).all()
    assert (saved_headlines["session_in_sample"] == headline_map["session_in_sample"]).all()


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} checks passed")

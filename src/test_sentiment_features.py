"""Checks for the daily sentiment aggregation.

Run from the project folder:   python src/test_sentiment_features.py
"""
import numpy as np
import pandas as pd

from sentiment_features import aggregate_daily_sentiment


def test_sentiment_is_positive_minus_negative_averaged_by_session():
    headlines = pd.DataFrame({"session_date": pd.to_datetime(["2014-01-02", "2014-01-02", "2014-01-03"])})
    probabilities = np.array([
        [0.7, 0.1, 0.2],     # positive, negative, neutral
        [0.1, 0.5, 0.4],
        [0.0, 0.0, 1.0],
    ])
    sessions = pd.DataFrame({"session_date": pd.to_datetime(["2014-01-02", "2014-01-03"])})

    daily = aggregate_daily_sentiment(headlines, probabilities, sessions)

    assert list(daily.columns) == ["session_date", "sentiment_mean", "neutral_prob_mean"]
    assert np.allclose(daily["sentiment_mean"], [(0.6 - 0.4) / 2, 0.0])
    assert np.allclose(daily["neutral_prob_mean"], [0.3, 1.0])


def test_session_without_headlines_is_an_error():
    headlines = pd.DataFrame({"session_date": pd.to_datetime(["2014-01-02"])})
    sessions = pd.DataFrame({"session_date": pd.to_datetime(["2014-01-02", "2014-01-03"])})
    try:
        aggregate_daily_sentiment(headlines, np.array([[0.2, 0.3, 0.5]]), sessions)
    except ValueError:
        return
    raise AssertionError("expected a ValueError for a session without headlines")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("all sentiment feature tests passed")

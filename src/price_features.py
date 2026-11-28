"""Price-only features that are known BEFORE the session opens.

Timing rule: every feature for session t is built from closing prices up to
and including session t-1. Nothing from session t itself (its open, high,
low, close or volume) is used, because the model's decision is made before
session t opens.

All returns are simple close-to-close returns: r_t = close_t / close_{t-1} - 1.
"""
import pandas as pd

from src.config import LONG_WINDOW, SHORT_WINDOW

# Momentum and volatility features.
RETURN_VOL_FEATURES = ["ret_1d", "ret_5d", "ret_20d", "vol_5d", "vol_20d"]

# Day-of-week indicators. All five are written to the file, but the model list
# below leaves Monday out as the baseline: five dummies that always sum to 1
# are perfectly collinear with the regression intercept.
DOW_COLUMNS = ["dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri"]
DOW_FEATURES = ["dow_tue", "dow_wed", "dow_thu", "dow_fri"]

# The list Person 3 should import for the price-only model.
PRICE_FEATURE_COLUMNS = RETURN_VOL_FEATURES + DOW_FEATURES


def add_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Add pre-open price features to a table of daily prices.

    Parameters
    ----------
    prices : DataFrame with columns ``session_date`` and ``close``, one row per
        trading session, sorted by date ascending.

    Returns
    -------
    A copy of ``prices`` with these columns added:

    ret_1d   prior session's return:        close[t-1] / close[t-2]  - 1
    ret_5d   return over the prior 5 days:  close[t-1] / close[t-6]  - 1
    ret_20d  return over the prior 20 days: close[t-1] / close[t-21] - 1
    vol_5d   std. dev. of the 5 daily returns ending at t-1  (daily units)
    vol_20d  std. dev. of the 20 daily returns ending at t-1 (daily units)
    day_of_week, dow_mon..dow_fri   weekday of session t (known in advance)
    features_complete   False for the first 21 sessions, which do not have
                        enough price history for the 20-day features
    """
    if not prices["session_date"].is_monotonic_increasing:
        raise ValueError("prices must be sorted by session_date ascending")

    df = prices.copy()
    close = df["close"]

    # Daily return of each session. It uses that session's own close, so it is
    # only allowed into a feature after being shifted back one session.
    daily_return = close / close.shift(1) - 1
    last_close = close.shift(1)  # most recent close known before session t opens

    df["ret_1d"] = daily_return.shift(1)
    df["ret_5d"] = last_close / close.shift(1 + SHORT_WINDOW) - 1
    df["ret_20d"] = last_close / close.shift(1 + LONG_WINDOW) - 1

    # Sample standard deviation (ddof=1) of the last N daily returns, then
    # shifted one session so the window ends at t-1, not t.
    df["vol_5d"] = daily_return.rolling(SHORT_WINDOW).std().shift(1)
    df["vol_20d"] = daily_return.rolling(LONG_WINDOW).std().shift(1)

    # Calendar features: the weekday of the session is known ahead of time.
    df["day_of_week"] = df["session_date"].dt.dayofweek.astype("int8")  # 0 = Monday
    for number, column in enumerate(DOW_COLUMNS):
        df[column] = (df["day_of_week"] == number).astype("int8")

    df["features_complete"] = df[RETURN_VOL_FEATURES].notna().all(axis=1)
    return df

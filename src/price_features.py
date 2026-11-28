"""Price-only features for each trading day.

Rule: a feature for day t may only use closing prices up to day t-1,
because we make our prediction before day t's market opens.
"""


def add_price_features(prices):
    """Add return, volatility and day-of-week columns to the price table.

    `prices` must be sorted oldest to newest and have a `close` column.
    """
    close = prices["close"]
    yesterday_close = close.shift(1)               # last close we know before today opens
    daily_return = close / close.shift(1) - 1      # each day's close-to-close return

    # Returns over the last 1, 5 and 20 trading days, ending yesterday.
    prices["ret_1d"] = yesterday_close / close.shift(2) - 1
    prices["ret_5d"] = yesterday_close / close.shift(6) - 1
    prices["ret_20d"] = yesterday_close / close.shift(21) - 1

    # Volatility = standard deviation of the last 5 / 20 daily returns, ending yesterday.
    # shift(1) drops today's return so only past days are in the window.
    prices["vol_5d"] = daily_return.shift(1).rolling(5).std()
    prices["vol_20d"] = daily_return.shift(1).rolling(20).std()

    # 0 = Monday ... 4 = Friday. Known in advance, so it is safe to use.
    prices["day_of_week"] = prices["session_date"].dt.dayofweek
    return prices

"""Build the clean session-level dataset that the whole project uses.

Run from the repository root:

    python -m src.prepare_data

Writes
------
data/processed/session_master.parquet        one row per trading session
data/processed/headline_session_map.parquet  one row per headline + its session
data/processed/session_calendar.parquet      one row per calendar day + its session
outputs/tables/data_quality_summary.csv
outputs/figures/data_overview.png

Timing rule used everywhere
---------------------------
A headline dated D belongs to the first trading session strictly AFTER D.
Monday's headlines predict Tuesday's session; Friday, Saturday and Sunday
headlines all predict Monday's session; holiday headlines roll forward the
same way. Headlines are never paired with the session of their own date.
"""
import ast
import html
import re

import numpy as np
import pandas as pd

from src import config
from src.data_overview import build_quality_table, compute_quality_stats, make_data_overview
from src.price_features import add_price_features
from src.splits import assign_splits


# ---------------------------------------------------------------------------
# 1. Prices
# ---------------------------------------------------------------------------
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]


def load_prices(path=config.DJIA_FILE) -> pd.DataFrame:
    """Load the DJIA table, standardise names, sort oldest-first and validate.

    The checks raise an error instead of silently repairing anything: the raw
    file is clean, so a failure here means the input file changed.
    """
    df = pd.read_csv(path).rename(
        columns={
            "Date": "session_date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
            "Adj Close": "adj_close",
        }
    )
    df["session_date"] = pd.to_datetime(df["session_date"], format="%Y-%m-%d").astype("datetime64[ns]")
    df = df.sort_values("session_date").reset_index(drop=True)  # raw file is newest-first

    if df.isna().any().any():
        raise ValueError("price file has missing values")
    if df["session_date"].duplicated().any():
        raise ValueError("price file has duplicate dates")
    if (df["session_date"].dt.dayofweek >= 5).any():
        raise ValueError("price file has weekend dates")
    if (df[PRICE_COLUMNS] <= 0).any().any():
        raise ValueError("price file has non-positive values")
    tolerance = 1e-6
    high_ok = df["high"] >= df[["open", "close"]].max(axis=1) - tolerance
    low_ok = df["low"] <= df[["open", "close"]].min(axis=1) + tolerance
    if not (high_ok & low_ok).all():
        raise ValueError("price file has rows where high/low do not bracket open/close")
    return df


# ---------------------------------------------------------------------------
# 2. Headlines
# ---------------------------------------------------------------------------
_BYTES_WRAPPER = re.compile(r"""^b(['"]).*\1$""", re.DOTALL)
_WHITESPACE = re.compile(r"\s+")


def clean_headline_text(text) -> str:
    """Remove the obvious formatting artifacts from one headline.

    1. Headlines up to 2010-06-30 were saved as the printed form of a Python
       bytes object, e.g. ``b'Georgia \\'downs two Russian warplanes\\''``.
       Reading that literal back removes the ``b'...'`` wrapper and turns the
       escaped characters (\\' \\n \\r \\t) into the real ones.
    2. HTML entities are converted back (``&amp;`` -> ``&``). A second pass
       catches the few that were escaped twice (``&amp;rsquo;``).
    3. Line breaks, tabs and repeated spaces collapse to a single space.

    The wording itself is left alone (no lower-casing, no punctuation changes):
    deeper text standardisation belongs to the headline-embedding step.
    """
    if not isinstance(text, str):
        return ""
    cleaned = text
    if _BYTES_WRAPPER.match(cleaned):
        try:
            decoded = ast.literal_eval(cleaned)  # safe: only evaluates literals
            if isinstance(decoded, bytes):
                cleaned = decoded.decode("utf-8", errors="replace")
        except (ValueError, SyntaxError):
            cleaned = cleaned[2:-1]  # could not parse: just drop the wrapper
    cleaned = html.unescape(html.unescape(cleaned))
    return _WHITESPACE.sub(" ", cleaned).strip()


def load_headlines(path=config.NEWS_FILE) -> pd.DataFrame:
    """Load RedditNews.csv in long format: one row per (date, headline).

    This file is used instead of Combined_News_DJIA.csv because the combined
    file only keeps trading days (it drops weekend/holiday headlines) and has
    the same-day alignment baked in.

    The raw file is ordered newest date first and, within a date, from the
    most- to the least-upvoted headline, so the row order within a date is
    kept as ``rank_in_day`` (1 = top headline).
    """
    df = pd.read_csv(path, keep_default_na=False).rename(
        columns={"Date": "news_date", "News": "headline_raw"}
    )
    df["news_date"] = pd.to_datetime(df["news_date"], format="%Y-%m-%d").astype("datetime64[ns]")
    df["rank_in_day"] = (df.groupby("news_date").cumcount() + 1).astype("int16")
    df["headline"] = df["headline_raw"].map(clean_headline_text)
    df["is_blank"] = df["headline"] == ""
    df = df.sort_values(["news_date", "rank_in_day"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 3. Market-session calendar and headline -> session mapping
# ---------------------------------------------------------------------------
def build_trading_calendar(session_dates: pd.Series, first_news_date) -> pd.DatetimeIndex:
    """Return every trading day needed to map all headline dates.

    Inside the sample the trading days are exactly the dates in the price
    file. The calendar is extended before the first price date (weekdays minus
    known holidays) and after the last one, so that edge headlines are mapped
    to their true session and can then be flagged as out of sample.
    """
    in_sample = pd.DatetimeIndex(session_dates)
    first_session, last_session = in_sample.min(), in_sample.max()

    pre_sample = pd.bdate_range(first_news_date, first_session - pd.Timedelta(days=1))
    pre_sample = pre_sample.difference(pd.to_datetime(list(config.PRE_SAMPLE_HOLIDAYS)))
    post_sample = pd.to_datetime(list(config.POST_SAMPLE_SESSIONS))
    if not (post_sample > last_session).all():
        raise ValueError("POST_SAMPLE_SESSIONS must come after the last price date")

    calendar = pre_sample.append(in_sample).append(post_sample).astype("datetime64[ns]")
    if not (calendar.is_monotonic_increasing and calendar.is_unique):
        raise ValueError("trading calendar is not sorted and unique")
    return calendar


def next_sessions(dates, calendar: pd.DatetimeIndex):
    """For each date return (next session, the session after that).

    ``side="right"`` makes the match strictly later than the date itself, so a
    headline dated on a trading day goes to the FOLLOWING session.
    """
    calendar_values = calendar.values
    date_values = pd.DatetimeIndex(dates).values.astype("datetime64[ns]")
    position = np.searchsorted(calendar_values, date_values, side="right")
    if position.max() + 1 >= len(calendar_values):
        raise ValueError("calendar does not extend far enough past the last headline date")
    return calendar_values[position], calendar_values[position + 1]


def attach_sessions(headlines: pd.DataFrame, calendar: pd.DatetimeIndex, session_dates: pd.Series) -> pd.DataFrame:
    """Add the session each headline predicts, plus the delayed-news session.

    session_date          first trading session strictly after news_date
    session_date_delayed  one extra trading day later (robustness dataset)
    *_in_sample           True when that session has prices in the DJIA file
    is_dup_within_date    same text already appeared earlier on the same date
    is_dup_within_session same text already appeared earlier in the same session
    Duplicates are flagged, not dropped, so the news-feature step can count them.
    """
    df = headlines.copy()
    df["session_date"], df["session_date_delayed"] = next_sessions(df["news_date"], calendar)
    priced = set(pd.DatetimeIndex(session_dates))
    df["session_in_sample"] = df["session_date"].isin(priced)
    df["session_delayed_in_sample"] = df["session_date_delayed"].isin(priced)

    match_key = df["headline"].str.casefold()
    not_blank = ~df["is_blank"]
    df["is_dup_within_date"] = not_blank & df.assign(_k=match_key).duplicated(["news_date", "_k"])
    df["is_dup_within_session"] = not_blank & df.assign(_k=match_key).duplicated(["session_date", "_k"])

    columns = [
        "news_date", "rank_in_day", "headline", "headline_raw", "is_blank",
        "is_dup_within_date", "is_dup_within_session",
        "session_date", "session_in_sample",
        "session_date_delayed", "session_delayed_in_sample",
    ]
    return df[columns]


def build_session_calendar(headlines: pd.DataFrame, calendar: pd.DatetimeIndex, session_dates: pd.Series) -> pd.DataFrame:
    """One row per calendar day in the news range, with the session it maps to."""
    days = pd.date_range(headlines["news_date"].min(), headlines["news_date"].max(), freq="D")
    out = pd.DataFrame({"calendar_date": days.astype("datetime64[ns]")})
    out["is_trading_day"] = out["calendar_date"].isin(calendar)
    out["session_date"], out["session_date_delayed"] = next_sessions(out["calendar_date"], calendar)
    priced = set(pd.DatetimeIndex(session_dates))
    out["session_in_sample"] = out["session_date"].isin(priced)
    out["session_delayed_in_sample"] = out["session_date_delayed"].isin(priced)
    counts = headlines.groupby("news_date").size()
    out["n_headlines"] = out["calendar_date"].map(counts).fillna(0).astype("int16")
    return out


# ---------------------------------------------------------------------------
# 4. Session master
# ---------------------------------------------------------------------------
def load_kaggle_label(path=config.COMBINED_FILE) -> pd.DataFrame:
    """The label shipped with the dataset (same-day close vs previous close)."""
    combined = pd.read_csv(path, usecols=["Date", "Label"])
    combined["session_date"] = pd.to_datetime(combined["Date"], format="%Y-%m-%d").astype("datetime64[ns]")
    return combined.rename(columns={"Label": "kaggle_label"})[["session_date", "kaggle_label"]]


def summarise_news_by_session(headline_map: pd.DataFrame) -> pd.DataFrame:
    """Per-session counts of the headlines that feed each session."""
    usable = headline_map[headline_map["session_in_sample"] & ~headline_map["is_blank"]]
    grouped = usable.groupby("session_date")
    return pd.DataFrame(
        {
            "n_headlines": grouped.size().astype("int16"),
            "n_duplicate_headlines": grouped["is_dup_within_session"].sum().astype("int16"),
            "n_news_days": grouped["news_date"].nunique().astype("int8"),
            "news_window_start": grouped["news_date"].min(),
            "news_window_end": grouped["news_date"].max(),
        }
    ).reset_index()


def build_session_master(prices: pd.DataFrame, headline_map: pd.DataFrame, kaggle_label: pd.DataFrame) -> pd.DataFrame:
    """Combine outcome, backtest return, price features, splits and news counts."""
    df = prices.copy()

    # adj_close is identical to close on every row of this file, so it carries
    # no extra information; keep it only if that ever stops being true.
    if (df["adj_close"] == df["close"]).all():
        df = df.drop(columns="adj_close")

    # Outcome: 1 only when the Dow closes strictly above its open (a flat day is 0).
    df["target_up"] = (df["close"] > df["open"]).astype("int8")
    # Return used by the backtest: buy at the open, sell at the close.
    df["intraday_return"] = (df["close"] - df["open"]) / df["open"]
    # Close-to-close return, for the buy-and-hold comparison. This is an
    # outcome of session t, not a feature.
    df["close_to_close_return"] = df["close"] / df["close"].shift(1) - 1

    df = add_price_features(df)
    df = assign_splits(df)

    df = df.merge(summarise_news_by_session(headline_map), on="session_date", how="left", validate="one_to_one")
    df["n_headlines"] = df["n_headlines"].fillna(0).astype("int16")
    df["n_duplicate_headlines"] = df["n_duplicate_headlines"].fillna(0).astype("int16")
    df["n_news_days"] = df["n_news_days"].fillna(0).astype("int8")
    df = df.merge(kaggle_label, on="session_date", how="left", validate="one_to_one")

    ordered = [
        "session_date", "split", "validation_year",
        # outcomes of session t (never use as features)
        "target_up", "intraday_return", "close_to_close_return",
        "open", "high", "low", "close", "volume",
        # features known before session t opens
        "ret_1d", "ret_5d", "ret_20d", "vol_5d", "vol_20d",
        "day_of_week", "dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri",
        "features_complete",
        # news bookkeeping
        "n_headlines", "n_duplicate_headlines", "n_news_days",
        "news_window_start", "news_window_end",
        # reference only
        "kaggle_label",
    ]
    extra = [column for column in df.columns if column not in ordered]
    return df[ordered + extra]


# ---------------------------------------------------------------------------
# 5. Run everything
# ---------------------------------------------------------------------------
def main() -> None:
    for folder in (config.PROCESSED_DIR, config.FIGURE_DIR, config.TABLE_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    prices = load_prices()
    headlines = load_headlines()
    calendar = build_trading_calendar(prices["session_date"], headlines["news_date"].min())
    headline_map = attach_sessions(headlines, calendar, prices["session_date"])
    session_calendar = build_session_calendar(headlines, calendar, prices["session_date"])
    master = build_session_master(prices, headline_map, load_kaggle_label())

    master.to_parquet(config.SESSION_MASTER_FILE, index=False)
    headline_map.to_parquet(config.HEADLINE_MAP_FILE, index=False)
    session_calendar.to_parquet(config.SESSION_CALENDAR_FILE, index=False)

    stats = compute_quality_stats(prices, master, headline_map, session_calendar)
    build_quality_table(stats).to_csv(config.DATA_QUALITY_TABLE, index=False)
    make_data_overview(master, stats, config.DATA_OVERVIEW_FIGURE)

    print(f"session_master:       {len(master):>6,} sessions  "
          f"{master['session_date'].min():%Y-%m-%d} to {master['session_date'].max():%Y-%m-%d}")
    print(f"headline_session_map: {len(headline_map):>6,} headlines "
          f"({int(headline_map['session_in_sample'].sum()):,} mapped to a session with prices)")
    print(master.groupby("split").agg(sessions=("target_up", "size"), up_share=("target_up", "mean")).round(4))
    print(f"wrote outputs under {config.ROOT}")


if __name__ == "__main__":
    main()

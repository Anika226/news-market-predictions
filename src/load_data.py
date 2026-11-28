"""Load the processed CSV files with the right column types.

A CSV stores everything as text, so dates come back as plain strings unless
pandas is told which columns are dates. Use these helpers instead of calling
pd.read_csv directly and every workstream gets the same types.

    from src.load_data import load_session_master, load_headline_map
"""
import pandas as pd

from src import config


def load_session_master(path=config.SESSION_MASTER_FILE) -> pd.DataFrame:
    """One row per trading session: outcome, returns, price features, split."""
    df = pd.read_csv(path, parse_dates=["session_date", "news_window_start", "news_window_end"])
    df["validation_year"] = df["validation_year"].astype("Int64")  # whole numbers, missing allowed
    return df


def load_headline_map(path=config.HEADLINE_MAP_FILE) -> pd.DataFrame:
    """One row per headline, with the session it predicts."""
    df = pd.read_csv(
        path,
        parse_dates=["news_date", "session_date", "session_date_delayed"],
        keep_default_na=False,  # keeps the one blank headline as "" instead of missing
    )
    flags = ["is_blank", "is_dup_within_date", "is_dup_within_session",
             "session_in_sample", "session_delayed_in_sample"]
    for column in flags:  # keep_default_na=False can leave True/False as text
        if df[column].dtype != bool:
            df[column] = df[column].map({"True": True, "False": False})
    return df


def load_session_calendar(path=config.SESSION_CALENDAR_FILE) -> pd.DataFrame:
    """One row per calendar day, with the session its headlines map to."""
    return pd.read_csv(path, parse_dates=["calendar_date", "session_date", "session_date_delayed"])

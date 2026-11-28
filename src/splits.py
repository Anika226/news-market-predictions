"""Fixed time splits, assigned by the date of the predicted session."""
import pandas as pd

from src.config import DEVELOPMENT_END, VALIDATION_YEARS


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``split`` and ``validation_year`` columns.

    split            "development" (2008-2014) or "test" (2015 - July 2016)
    validation_year  2011, 2012, 2013 or 2014 for sessions in a validation
                     year; missing for 2008-2010 (training only) and for test
    """
    out = df.copy()
    is_development = out["session_date"] <= pd.Timestamp(DEVELOPMENT_END)
    out["split"] = is_development.map({True: "development", False: "test"})

    year = out["session_date"].dt.year
    is_validation = is_development & year.isin(VALIDATION_YEARS)
    out["validation_year"] = year.where(is_validation).astype("Int64")
    return out


def expanding_window_folds(df: pd.DataFrame):
    """Yield (validation_year, train_index, validation_index) for each fold.

    Fold for year Y trains on every development session before Y and
    validates on year Y:
        2011 <- 2008-2010,  2012 <- 2008-2011,
        2013 <- 2008-2012,  2014 <- 2008-2013.
    Test rows are never returned.
    """
    development = df["split"] == "development"
    year = df["session_date"].dt.year
    for validation_year in VALIDATION_YEARS:
        train_index = df.index[development & (year < validation_year)]
        validation_index = df.index[df["validation_year"] == validation_year]
        yield validation_year, train_index, validation_index

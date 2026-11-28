"""Shared paths and fixed project settings.

Everything that the four workstreams must agree on (file locations, split
dates, validation years) lives here so nobody hard-codes their own version.
"""
from pathlib import Path

# --- paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
PREDICTION_DIR = ROOT / "outputs" / "predictions"

# Raw Kaggle files (names exactly as they come out of the Kaggle zip).
DJIA_FILE = RAW_DIR / "upload_DJIA_table.csv"
NEWS_FILE = RAW_DIR / "RedditNews.csv"
COMBINED_FILE = RAW_DIR / "Combined_News_DJIA.csv"

# Processed files written by src/prepare_data.py.
SESSION_MASTER_FILE = PROCESSED_DIR / "session_master.parquet"
HEADLINE_MAP_FILE = PROCESSED_DIR / "headline_session_map.parquet"
SESSION_CALENDAR_FILE = PROCESSED_DIR / "session_calendar.parquet"
DATA_OVERVIEW_FIGURE = FIGURE_DIR / "data_overview.png"
DATA_QUALITY_TABLE = TABLE_DIR / "data_quality_summary.csv"

# --- fixed time splits (by the date of the predicted session) ---------------
DEVELOPMENT_END = "2014-12-31"      # 2008-2014 = model development
TEST_START = "2015-01-01"           # 2015 - July 2016 = final test, untouched
VALIDATION_YEARS = (2011, 2012, 2013, 2014)   # expanding-window validation

# --- trading calendar outside the price file --------------------------------
# Inside the sample, the trading days ARE the dates in the DJIA price file.
# The headlines start two months before the prices (2008-06-08) and the last
# headline date needs a "next session" after the prices end, so the calendar
# is extended by hand at both edges. These dates were checked against the
# official NYSE calendar.
PRE_SAMPLE_HOLIDAYS = ("2008-07-04",)                  # only weekday closure, 2008-06-09..2008-08-07
POST_SAMPLE_SESSIONS = ("2016-07-05", "2016-07-06")    # 2016-07-04 was a market holiday

# --- price-feature windows (in trading days) ---------------------------------
SHORT_WINDOW = 5     # "past week"
LONG_WINDOW = 20     # "past month"

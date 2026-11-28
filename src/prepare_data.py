"""Clean the raw data and build the one table the whole project uses.

Run from the project folder:   python src/prepare_data.py

Creates
  data/processed/session_master.csv       one row per trading day
  data/processed/headlines_by_session.csv one row per headline + the trading day it predicts
  outputs/tables/data_quality_summary.csv
  outputs/figures/data_overview.png
"""
import matplotlib.pyplot as plt
import pandas as pd

from price_features import add_price_features

# ---------------------------------------------------------------- 1. Load
prices = pd.read_csv("data/raw/upload_DJIA_table.csv")
news = pd.read_csv("data/raw/RedditNews.csv")

# ---------------------------------------------------------------- 2. Clean prices
prices = prices.rename(columns={"Date": "session_date", "Open": "open", "Close": "close"})
prices["session_date"] = pd.to_datetime(prices["session_date"])
prices = prices.sort_values("session_date").reset_index(drop=True)   # raw file is newest-first
prices = prices[["session_date", "open", "close"]]                   # the only columns we need

# ---------------------------------------------------------------- 3. Clean headlines
news = news.rename(columns={"Date": "news_date", "News": "headline"})
news["news_date"] = pd.to_datetime(news["news_date"])


def clean_headline(text):
    """Remove leftover formatting from how the headlines were scraped."""
    if text.startswith("b'") or text.startswith('b"'):     # b'...' wrapper on 2008-2010 headlines
        text = text[2:-1]
    text = text.replace("\\'", "'").replace('\\"', '"')      # escaped quotes
    for code in ["\\r", "\\n", "\\t"]:                       # escaped line breaks and tabs
        text = text.replace(code, " ")
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return " ".join(text.split())                            # collapse extra spaces and real line breaks


news["headline"] = news["headline"].apply(clean_headline)

# Numbers for the data-quality summary (computed before anything is dropped).
headlines_per_date = news.groupby("news_date").size()
all_days = pd.date_range(news["news_date"].min(), news["news_date"].max())
n_days_no_headlines = len(all_days.difference(headlines_per_date.index))
n_days_under_25 = (headlines_per_date < 25).sum()
n_days_over_25 = (headlines_per_date > 25).sum()
n_blank = (news["headline"] == "").sum()
n_duplicates = news.duplicated(["news_date", "headline"]).sum()

news = news[news["headline"] != ""]                           # drop the blank headline
news = news.sort_values("news_date", kind="stable").reset_index(drop=True)   # stable keeps each day's top-25 order

# ---------------------------------------------------------------- 4. Match headlines to trading days
# Trading days are simply the dates in the price file.
# Each headline goes to the NEXT trading day after its date, never the same day:
#   Monday's news -> Tuesday.   Friday, Saturday and Sunday news -> Monday.
trading_days = prices[["session_date"]]
news = pd.merge_asof(
    news, trading_days,
    left_on="news_date", right_on="session_date",
    direction="forward",            # look forward in time for the next trading day
    allow_exact_matches=False,      # strictly after the headline's own date
)

# Headlines start in June 2008 but prices start Aug 8, 2008. Keep only headlines
# from the day before the first trading day onward, otherwise two months of old
# news would all land on the first day. Headlines on the very last date have no
# next trading day in our data, so they are dropped too.
first_day = prices["session_date"].min()
news = news[news["news_date"] >= first_day - pd.Timedelta(days=1)]
news = news.dropna(subset=["session_date"])

# ---------------------------------------------------------------- 5-6. Outcome and backtest return
prices["target_up"] = (prices["close"] > prices["open"]).astype(int)          # 1 = closed above open
prices["intraday_return"] = (prices["close"] - prices["open"]) / prices["open"]

# ---------------------------------------------------------------- 7. Price features
prices = add_price_features(prices)

# ---------------------------------------------------------------- 8. Time splits
# development = 2008-2014 (validation years are 2011-2014), test = 2015 - July 2016
prices["year"] = prices["session_date"].dt.year
prices["split"] = "development"
prices.loc[prices["year"] >= 2015, "split"] = "test"

# Number of headlines matched to each trading day.
n_headlines = news.groupby("session_date").size().rename("n_headlines").reset_index()
master = prices.merge(n_headlines, on="session_date", how="left")

# ---------------------------------------------------------------- Save
master.to_csv("data/processed/session_master.csv", index=False)
news[["session_date", "news_date", "headline"]].to_csv("data/processed/headlines_by_session.csv", index=False)

# ---------------------------------------------------------------- 9. Data-quality table
summary = pd.DataFrame(
    [
        ["Trading days", len(master)],
        ["First trading day", master["session_date"].min().date()],
        ["Last trading day", master["session_date"].max().date()],
        ["Missing price values", int(prices[["open", "close"]].isna().sum().sum())],
        ["Duplicate trading dates", int(prices["session_date"].duplicated().sum())],
        ["Development days (2008-2014)", int((master["split"] == "development").sum())],
        ["Test days (2015-2016)", int((master["split"] == "test").sum())],
        ["Share of up days, development", round(master.loc[master["split"] == "development", "target_up"].mean(), 3)],
        ["Share of up days, test", round(master.loc[master["split"] == "test", "target_up"].mean(), 3)],
        ["Days without full 20-day price history", int(master["vol_20d"].isna().sum())],
        ["Headlines in raw file", int(headlines_per_date.sum())],
        ["Headlines matched to a trading day", len(news)],
        ["Calendar days with no headlines", n_days_no_headlines],
        ["Days with fewer than 25 headlines", int(n_days_under_25)],
        ["Days with more than 25 headlines", int(n_days_over_25)],
        ["Blank headlines", int(n_blank)],
        ["Repeated headlines on the same day", int(n_duplicates)],
    ],
    columns=["check", "value"],
)
summary.to_csv("outputs/tables/data_quality_summary.csv", index=False)

# ---------------------------------------------------------------- 9. Overview figure
BLUE = "#257de0"
fig, axes = plt.subplots(2, 3, figsize=(17, 9), layout="constrained")

by_year = master.groupby("year")
axes[0, 0].bar(by_year.size().index, by_year.size().values, color=BLUE)
axes[0, 0].set(title="Trading days per year", xlabel="Year", ylabel="Number of trading days")

axes[0, 1].bar(by_year["target_up"].mean().index, by_year["target_up"].mean().values * 100, color=BLUE)
axes[0, 1].axhline(50, color="black", linewidth=1)
axes[0, 1].set(title="Share of up days per year (line = 50%)", xlabel="Year", ylabel="Up days (%)", ylim=(0, 100))

axes[0, 2].hist(master["intraday_return"] * 100, bins=60, color=BLUE)
axes[0, 2].set(title="Distribution of intraday returns", xlabel="Open-to-close return (%)", ylabel="Number of trading days")

groups = pd.cut(master["n_headlines"], bins=[0, 25, 50, 75, 200], labels=["1-25", "26-50", "51-75", "76+"])
counts = groups.value_counts().sort_index()
axes[1, 0].bar(counts.index.astype(str), counts.values, color=BLUE)
axes[1, 0].set(title="Headlines per trading day", xlabel="Headlines matched to the day", ylabel="Number of trading days")

issues = summary.set_index("check")["value"].loc[
    ["Calendar days with no headlines", "Days with fewer than 25 headlines",
     "Days with more than 25 headlines", "Blank headlines", "Repeated headlines on the same day"]
]
axes[1, 1].barh(issues.index[::-1], issues.values[::-1].astype(int), color=BLUE)
axes[1, 1].set(title="Missing and repeated headlines", xlabel="Count")

axes[1, 2].axis("off")
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Data overview: Dow trading days and Reddit world-news headlines, 2008-2016", fontsize=14)
fig.savefig("outputs/figures/data_overview.png", dpi=150)

print(master.shape, "session_master saved")
print(len(news), "headlines matched to trading days")

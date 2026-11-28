# Using News Headlines to Predict Market Movements

15.780 final project. Can yesterday's news headlines help predict whether the
Dow goes up today, and is acting on that prediction worth it after trading costs?

## Folders

```
data/raw/          the 3 Kaggle files, unchanged
data/processed/    cleaned files everyone uses
src/               code
outputs/           figures, tables, predictions
notebooks/
```

## Data step (Person 1)

Run from the project folder:

```bash
pip install -r requirements.txt
python src/prepare_data.py
```

What it does, in order:

1. Loads the price file and the headline file.
2. Cleans prices: simple column names, sorted oldest to newest.
3. Cleans headlines: removes the `b'...'` wrapper, escaped characters and `&amp;` codes.
4. Matches each headline to the **next trading day after its date** (Monday news
   goes to Tuesday; Friday, Saturday and Sunday news goes to Monday), so the
   news always comes before the market move it predicts.
5. `target_up` = 1 if the Dow closed above its open that day, else 0.
6. `intraday_return` = (close - open) / open.
7. Adds price features that only use earlier days.
8. Labels each day development (2008-2014) or test (2015 - July 2016).
9. Saves a data-quality table and an overview figure.

## `data/processed/session_master.csv` (one row per trading day, 1,989 rows)

| Column | Meaning |
|---|---|
| `session_date` | the trading day being predicted |
| `open`, `close` | the Dow at the start and end of that day |
| `target_up` | 1 if close > open, else 0 (what we predict) |
| `intraday_return` | (close - open) / open (used in the backtest) |
| `ret_1d`, `ret_5d`, `ret_20d` | Dow return over the previous 1, 5, 20 trading days |
| `vol_5d`, `vol_20d` | standard deviation of daily returns over the previous 5, 20 trading days |
| `day_of_week` | 0 = Monday ... 4 = Friday |
| `year` | year of the trading day (validation years are 2011-2014) |
| `split` | `development` or `test` |
| `n_headlines` | number of headlines matched to that day |

The features are blank for the first 21 trading days because there is not
enough earlier price history yet. Drop those rows before modeling.

## `data/processed/headlines_by_session.csv` (one row per headline, 72,083 rows)

| Column | Meaning |
|---|---|
| `session_date` | the trading day this headline is used to predict |
| `news_date` | the date of the headline |
| `headline` | cleaned text |

Loading tip: `pd.read_csv("data/processed/session_master.csv", parse_dates=["session_date"])`

## One thing to know about the data

In this dataset the Dow's "open" is almost the same as the previous day's close
(typically 0.014% apart). So the open-to-close return is nearly the same as the
ordinary day-to-day return. Worth stating as a limitation in the report.

## Data source

Sun, J. (2016, August). *Daily News for Stock Market Prediction*, Version 1.
Kaggle. https://www.kaggle.com/aaron7sun/stocknews

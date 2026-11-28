# Data preparation notes

What `src/prepare_data.py` does, the choices behind it, and what the rest of
the team needs to know before using the files.

## 1. The timing rule

**A headline dated D belongs to the first trading session strictly after D.**
Headlines are never paired with the session of their own date.

| Headlines dated | Predict the session on |
|---|---|
| Monday | Tuesday |
| Friday, Saturday, Sunday | Monday |
| Wednesday before Thanksgiving, and Thanksgiving Thursday | Friday |
| Fri Oct 26 to Tue Oct 30, 2012 (Hurricane Sandy closure) | Wed Oct 31, 2012 |

Why: the Kaggle file pairs a day's headlines with that same day's market move,
so a headline can describe a drop that already happened. With this rule every
headline is dated before the session it predicts.

The same rule gives the delayed-news robustness mapping: `session_date_delayed`
is one trading day after `session_date`.

## 2. What was done, and why

| Step | Choice | Reason |
|---|---|---|
| Headline source | `RedditNews.csv` (one row per headline), not `Combined_News_DJIA.csv` | The combined file keeps trading days only, so weekend and holiday headlines are missing from it, and it has the same-day pairing built in. |
| Trading days | The dates in the DJIA file | They match the official NYSE calendar exactly: 1,989 sessions, 72 weekday closures. No external calendar is needed inside the sample. |
| Calendar edges | Calendar extended by hand before Aug 8, 2008 and after Jul 1, 2016 | Headlines start two months before prices. Without this, 1,500 early headlines would pile onto the first session. They are mapped to their real session and flagged `session_in_sample = False`. Same for the 25 headlines dated Jul 1, 2016, whose session (Jul 5) has no prices. |
| Outcome | `target_up = 1` if close > open, else 0 | Matches the decision: buy at the open, sell at the close. Strictly above, so the one flat session (2011-07-05) is 0. |
| Backtest return | `intraday_return = (close - open) / open` | Return of that same trade. |
| Price features | Built only from closes up to session t-1 | The decision is made before session t opens. A test scrambles prices from session k onward and confirms features up to k do not change. |
| Volatility | Sample std. dev. of the last 5 / 20 daily close-to-close returns, in daily units | Not annualized: the model standardizes features anyway. |
| Warm-up rows | First 21 sessions (2008-08-08 to 2008-09-08) keep missing features, `features_complete = False` | 20-day features need 21 earlier closes. Filling them would invent data. |
| Day of week | All five indicators saved; `PRICE_FEATURE_COLUMNS` uses Tue to Fri | Five indicators always sum to 1, which duplicates the regression intercept. Monday is the baseline. |
| Splits | By the date of the predicted session: 2008-2014 development, 2015 to Jul 2016 test | From the proposal. `validation_year` marks 2011-2014 for the expanding-window folds. |
| `Adj Close` | Dropped | Identical to `Close` on all 1,989 rows. |
| Headline cleaning | Only the obvious artifacts (below); original kept in `headline_raw` | Enough to count repeats correctly. Wording is untouched so the embedding step can decide on anything further. |
| Missing headlines | Not imputed | The 7 empty cells in the combined file are just 3 dates with 22-23 headlines. In long format they are simply fewer rows. |
| Repeated headlines | Flagged, not dropped | The news-feature step needs to count them. |

### Headline artifacts removed

- `b'...'` / `b"..."` wrapper on all 18,810 headlines dated up to 2010-06-30
  (they were saved as the printed form of a Python bytes object), plus the
  escaped characters inside them (`\'`, `\n`, `\r`, `\t`) on 1,138 headlines
- Line breaks and tabs inside 2,097 headlines, collapsed to one space
- HTML entities (`&amp;`, `&lt;`, `&gt;`) in 1,178 headlines
- Leading, trailing and repeated spaces

25,706 of 73,608 headlines changed. Not fixable: the source file is ASCII-only,
so accents, curly quotes and dashes were already stripped before we got it
("Canadas", "didnt").

## 3. `session_master.csv` columns

One row per trading session, sorted by date.

| Column | Meaning | Feature? |
|---|---|---|
| `session_date` | Date of the session being predicted | key |
| `split` | `development` (1,611) or `test` (378) | |
| `validation_year` | 2011, 2012, 2013 or 2014; missing for 2008-2010 and test | |
| `target_up` | 1 if close > open | outcome |
| `intraday_return` | (close - open) / open | outcome |
| `close_to_close_return` | close / previous close - 1, for buy-and-hold | outcome |
| `open`, `high`, `low`, `close`, `volume` | Session t's own prices | **no**, not known before the open |
| `ret_1d` | Prior session's return: close[t-1] / close[t-2] - 1 | yes |
| `ret_5d` | close[t-1] / close[t-6] - 1 | yes |
| `ret_20d` | close[t-1] / close[t-21] - 1 | yes |
| `vol_5d`, `vol_20d` | Std. dev. of the 5 / 20 daily returns ending at t-1 | yes |
| `day_of_week` | 0 = Monday to 4 = Friday | |
| `dow_mon` to `dow_fri` | Weekday indicators | yes (Tue to Fri) |
| `features_complete` | False for the 21 warm-up sessions | filter on this |
| `n_headlines` | Non-blank headlines mapped to the session | bookkeeping |
| `n_duplicate_headlines` | Of those, repeats of an earlier headline in the same session | bookkeeping |
| `n_news_days` | Calendar dates feeding the session (1 midweek, 3 after a weekend) | bookkeeping |
| `news_window_start`, `news_window_end` | First and last headline date used | bookkeeping |
| `kaggle_label` | Label shipped with the dataset (same-day, close vs previous close) | **no**, reference only |

Use `PRICE_FEATURE_COLUMNS` from `src/price_features.py` rather than typing the
feature list by hand.

## 4. `headline_session_map.csv` columns

One row per headline (73,608).

| Column | Meaning |
|---|---|
| `news_date` | Date of the headline |
| `rank_in_day` | 1 = top headline that day (same order as Top1..Top25 in the combined file) |
| `headline` | Cleaned text |
| `headline_raw` | Original text |
| `is_blank` | Empty after cleaning (1 row, dated 2008-07-01) |
| `is_dup_within_date` | Same text appeared earlier on the same date (ignoring case) |
| `is_dup_within_session` | Same text appeared earlier among the headlines of the same session |
| `session_date` | Session the headline predicts |
| `session_in_sample` | That session has prices (72,083 rows) |
| `session_date_delayed` | One trading day later, for the delayed-news check |
| `session_delayed_in_sample` | The delayed session has prices (72,083 rows) |

For news features: keep `session_in_sample` rows, group by `session_date`. For
the delayed dataset: keep `session_delayed_in_sample` rows, group by
`session_date_delayed`. All 1,989 sessions have headlines under both mappings.

### Loading the files

All processed data is CSV. A CSV stores dates as text, so load the files with
`load_session_master()` and `load_headline_map()` from `src/load_data.py`
rather than a bare `pd.read_csv`. They turn the date columns back into dates.

## 5. Things the team should know

**1. The DJIA "open" in this dataset is almost the previous close.**

- Median distance between the open and the prior close is 0.014%. It is within
  0.05% on 83.7% of sessions. A real overnight move is far larger than that.
- So `intraday_return` is effectively the close-to-close return (correlation
  0.9993), and `target_up` matches the Kaggle label on 98.4% of sessions. What
  our setup changes is which headlines go with which session, not the label.
- The open-to-close backtest therefore "buys" at roughly yesterday's close.
  Headlines dated the previous day may have been posted after that close, so a
  real trader could only act at the true open, after the overnight move.
- The always-long open-to-close benchmark compounds to +77.2% over the full
  sample versus +57.0% for the index itself (first open to last close). The
  difference comes from the recorded opens, not from a real overnight effect.
  In the test period the two are close (0.0% versus +0.7%).
- Options: (a) keep the definition and state this as a limitation, (b) lean on
  the delayed-news check, where every headline predates the price we buy at,
  (c) take open and close from a tradable Dow ETF such as DIA instead.

**2. Headline count is mostly a weekday signal.** Monday sessions get Friday,
Saturday and Sunday headlines (median 75); other sessions get 25. The
correlation between `n_headlines` and the Monday indicator is 0.87, so a
headline-count feature overlaps with the weekday indicators.

**3. Base rates.** Up sessions: 54.7% in development, 51.6% in test. This is
the accuracy of the always-up benchmark.

**4. Usable sample sizes.** With complete price features: 1,590 development
sessions. Expanding-window training sizes: 584 (for 2011), 836, 1,086, 1,338.

**5. Irregular news dates.**
- 3 calendar dates have no headlines (2009-03-29, 2010-03-28, 2016-03-27) and
  2 dates have 50 (2008-10-26, 2009-10-25). All five are Sundays on which
  European clocks changed, which points to a quirk in how the data was
  collected. All 50 headlines are kept; filter `rank_in_day <= 25` for a
  uniform top 25.
- 10 dates have 22-24 headlines. They are used as they are.

**6. Repeats.** 37 headlines repeat an earlier one on the same date and 47
repeat within a session (46 of those in sessions with prices).

## 6. How this was checked

- `tests/test_prepare_data.py`: no look-ahead in features, feature values
  against a hand calculation, next-session mapping on weekends and holidays,
  outcome definition, split boundaries, headline cleaning.
- Every output was recomputed from the raw files with separate code and
  matched (largest difference 1e-15).
- All 73,608 headline-to-session assignments were compared with the official
  NYSE trading calendar.
- The pipeline gives identical outputs on pandas 2.2 and pandas 3.0.

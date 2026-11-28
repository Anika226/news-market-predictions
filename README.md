# Using News Headlines to Predict Market Movements and Guide Investment Decisions

15.780 final project. We test (1) whether r/worldnews headline embeddings improve
predictions of the Dow's next-session direction beyond price history, and
(2) whether any improvement survives trading costs and a risk limit.

## Repository layout

```
data/
  raw/                  Kaggle files, unchanged
  processed/            clean CSV files every workstream reads
src/
  config.py             shared paths, split dates, validation years
  prepare_data.py       builds everything in data/processed (run this)
  price_features.py     price-only features + PRICE_FEATURE_COLUMNS
  splits.py             split columns + expanding_window_folds()
  load_data.py          loads the processed CSVs with correct date types
  data_overview.py      data-quality table and overview figure
tests/
  test_prepare_data.py  timing, leakage and split checks
outputs/
  figures/  tables/  predictions/
docs/
  data_preparation.md   what the data step does and why
notebooks/
```

## Setup and run

```bash
pip install -r requirements.txt
python -m src.prepare_data          # rebuilds data/processed and the data outputs
python -m tests.test_prepare_data   # or: pytest tests
```

Run commands from the repository root. The processed files are committed, so
you only need to rerun `prepare_data` if the data step changes.

## Shared files

| File | One row per | Used by |
|---|---|---|
| `data/processed/session_master.csv` | trading session (1,989) | everyone |
| `data/processed/headline_session_map.csv` | headline (73,608), with the session it predicts | headline embeddings |
| `data/processed/session_calendar.csv` | calendar day, with the session it maps to | reference |
| `outputs/tables/data_quality_summary.csv` | data check | report |
| `outputs/figures/data_overview.png` | | report |

All processed data is plain CSV. Load it with the helpers in `src/load_data.py`
so the date columns come back as dates:

```python
from src.load_data import load_headline_map, load_session_master
from src.price_features import PRICE_FEATURE_COLUMNS
from src.splits import expanding_window_folds

headlines = load_headline_map()
master = load_session_master()
master = master[master["features_complete"]]          # drops the 21 warm-up sessions
X, y = master[PRICE_FEATURE_COLUMNS], master["target_up"]
```

Column definitions, the timing rule and open issues are in
[`docs/data_preparation.md`](docs/data_preparation.md).

## Workstreams and branches

| Branch | Work |
|---|---|
| `data-timing-price-features` | data preparation, session calendar, price features |
| `headline-embeddings` | headline cleaning, embeddings, theme features |
| `prediction-models` | models, validation, calibration |
| `decision-optimization` | trading rule, backtest, cost sensitivity |

## Data source

Sun, J. (2016, August). *Daily News for Stock Market Prediction*, Version 1.
Kaggle. https://www.kaggle.com/aaron7sun/stocknews

The raw files are included so everyone works from identical inputs. Check the
dataset's license on its Kaggle page before making this repository public.

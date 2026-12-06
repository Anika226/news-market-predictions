
import hashlib
import html
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from theme_features import calculate_daily_theme_features


# File paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

HEADLINES_PATH = DATA_DIR / "headlines_by_session.csv"
SESSION_PATH = DATA_DIR / "session_master.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
BATCH_SIZE = 64

CACHE_DIR = ROOT / ".cache" / "news_features"

def load_headlines():
    """Load and standardize processed headlines."""

    headlines = pd.read_csv(
        HEADLINES_PATH,
        parse_dates=["session_date", "news_date"]
    )

    original_count = len(headlines)

    # Handle missing headline entries
    headlines = headlines.dropna(subset=["headline"]).copy()

    # Standardize text and remove remaining formatting artifacts
    headlines["headline"] = (
        headlines["headline"]
        .astype(str)
        .map(html.unescape)
        .str.normalize("NFC")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Remove empty headlines
    headlines = headlines[
        headlines["headline"] != ""
    ].copy()

    # Create a case-insensitive key for identifying duplicates
    headlines["headline_key"] = (
        headlines["headline"].str.casefold()
    )

    # Identify repeated headlines within each trading session
    headlines["is_duplicate"] = headlines.duplicated(
        subset=["session_date", "headline_key"],
        keep="first"
    )

    print(f"Original headlines: {original_count:,}")
    print(f"Cleaned headlines: {len(headlines):,}")
    print(f"Removed headlines: {original_count - len(headlines):,}")

    return headlines


def load_sessions():
    """Load the trading-session calendar."""

    sessions = pd.read_csv(
        SESSION_PATH,
        parse_dates=["session_date"]
    )

    sessions = sessions.sort_values("session_date")

    if sessions["session_date"].duplicated().any():
        raise ValueError("Duplicate trading session dates found.")

    return sessions


def validate_session_mapping(headlines, sessions):
    """Verify that headlines map to the next trading session."""

    calendar = pd.DatetimeIndex(sessions["session_date"])

    positions = calendar.searchsorted(
        headlines["news_date"],
        side="right"
    )

    if (positions >= len(calendar)).any():
        raise ValueError("Headlines found beyond the trading calendar.")

    expected_dates = calendar.take(positions)

    actual_dates = pd.DatetimeIndex(
        headlines["session_date"]
    )

    if not (expected_dates == actual_dates).all():
        raise ValueError("Incorrect headline-to-session mapping found.")

    print("Session-date mapping validated successfully.")


def calculate_headline_counts(headlines, sessions):
    """Calculate daily headline and duplicate counts."""

    counts = headlines.groupby("session_date").agg(
        headline_count=("headline", "size"),
        duplicate_headline_count=("is_duplicate", "sum")
    )

    # Include every trading session, even those without news
    counts = counts.reindex(
        sessions["session_date"],
        fill_value=0
    )

    counts["duplicate_headline_share"] = (
        counts["duplicate_headline_count"]
        / counts["headline_count"].replace(0, float("nan"))
    ).fillna(0)

    return counts.reset_index()


def headline_fingerprint(headlines, *tags):
    """Identify the exact headline dataset and model settings for caching."""

    return hashlib.sha256(
        pd.util.hash_pandas_object(
            headlines[["session_date", "news_date", "headline"]],
            index=False
        ).to_numpy().tobytes()
        + b"".join(tags)
    ).hexdigest()[:16]


def generate_headline_embeddings(headlines):
    """Generate and cache a 384-dimensional vector per headline."""

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Identify the exact input dataset and model
    fingerprint = headline_fingerprint(
        headlines,
        MODEL_NAME.encode(),
        b"normalized"
    )

    cache_path = CACHE_DIR / f"embeddings_{fingerprint}.npy"

    expected_shape = (len(headlines), EMBEDDING_DIM)

    # Reuse embeddings if already generated
    if cache_path.exists():
        embeddings = np.load(cache_path, allow_pickle=False)

        if (
            embeddings.shape == expected_shape
            and np.isfinite(embeddings).all()
        ):
            print("Loading cached headline embeddings.")
            return embeddings

    print(f"\nLoading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print(f"Model device: {model.device}")
    print(f"Generating embeddings for {len(headlines):,} headlines...")

    embeddings = model.encode(
        headlines["headline"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = embeddings.astype(np.float32)

    if embeddings.shape != expected_shape:
        raise ValueError("Unexpected embedding dimensions.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid values in headline embeddings.")

    np.save(cache_path, embeddings)

    print(f"Headline embedding shape: {embeddings.shape}")
    print(f"Embeddings cached at: {cache_path}")

    return embeddings

def aggregate_daily_embeddings(headlines, embeddings, sessions):
    """Average headline embeddings within each trading session."""

    embedding_columns = [
        f"embedding_{i:03d}"
        for i in range(1, EMBEDDING_DIM + 1)
    ]

    embedding_df = pd.DataFrame(
        embeddings,
        columns=embedding_columns
    )

    embedding_df["session_date"] = (
        headlines["session_date"].to_numpy()
    )

    # Average embeddings for each trading session
    daily_embeddings = (
        embedding_df
        .groupby("session_date")[embedding_columns]
        .mean()
    )

    # Ensure alignment with Person 1's trading calendar
    daily_embeddings = daily_embeddings.reindex(
        sessions["session_date"]
    )

    if daily_embeddings.isna().any().any():
        raise ValueError("Missing daily embeddings detected.")

    daily_embeddings = daily_embeddings.reset_index()

    print(f"Daily embedding shape: {daily_embeddings.shape}")

    return daily_embeddings


def create_delayed_news_features(news_features, sessions):
    """Shift all news features forward by one trading session."""

    print("\n--- Creating Delayed News Features ---")

    calendar = pd.DatetimeIndex(
        sessions["session_date"]
    ).sort_values()

    # Ensure the original features follow the trading calendar
    original = (
        news_features
        .sort_values("session_date")
        .reset_index(drop=True)
    )

    if not pd.DatetimeIndex(
        original["session_date"]
    ).equals(calendar):
        raise ValueError("News features do not match trading calendar.")

    # Shift every news feature together by one trading session
    delayed = original.iloc[:-1].copy()

    delayed["session_date"] = calendar[1:]

    delayed = delayed.reset_index(drop=True)

    # Validate the delayed dataset
    if len(delayed) != len(original) - 1:
        raise ValueError("Unexpected delayed dataset length.")

    if delayed.isna().any().any():
        raise ValueError("Missing values in delayed news features.")

    if delayed["session_date"].duplicated().any():
        raise ValueError("Duplicate delayed session dates.")

    # Verify that only the session dates changed
    pd.testing.assert_frame_equal(
        delayed.drop(columns="session_date"),
        original.iloc[:-1]
        .drop(columns="session_date")
        .reset_index(drop=True)
    )

    print(f"Original dataset shape: {original.shape}")
    print(f"Delayed dataset shape: {delayed.shape}")
    print(f"First delayed session: {delayed['session_date'].min()}")
    print(f"Last delayed session: {delayed['session_date'].max()}")
    print("Missing values: 0")
    print("Trading-session delay validated successfully.")

    return delayed


def main():
    headlines = load_headlines()
    sessions = load_sessions()

    validate_session_mapping(headlines, sessions)

    counts = calculate_headline_counts(headlines, sessions)

    print("\n--- Headline Data Overview ---")
    print(f"Trading sessions: {len(sessions):,}")
    print(f"Repeated headlines: {headlines['is_duplicate'].sum():,}")
    print(f"Unique headline texts: {headlines['headline_key'].nunique():,}")
    print(f"Sessions without headlines: {(counts['headline_count'] == 0).sum()}")

    # Generate individual headline embeddings
    embeddings = generate_headline_embeddings(headlines)

    # Aggregate embeddings by trading session
    daily_embeddings = aggregate_daily_embeddings(
        headlines,
        embeddings,
        sessions
    )

    # Combine embeddings with headline count features
    news_features = daily_embeddings.merge(
        counts,
        on="session_date",
        how="left",
        validate="one_to_one"
    )

    # Generate daily theme similarity features
    daily_themes = calculate_daily_theme_features(
        headlines,
        embeddings,
        sessions,
        MODEL_NAME
    )

    # Merge theme features with existing news features
    news_features = news_features.merge(
        daily_themes,
        on="session_date",
        how="left",
        validate="one_to_one"
    )

    # Validate final feature dataset
    if news_features.shape != (len(sessions), 392):
        raise ValueError("Unexpected final news feature dimensions.")

    if news_features.isna().any().any():
        raise ValueError("Missing values in final news features.")

    theme_columns = [
        "theme_financial",
        "theme_war",
        "theme_political",
        "theme_energy"
    ]

    print("\n--- Theme Feature Statistics ---")
    print(news_features[theme_columns].describe().to_string())

    print("\n--- First Five Sessions: Theme Features ---")
    print(
        news_features[["session_date"] + theme_columns]
        .head()
        .to_string(index=False)
    )

    print("\n--- News Feature Overview ---")
    print(f"Feature dataset shape: {news_features.shape}")
    print(f"Missing values: {news_features.isna().sum().sum()}")

    preview_columns = [
        "session_date",
        "embedding_001",
        "embedding_002",
        "embedding_003",
        "headline_count",
        "duplicate_headline_count"
    ]

    print(news_features[preview_columns].head().to_string(index=False))

    # Save the completed primary news feature dataset
    output_path = DATA_DIR / "news_features.csv"

    news_features.to_csv(
        output_path,
        index=False
    )

    print(f"\nNews features saved to: {output_path}")

    # Create delayed-news robustness dataset
    delayed_features = create_delayed_news_features(
        news_features,
        sessions
    )

    # Save delayed-news dataset
    delayed_output_path = (
        DATA_DIR / "news_features_delayed.csv"
    )

    delayed_features.to_csv(
        delayed_output_path,
        index=False
    )

    print(
        f"\nDelayed news features saved to: "
        f"{delayed_output_path}"
    )

    print("\n--- First Five Delayed Sessions ---")

    print(
        delayed_features[[
            "session_date",
            "embedding_001",
            "headline_count",
            "theme_war"
        ]]
        .head()
        .to_string(index=False)
    )

    print("\n--- Daily Headline Statistics ---")
    print(counts.describe().to_string())

    print("\n--- First Five Sessions ---")
    print(counts.head().to_string(index=False))


if __name__ == "__main__":
    main()

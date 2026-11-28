
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

EMBEDDING_COLUMNS = [
    f"embedding_{i:03d}"
    for i in range(1, 385)
]

THEME_COLUMNS = [
    "theme_financial",
    "theme_war",
    "theme_political",
    "theme_energy"
]

COUNT_COLUMNS = [
    "headline_count",
    "duplicate_headline_count",
    "duplicate_headline_share"
]

EXPECTED_COLUMNS = (
    ["session_date"]
    + EMBEDDING_COLUMNS
    + THEME_COLUMNS
    + COUNT_COLUMNS
)


def validate_dataset(data, expected_rows, name):
    """Validate dataset dimensions and feature values."""

    print(f"\n--- Validating {name} ---")

    assert len(data) == expected_rows
    assert len(data.columns) == 392
    assert set(data.columns) == set(EXPECTED_COLUMNS)

    assert not data["session_date"].isna().any()
    assert data["session_date"].is_unique
    assert data["session_date"].is_monotonic_increasing

    print("PASS: Dataset dimensions and columns")
    print("PASS: Unique, chronological session dates")

    assert data.isna().sum().sum() == 0

    numeric = data.drop(columns="session_date")

    assert np.isfinite(numeric.to_numpy()).all()

    print("PASS: No missing or infinite values")

    # Validate embedding magnitudes
    magnitudes = np.linalg.norm(
        data[EMBEDDING_COLUMNS].to_numpy(),
        axis=1
    )

    assert (magnitudes > 0).all()
    assert (magnitudes <= 1.000001).all()

    print("PASS: Valid daily embedding magnitudes")

    # Cosine similarity must be between -1 and 1
    assert (
        data[THEME_COLUMNS].abs() <= 1.000001
    ).all().all()

    print("PASS: Valid cosine similarity scores")

    # Validate headline and duplicate counts
    assert (data["headline_count"] > 0).all()
    assert (data["duplicate_headline_count"] >= 0).all()

    assert (
        data["duplicate_headline_count"]
        <= data["headline_count"]
    ).all()

    assert np.allclose(
        data["duplicate_headline_share"],
        data["duplicate_headline_count"]
        / data["headline_count"]
    )

    print("PASS: Valid headline and duplicate counts")
    print("PASS: No unexpected price or target features")


def main():
    master = pd.read_csv(
        DATA_DIR / "session_master.csv",
        parse_dates=["session_date"]
    ).sort_values("session_date").reset_index(drop=True)

    news = pd.read_csv(
        DATA_DIR / "news_features.csv",
        parse_dates=["session_date"]
    )

    delayed = pd.read_csv(
        DATA_DIR / "news_features_delayed.csv",
        parse_dates=["session_date"]
    )

    validate_dataset(
        news,
        len(master),
        "Primary News Features"
    )

    validate_dataset(
        delayed,
        len(master) - 1,
        "Delayed News Features"
    )

    print("\n--- Integration Checks ---")

    # Verify primary news dates match Person 1's dates
    assert news["session_date"].equals(
        master["session_date"]
    )

    print("PASS: Primary dates match session master")

    # Verify headline counts match Person 1's counts
    assert np.array_equal(
        news["headline_count"].to_numpy(),
        master["n_headlines"].to_numpy()
    )

    print("PASS: Headline counts match Person 1")

    # Verify delayed dates match the following session
    assert delayed["session_date"].equals(
        master["session_date"]
        .iloc[1:]
        .reset_index(drop=True)
    )

    print("PASS: Delayed dates match next trading session")

    # Verify all news features were shifted together
    pd.testing.assert_frame_equal(
        delayed.drop(columns="session_date"),
        news.iloc[:-1]
        .drop(columns="session_date")
        .reset_index(drop=True)
    )

    print("PASS: All news features shifted correctly")

    # Test Person 3's expected merge
    merged = master.merge(
        news,
        on="session_date",
        how="inner",
        validate="one_to_one"
    )

    assert len(merged) == len(master)

    delayed_merged = master.merge(
        delayed,
        on="session_date",
        how="inner",
        validate="one_to_one"
    )

    assert len(delayed_merged) == len(master) - 1

    print("PASS: Primary and delayed merges successful")

    print("\n--- Dataset Summary ---")
    print(f"Primary news dataset: {news.shape}")
    print(f"Delayed news dataset: {delayed.shape}")
    print(f"Merged primary dataset: {merged.shape}")
    print(f"Merged delayed dataset: {delayed_merged.shape}")

    print("\nObservations by split:")
    print(merged["split"].value_counts().to_string())

    print("\nALL NEWS FEATURE VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

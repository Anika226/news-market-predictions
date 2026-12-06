"""Daily financial sentiment features from pretrained FinBERT.

Run from the repository root:   python src/sentiment_features.py

Creates
  data/processed/sentiment_features.csv          one row per trading session
  outputs/tables/sentiment_headline_sample.csv   development-period headlines for a manual check
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from news_features import (
    CACHE_DIR,
    DATA_DIR,
    headline_fingerprint,
    load_headlines,
    load_sessions,
    validate_session_mapping
)


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "outputs" / "tables"

MODEL_NAME = "ProsusAI/finbert"
BATCH_SIZE = 64
MAX_TOKENS = 128

# Column order of the cached headline probabilities
SENTIMENT_LABELS = ["positive", "negative", "neutral"]

SENTIMENT_FEATURES = [
    "sentiment_mean",
    "neutral_prob_mean"
]


def get_device():
    """Use a GPU when one is available."""

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def score_headlines(headlines):
    """Generate and cache FinBERT positive, negative and neutral probabilities per headline."""

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    fingerprint = headline_fingerprint(
        headlines,
        MODEL_NAME.encode()
    )

    cache_path = CACHE_DIR / f"finbert_{fingerprint}.npy"

    expected_shape = (len(headlines), len(SENTIMENT_LABELS))

    # Reuse probabilities if already generated
    if cache_path.exists():
        probabilities = np.load(cache_path, allow_pickle=False)

        if (
            probabilities.shape == expected_shape
            and np.isfinite(probabilities).all()
        ):
            print("Loading cached FinBERT probabilities.")
            return probabilities

    print(f"\nLoading sentiment model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

    device = get_device()
    model = model.to(device).eval()

    # Map the model's own label order to SENTIMENT_LABELS
    label_order = [
        model.config.label2id[label]
        for label in SENTIMENT_LABELS
    ]

    print(f"Model device: {device}")
    print(f"Scoring {len(headlines):,} headlines...")

    texts = headlines["headline"].tolist()
    batches = []

    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            inputs = tokenizer(
                texts[start:start + BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt"
            ).to(device)

            logits = model(**inputs).logits

            batches.append(
                torch.softmax(logits, dim=-1).cpu().numpy()
            )

            if (start // BATCH_SIZE) % 200 == 0:
                print(f"  {start:,} / {len(texts):,}")

    probabilities = np.vstack(batches)[:, label_order].astype(np.float32)

    if probabilities.shape != expected_shape:
        raise ValueError("Unexpected FinBERT output dimensions.")

    if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-4):
        raise ValueError("FinBERT probabilities do not sum to one.")

    np.save(cache_path, probabilities)

    print(f"FinBERT probabilities cached at: {cache_path}")

    return probabilities


def aggregate_daily_sentiment(headlines, probabilities, sessions):
    """Average headline sentiment and neutral probability within each trading session.

    Headline sentiment = positive probability - negative probability.
    """

    scores = pd.DataFrame({
        "session_date": headlines["session_date"].to_numpy(),
        "sentiment_mean": probabilities[:, 0] - probabilities[:, 1],
        "neutral_prob_mean": probabilities[:, 2]
    })

    daily_sentiment = (
        scores
        .groupby("session_date")[SENTIMENT_FEATURES]
        .mean()
        .reindex(sessions["session_date"])
    )

    if daily_sentiment.isna().any().any():
        raise ValueError("Missing daily sentiment features detected.")

    return daily_sentiment.reset_index()


def save_headline_sample(headlines, probabilities):
    """Most positive, most negative and random development-period headlines."""

    scored = headlines[["session_date", "headline"]].copy()

    for i, label in enumerate(SENTIMENT_LABELS):
        scored[label] = probabilities[:, i]

    scored["sentiment"] = scored["positive"] - scored["negative"]

    # Inspect development headlines only
    dev = scored[scored["session_date"] < pd.Timestamp("2015-01-01")]

    sample = pd.concat([
        dev.nlargest(5, "sentiment").assign(group="most positive"),
        dev.nsmallest(5, "sentiment").assign(group="most negative"),
        dev.sample(10, random_state=42).assign(group="random")
    ])

    sample = sample[
        ["group", "session_date", "headline"]
        + SENTIMENT_LABELS
        + ["sentiment"]
    ].round(dict.fromkeys(SENTIMENT_LABELS + ["sentiment"], 3))

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(TABLE_DIR / "sentiment_headline_sample.csv", index=False)

    print("\n--- Headline Sentiment Sample (development period) ---")
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(sample.drop(columns="session_date").to_string(index=False))

    print("\n--- Headline Label Shares (development period) ---")
    print(
        dev[SENTIMENT_LABELS]
        .idxmax(axis=1)
        .value_counts(normalize=True)
        .round(3)
        .to_string()
    )


def main():
    headlines = load_headlines()
    sessions = load_sessions()

    validate_session_mapping(headlines, sessions)

    probabilities = score_headlines(headlines)

    save_headline_sample(headlines, probabilities)

    daily_sentiment = aggregate_daily_sentiment(
        headlines,
        probabilities,
        sessions
    )

    # Validate final feature dataset
    if daily_sentiment.shape != (len(sessions), 1 + len(SENTIMENT_FEATURES)):
        raise ValueError("Unexpected sentiment feature dimensions.")

    if not daily_sentiment["sentiment_mean"].between(-1, 1).all():
        raise ValueError("Sentiment outside [-1, 1].")

    if not daily_sentiment["neutral_prob_mean"].between(0, 1).all():
        raise ValueError("Neutral probability outside [0, 1].")

    if not daily_sentiment["session_date"].equals(
        sessions["session_date"].reset_index(drop=True)
    ):
        raise ValueError("Sentiment dates do not match the trading calendar.")

    dev = daily_sentiment[
        daily_sentiment["session_date"] < pd.Timestamp("2015-01-01")
    ]

    print("\n--- Daily Sentiment Statistics (development period) ---")
    print(dev[SENTIMENT_FEATURES].describe().to_string())

    output_path = DATA_DIR / "sentiment_features.csv"

    daily_sentiment.to_csv(output_path, index=False)

    print(f"\nSentiment features saved to: {output_path}")
    print(f"Feature dataset shape: {daily_sentiment.shape}")


if __name__ == "__main__":
    main()

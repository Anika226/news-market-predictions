
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Fixed theme phrases defined before model evaluation
THEME_PHRASES = {
    "theme_financial": "Financial crisis and bank failures",
    "theme_war": "War and military conflict",
    "theme_political": "Political instability and government unrest",
    "theme_energy": "Energy shortages and oil price shocks"
}


def calculate_daily_theme_features(
    headlines,
    headline_embeddings,
    sessions,
    model_name
):
    """Calculate average theme similarity for each trading session."""

    print("\n--- Generating Theme Features ---")

    # Load the same model used for headline embeddings
    model = SentenceTransformer(model_name)

    theme_names = list(THEME_PHRASES.keys())
    theme_texts = list(THEME_PHRASES.values())

    # Generate embeddings for the four fixed theme phrases
    theme_embeddings = model.encode(
        theme_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    print(f"Theme embedding shape: {theme_embeddings.shape}")

    # Calculate similarity between every headline and every theme
    similarities = cosine_similarity(
        headline_embeddings,
        theme_embeddings
    )

    print(f"Headline similarity shape: {similarities.shape}")

    if not np.isfinite(similarities).all():
        raise ValueError("Invalid theme similarity values.")

    # Create a dataframe of headline-level theme scores
    theme_df = pd.DataFrame(
        similarities,
        columns=theme_names
    )

    theme_df["session_date"] = (
        headlines["session_date"].to_numpy()
    )

    # Average theme scores within each trading session
    daily_themes = (
        theme_df
        .groupby("session_date")[theme_names]
        .mean()
    )

    # Align with the complete trading-session calendar
    daily_themes = daily_themes.reindex(
        sessions["session_date"]
    )

    if daily_themes.isna().any().any():
        raise ValueError("Missing daily theme features detected.")

    daily_themes = daily_themes.reset_index()

    print(f"Daily theme feature shape: {daily_themes.shape}")

    return daily_themes

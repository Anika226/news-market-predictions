
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


EMBEDDING_COLUMNS = [
    f"embedding_{i:03d}"
    for i in range(1, 385)
]

# Suggested component counts for model validation
PCA_COMPONENT_OPTIONS = [10, 20, 50, 100]


def get_embedding_matrix(data):
    """Extract the 384 embedding columns in a consistent order."""

    missing_columns = [
        col for col in EMBEDDING_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing embedding columns: {missing_columns}"
        )

    embeddings = data[EMBEDDING_COLUMNS].to_numpy()

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid values in embedding matrix.")

    return embeddings


def make_embedding_pca(n_components=20):
    """Create an unfitted scaling and PCA pipeline.

    Fit this pipeline on training data only.
    Apply transform() to validation and test data.
    """

    if not 1 <= n_components <= 384:
        raise ValueError(
            "Number of PCA components must be between 1 and 384."
        )

    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(
            n_components=n_components,
            svd_solver="full"
        ))
    ])


def get_pca_column_names(n_components):
    """Return consistent names for PCA features."""

    return [
        f"news_pc_{i:03d}"
        for i in range(1, n_components + 1)
    ]


def get_explained_variance(pipeline):
    """Return cumulative explained variance of a fitted PCA pipeline."""

    return float(
        pipeline.named_steps["pca"]
        .explained_variance_ratio_
        .sum()
    )


def main():
    """Test the PCA pipeline using synthetic data only."""

    rng = np.random.default_rng(42)

    # Synthetic training and validation embeddings
    train = pd.DataFrame(
        rng.normal(size=(200, 384)),
        columns=EMBEDDING_COLUMNS
    )

    validation = pd.DataFrame(
        rng.normal(size=(50, 384)),
        columns=EMBEDDING_COLUMNS
    )

    X_train = get_embedding_matrix(train)
    X_validation = get_embedding_matrix(validation)

    pipeline = make_embedding_pca(n_components=20)

    # Fit only on training data
    train_pca = pipeline.fit_transform(X_train)

    # Apply the fitted pipeline to validation data
    validation_pca = pipeline.transform(X_validation)

    assert train_pca.shape == (200, 20)
    assert validation_pca.shape == (50, 20)

    assert np.isfinite(train_pca).all()
    assert np.isfinite(validation_pca).all()

    print("--- PCA Pipeline Test ---")
    print(f"Original training shape: {X_train.shape}")
    print(f"Reduced training shape: {train_pca.shape}")
    print(f"Original validation shape: {X_validation.shape}")
    print(f"Reduced validation shape: {validation_pca.shape}")

    print(
        f"Explained variance: "
        f"{get_explained_variance(pipeline):.2%}"
    )

    print("PCA pipeline test passed successfully.")
    print("No project data was used to fit PCA.")


if __name__ == "__main__":
    main()

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "outputs" / "figures"

THEME_COLUMNS = [
    "theme_financial",
    "theme_war",
    "theme_political",
    "theme_energy"
]

THEME_LABELS = [
    "Financial crisis",
    "War and conflict",
    "Political instability",
    "Energy shocks"
]

THEME_COLORS = [
    "#4477AA",
    "#CC6677",
    "#228833",
    "#AA7744"
]

EMBEDDING_COLUMNS = [
    f"embedding_{i:03d}"
    for i in range(1, 385)
]


def create_news_feature_overview():
    """Visualize news features using development data only."""

    news = pd.read_csv(
        DATA_DIR / "news_features.csv",
        parse_dates=["session_date"]
    )

    # Restrict analysis to the development period
    dev = news[
        news["session_date"] < pd.Timestamp("2015-01-01")
    ].copy()

    dev = dev.sort_values("session_date")

    print(f"Development sessions: {len(dev):,}")
    print(f"First session: {dev['session_date'].min()}")
    print(f"Last session: {dev['session_date'].max()}")

    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white"
    })

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # A. Distribution of headline counts
    ax = axes[0, 0]

    ax.hist(
        dev["headline_count"],
        bins=np.arange(15, 141, 10),
        color="#4477AA",
        edgecolor="white"
    )

    ax.axvline(
        dev["headline_count"].mean(),
        color="#333333",
        linestyle="--",
        label=f"Mean: {dev['headline_count'].mean():.1f}"
    )

    ax.set_title(
        "A. Headlines per trading session",
        loc="left"
    )
    ax.set_xlabel("Number of headlines")
    ax.set_ylabel("Number of trading sessions")
    ax.legend(frameon=False)

    # B. Theme similarity distributions
    ax = axes[0, 1]

    boxplot = ax.boxplot(
        [dev[col] for col in THEME_COLUMNS],
        patch_artist=True,
        showfliers=False
    )

    for patch, color in zip(
        boxplot["boxes"],
        THEME_COLORS
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    for median in boxplot["medians"]:
        median.set_color("#333333")

    ax.set_xticks(
        range(1, 5),
        ["Financial", "War", "Political", "Energy"]
    )

    ax.set_title(
        "B. Distribution of theme similarity",
        loc="left"
    )
    ax.set_ylabel("Daily mean cosine similarity")

    # C. Rolling theme similarity over time
    ax = axes[1, 0]

    rolling = (
        dev.set_index("session_date")[THEME_COLUMNS]
        .rolling(window=20, min_periods=20)
        .mean()
    )

    for col, label, color in zip(
        THEME_COLUMNS,
        THEME_LABELS,
        THEME_COLORS
    ):
        ax.plot(
            rolling.index,
            rolling[col],
            label=label,
            color=color,
            linewidth=1.4
        )

    ax.set_title(
        "C. Theme similarity over time",
        loc="left"
    )
    ax.set_ylabel("20-session rolling mean")
    ax.set_xlabel("Year")

    ax.legend(
        frameon=False,
        fontsize=9,
        ncol=2
    )

    # D. Magnitudes of daily average embeddings
    ax = axes[1, 1]

    embedding_matrix = (
        dev[EMBEDDING_COLUMNS].to_numpy()
    )

    magnitudes = np.linalg.norm(
        embedding_matrix,
        axis=1
    )

    ax.hist(
        magnitudes,
        bins=30,
        color="#4477AA",
        edgecolor="white"
    )

    ax.axvline(
        magnitudes.mean(),
        color="#333333",
        linestyle="--",
        label=f"Mean: {magnitudes.mean():.3f}"
    )

    ax.set_title(
        "D. Daily embedding magnitudes",
        loc="left"
    )
    ax.set_xlabel("L2 norm of daily mean embedding")
    ax.set_ylabel("Number of trading sessions")
    ax.legend(frameon=False)

    # Format figure
    fig.suptitle(
        "News Feature Overview: Development Period",
        fontsize=19,
        fontweight="bold"
    )

    fig.text(
        0.5,
        0.935,
        f"2008–2014 | {len(dev):,} trading sessions "
        "| 384-dimensional headline embeddings",
        ha="center",
        fontsize=12,
        color="#555555"
    )

    fig.text(
        0.02,
        0.015,
        "Source: Daily News for Stock Market Prediction "
        "(Kaggle); all-MiniLM-L6-v2 embeddings. "
        "Theme scores measure topic similarity, not sentiment. "
        "Boxplot outliers are omitted for readability.",
        fontsize=9,
        color="#666666"
    )

    fig.tight_layout(rect=[0, 0.045, 1, 0.91])

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        FIGURE_DIR / "news_feature_overview.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n--- Embedding Magnitude Statistics ---")
    print(f"Mean: {magnitudes.mean():.4f}")
    print(f"Minimum: {magnitudes.min():.4f}")
    print(f"Maximum: {magnitudes.max():.4f}")

    print(f"\nFigure saved to: {output_path}")


if __name__ == "__main__":
    create_news_feature_overview()

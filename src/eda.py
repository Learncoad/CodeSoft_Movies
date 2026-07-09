import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import FIGURES_DIR, PROCESSED_DATA_PATH
from data_preprocessing import save_clean_data


def _load_clean_data() -> pd.DataFrame:
    if not PROCESSED_DATA_PATH.exists():
        return save_clean_data()
    return pd.read_csv(PROCESSED_DATA_PATH)


def create_eda_figures() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = _load_clean_data()
    sns.set_theme(style="whitegrid", palette="Set2")

    plt.figure(figsize=(10, 6))
    sns.histplot(df["rating"], bins=25, kde=True)
    plt.title("Distribution of IMDb Ratings")
    plt.xlabel("Rating")
    plt.ylabel("Movie Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "rating_distribution.png", dpi=160)
    plt.close()

    top_genres = df["primary_genre"].value_counts().head(12)
    plt.figure(figsize=(11, 6))
    sns.barplot(x=top_genres.values, y=top_genres.index)
    plt.title("Top Primary Genres")
    plt.xlabel("Movie Count")
    plt.ylabel("Genre")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "top_genres.png", dpi=160)
    plt.close()

    yearly = df.dropna(subset=["year"]).groupby("year", as_index=False)["rating"].mean()
    yearly = yearly[yearly["year"] >= 1950]
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=yearly, x="year", y="rating")
    plt.title("Average Rating Trend by Release Year")
    plt.xlabel("Year")
    plt.ylabel("Average Rating")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "rating_trend_by_year.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=df, x="votes_log", y="rating", alpha=0.45)
    plt.title("Audience Votes vs Rating")
    plt.xlabel("Log Votes")
    plt.ylabel("Rating")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "votes_vs_rating.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    create_eda_figures()
    print(f"Saved EDA figures: {FIGURES_DIR}")

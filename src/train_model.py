import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    REPORT_PATH,
    REPORTS_DIR,
    TEST_SIZE,
)
from data_preprocessing import save_clean_data


TARGET = "rating"
NUMERIC_FEATURES = ["year", "duration_min", "votes_log", "genre_count"]
TEXT_FEATURE = "creative_team"


def _load_clean_data() -> pd.DataFrame:
    if not PROCESSED_DATA_PATH.exists():
        return save_clean_data()
    return pd.read_csv(PROCESSED_DATA_PATH)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            (
                "text",
                TfidfVectorizer(
                    lowercase=True,
                    max_features=1800,
                    ngram_range=(1, 2),
                    min_df=2,
                ),
                TEXT_FEATURE,
            ),
        ]
    )


def _evaluate_model(name: str, pipeline: Pipeline, x_train, x_test, y_train, y_test) -> dict:
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    return {
        "model": name,
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": rmse,
        "r2": r2_score(y_test, predictions),
        "pipeline": pipeline,
        "predictions": predictions,
    }


def train_and_evaluate() -> pd.DataFrame:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = _load_clean_data()
    features = df[NUMERIC_FEATURES + [TEXT_FEATURE]]
    target = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    candidates = {
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }

    results = []
    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        results.append(_evaluate_model(name, pipeline, x_train, x_test, y_train, y_test))

    metrics = pd.DataFrame(
        [
            {
                "model": result["model"],
                "mae": round(result["mae"], 4),
                "rmse": round(result["rmse"], 4),
                "r2": round(result["r2"], 4),
            }
            for result in results
        ]
    ).sort_values(["rmse", "mae"], ascending=True)

    best_result = min(results, key=lambda item: item["rmse"])
    joblib.dump(best_result["pipeline"], MODEL_PATH)
    metrics.to_csv(METRICS_PATH, index=False)

    _save_prediction_plot(y_test, best_result["predictions"])
    _write_report(df, metrics, best_result["model"])
    return metrics


def _save_prediction_plot(y_true: pd.Series, predictions: np.ndarray) -> None:
    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=y_true, y=predictions, alpha=0.55)
    min_rating, max_rating = 1, 10
    plt.plot([min_rating, max_rating], [min_rating, max_rating], color="black", linestyle="--")
    plt.title("Actual vs Predicted Ratings")
    plt.xlabel("Actual Rating")
    plt.ylabel("Predicted Rating")
    plt.xlim(min_rating, max_rating)
    plt.ylim(min_rating, max_rating)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()


def _write_report(df: pd.DataFrame, metrics: pd.DataFrame, best_model_name: str) -> None:
    missing_summary = df.isna().mean().sort_values(ascending=False).head(8)
    metrics_markdown = metrics.to_markdown(index=False)
    missing_markdown = missing_summary.rename("missing_rate").to_frame().to_markdown()

    report = f"""# Movie Rating Prediction - Model Report

## Objective
Build a regression model that predicts Indian movie ratings using movie metadata such as genre, director, actors, release year, duration, and vote volume.

## Dataset Summary
- Clean training rows: {len(df):,}
- Target variable: `rating`
- Rating range: {df['rating'].min():.1f} to {df['rating'].max():.1f}
- Average rating: {df['rating'].mean():.2f}

## Data Cleaning
- Parsed `Year` values from strings like `(2019)`.
- Parsed `Duration` values from strings like `109 min`.
- Converted comma-formatted vote counts into numeric values and added `votes_log`.
- Created `primary_genre`, `genre_count`, and `creative_team` engineered features.
- Dropped rows where the target rating was unavailable.

## Model Comparison
{metrics_markdown}

Best model saved: **{best_model_name}**

## Missing Values After Cleaning
{missing_markdown}

## Key Visuals
- `reports/figures/rating_distribution.png`
- `reports/figures/top_genres.png`
- `reports/figures/rating_trend_by_year.png`
- `reports/figures/votes_vs_rating.png`
- `reports/figures/actual_vs_predicted.png`

## Business Interpretation
Ratings are influenced by content category, audience reach, release period, and creative team reputation. The model is suitable as a portfolio-grade baseline and can be improved later with richer features such as plot summary, language, budget, box office, critic reviews, and external popularity signals.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    output = train_and_evaluate()
    print(output.to_string(index=False))
    print(f"Saved model: {MODEL_PATH}")

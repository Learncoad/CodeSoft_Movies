import re
from typing import Iterable

import numpy as np
import pandas as pd

from config import PROCESSED_DATA_PATH, RAW_DATA_PATH


def read_movies(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Read the source CSV with a small encoding fallback."""
    for encoding in ("utf-8", "latin1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin1")


def _extract_number(value) -> float:
    if pd.isna(value):
        return np.nan
    match = re.search(r"\d+", str(value).replace(",", ""))
    return float(match.group()) if match else np.nan


def _clean_text(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    return text if text else "Unknown"


def _combine_text(row: pd.Series, columns: Iterable[str]) -> str:
    return " ".join(_clean_text(row.get(column)) for column in columns)


def clean_movies(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [column.strip().replace(" ", "_").lower() for column in cleaned.columns]

    cleaned["name"] = cleaned["name"].apply(_clean_text)
    cleaned["year"] = cleaned["year"].apply(_extract_number)
    cleaned["duration_min"] = cleaned["duration"].apply(_extract_number)
    cleaned["votes"] = cleaned["votes"].apply(_extract_number)
    cleaned["votes_log"] = np.log1p(cleaned["votes"])

    for column in ["genre", "director", "actor_1", "actor_2", "actor_3"]:
        cleaned[column] = cleaned[column].apply(_clean_text)

    cleaned["primary_genre"] = cleaned["genre"].str.split(",").str[0].str.strip().replace("", "Unknown")
    cleaned["genre_count"] = cleaned["genre"].apply(lambda value: len([g for g in str(value).split(",") if g.strip()]))
    cleaned["creative_team"] = cleaned.apply(
        lambda row: _combine_text(row, ["genre", "director", "actor_1", "actor_2", "actor_3"]),
        axis=1,
    )

    cleaned = cleaned.dropna(subset=["rating"]).copy()
    cleaned["rating"] = cleaned["rating"].astype(float)

    feature_columns = [
        "name",
        "year",
        "duration_min",
        "votes",
        "votes_log",
        "genre",
        "primary_genre",
        "genre_count",
        "director",
        "actor_1",
        "actor_2",
        "actor_3",
        "creative_team",
        "rating",
    ]
    return cleaned[feature_columns].drop_duplicates().reset_index(drop=True)


def save_clean_data() -> pd.DataFrame:
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned = clean_movies(read_movies())
    cleaned.to_csv(PROCESSED_DATA_PATH, index=False)
    return cleaned


if __name__ == "__main__":
    data = save_clean_data()
    print(f"Saved cleaned dataset: {PROCESSED_DATA_PATH}")
    print(f"Rows: {len(data):,}, Columns: {len(data.columns):,}")

import argparse

import joblib
import numpy as np
import pandas as pd

from config import MODEL_PATH


def predict_rating(
    year: int,
    duration_min: int,
    votes: int,
    genre: str,
    director: str,
    actor_1: str,
    actor_2: str,
    actor_3: str,
) -> float:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found. Run `python src/run_project.py` first.")

    creative_team = " ".join([genre, director, actor_1, actor_2, actor_3])
    sample = pd.DataFrame(
        [
            {
                "year": year,
                "duration_min": duration_min,
                "votes_log": np.log1p(votes),
                "genre_count": len([item for item in genre.split(",") if item.strip()]),
                "creative_team": creative_team,
            }
        ]
    )
    model = joblib.load(MODEL_PATH)
    prediction = float(model.predict(sample)[0])
    return max(1.0, min(10.0, prediction))


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict IMDb movie rating.")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--duration", type=int, required=True)
    parser.add_argument("--votes", type=int, default=0)
    parser.add_argument("--genre", type=str, required=True)
    parser.add_argument("--director", type=str, required=True)
    parser.add_argument("--actor1", type=str, required=True)
    parser.add_argument("--actor2", type=str, default="Unknown")
    parser.add_argument("--actor3", type=str, default="Unknown")
    args = parser.parse_args()

    rating = predict_rating(
        year=args.year,
        duration_min=args.duration,
        votes=args.votes,
        genre=args.genre,
        director=args.director,
        actor_1=args.actor1,
        actor_2=args.actor2,
        actor_3=args.actor3,
    )
    print(f"Predicted IMDb rating: {rating:.2f}/10")


if __name__ == "__main__":
    main()

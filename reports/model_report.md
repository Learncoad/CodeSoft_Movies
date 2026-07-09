# Movie Rating Prediction - Model Report

## Objective
Build a regression model that predicts Indian movie ratings using movie metadata such as genre, director, actors, release year, duration, and vote volume.

## Dataset Summary
- Clean training rows: 7,919
- Target variable: `rating`
- Rating range: 1.1 to 10.0
- Average rating: 5.84

## Data Cleaning
- Parsed `Year` values from strings like `(2019)`.
- Parsed `Duration` values from strings like `109 min`.
- Converted comma-formatted vote counts into numeric values and added `votes_log`.
- Created `primary_genre`, `genre_count`, and `creative_team` engineered features.
- Dropped rows where the target rating was unavailable.

## Model Comparison
| model            |    mae |   rmse |     r2 |
|:-----------------|-------:|-------:|-------:|
| Random Forest    | 0.7918 | 1.0462 | 0.4113 |
| Ridge Regression | 0.8658 | 1.1246 | 0.3198 |

Best model saved: **Random Forest**

## Missing Values After Cleaning
|               |   missing_rate |
|:--------------|---------------:|
| duration_min  |       0.261144 |
| name          |       0        |
| year          |       0        |
| votes         |       0        |
| votes_log     |       0        |
| genre         |       0        |
| primary_genre |       0        |
| genre_count   |       0        |

## Key Visuals
- `reports/figures/rating_distribution.png`
- `reports/figures/top_genres.png`
- `reports/figures/rating_trend_by_year.png`
- `reports/figures/votes_vs_rating.png`
- `reports/figures/actual_vs_predicted.png`

## Business Interpretation
Ratings are influenced by content category, audience reach, release period, and creative team reputation. The model is suitable as a portfolio-grade baseline and can be improved later with richer features such as plot summary, language, budget, box office, critic reviews, and external popularity signals.

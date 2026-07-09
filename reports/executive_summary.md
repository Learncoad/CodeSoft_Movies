# Executive Summary

## Problem

Estimate IMDb ratings for Indian movies from historical metadata including genre, director, actors, release year, duration, and audience votes.

## Dataset

- Raw rows: 15,509
- Rated rows used for modeling: 7,919
- Target: IMDb rating from 1 to 10

## Approach

The project uses a reproducible Scikit-learn pipeline. Numeric fields are cleaned, imputed, and standardized. Genre, director, and actor information is combined and transformed using TF-IDF. Ridge Regression and Random Forest are evaluated on the same 80/20 train-test split.

## Result

Random Forest was the strongest model:

- MAE: 0.7918
- RMSE: 1.0462
- R2: 0.4113

## Recommendation

Use this model as a portfolio-grade benchmark. For production use, add richer movie attributes, cross-validation, model monitoring, and explainability.

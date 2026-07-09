# IMDb India Movie Rating Prediction

An end-to-end machine learning project that predicts IMDb ratings for Indian movies using release year, duration, audience votes, genre, director, and actors.

This repository was developed as a data science internship project with a reproducible, recruiter-friendly structure covering data cleaning, exploratory analysis, feature engineering, regression modeling, evaluation, and command-line prediction.

![Internship task](assets/Movies.png)

## Project Highlights

- Cleaned and analyzed 15,509 raw movie records.
- Used 7,919 rated movies for supervised learning.
- Parsed inconsistent year, duration, and vote formats.
- Engineered vote, genre, and creative-team features.
- Converted high-cardinality text features with TF-IDF.
- Compared Ridge Regression and Random Forest models.
- Saved the best fitted pipeline for future predictions.
- Generated reusable EDA and model evaluation reports.

## Model Results

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Random Forest | 0.7918 | 1.0462 | 0.4113 |
| Ridge Regression | 0.8658 | 1.1246 | 0.3198 |

The Random Forest model performed best. Its MAE of approximately `0.79` means that predictions differ from actual ratings by about 0.79 rating points on average.

## Visual Analysis

### Rating Distribution

![Rating distribution](reports/figures/rating_distribution.png)

### Most Common Genres

![Top genres](reports/figures/top_genres.png)

### Actual vs Predicted Ratings

![Actual vs predicted](reports/figures/actual_vs_predicted.png)

Additional charts are available in `reports/figures/`.

## Project Structure

```text
codesoft_Movies/
|-- assets/
|   `-- Movies.png
|-- data/
|   |-- raw/
|   |   `-- IMDb Movies India.csv
|   |-- processed/
|   |   `-- movies_cleaned.csv
|   `-- README.md
|-- models/
|   `-- movie_rating_model.joblib
|-- notebooks/
|   `-- README.md
|-- reports/
|   |-- figures/
|   |-- metrics.csv
|   `-- model_report.md
|-- src/
|   |-- config.py
|   |-- data_preprocessing.py
|   |-- eda.py
|   |-- predict.py
|   |-- run_project.py
|   `-- train_model.py
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Technical Workflow

1. **Data ingestion:** Load the original CSV with encoding fallback.
2. **Data cleaning:** Standardize column names and parse numeric values.
3. **Feature engineering:** Create log votes, genre count, primary genre, and combined creative-team text.
4. **Text representation:** Apply TF-IDF to genre, director, and actor information.
5. **Modeling:** Train Ridge Regression and Random Forest regression pipelines.
6. **Evaluation:** Compare MAE, RMSE, and R2 on a held-out test set.
7. **Deployment artifact:** Save the complete preprocessing and prediction pipeline using Joblib.

## Run Locally

### 1. Open PowerShell in the project folder

```powershell
cd D:\CodeSoft\codesoft_Movies
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the complete project

```powershell
python src\run_project.py
```

This command recreates the cleaned dataset, charts, metrics, report, and trained model.

### 5. Make a prediction

```powershell
python src\predict.py `
  --year 2024 `
  --duration 135 `
  --votes 5000 `
  --genre "Drama, Thriller" `
  --director "Example Director" `
  --actor1 "Example Actor" `
  --actor2 "Example Actor Two" `
  --actor3 "Example Actor Three"
```

## Key Files

- `reports/model_report.md`: detailed model and data report.
- `reports/metrics.csv`: machine-readable model comparison.
- `models/movie_rating_model.joblib`: trained end-to-end model.
- `src/run_project.py`: single command entry point.
- `src/predict.py`: command-line prediction interface.

## Limitations

- The dataset contains many missing ratings and duration values.
- Movie ratings are subjective and can change over time.
- Budget, language, plot, reviews, and box-office information are unavailable.
- Historical vote count may introduce popularity bias.
- The model is a strong portfolio baseline, not a production IMDb replacement.

## Future Improvements

- Add cross-validation and hyperparameter optimization.
- Add plot-summary embeddings and language features.
- Add model explainability with SHAP.
- Track experiments using MLflow.
- Build a Streamlit web interface.
- Containerize the application with Docker.
- Add automated tests and CI using GitHub Actions.

## GitHub and LinkedIn

For GitHub, keep the repository public and add topics such as `machine-learning`, `data-science`, `regression`, `python`, `scikit-learn`, and `eda`.

For LinkedIn, describe the business problem, dataset size, feature engineering, model comparison, final MAE/RMSE/R2, and what you learned. Include screenshots from `reports/figures/` and link the GitHub repository.

## Author

Created as part of a data science internship project.

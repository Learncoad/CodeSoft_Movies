from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "IMDb Movies India.csv"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "movies_cleaned.csv"

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"

MODEL_PATH = MODELS_DIR / "movie_rating_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.csv"
REPORT_PATH = REPORTS_DIR / "model_report.md"

RANDOM_STATE = 42
TEST_SIZE = 0.2

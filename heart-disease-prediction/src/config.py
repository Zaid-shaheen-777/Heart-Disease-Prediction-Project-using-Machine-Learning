"""
Central configuration for the Heart Disease Prediction project.

Keeping paths, constants, and column definitions in one place avoids
"magic strings" scattered across scripts and makes the pipeline easy
to reconfigure (e.g. pointing to a new data file) without touching
business logic.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_PATH = DATA_DIR / "heart.csv"

MODEL_PATH = MODELS_DIR / "heart_disease_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.json"

# ---------------------------------------------------------------------------
# Data schema
# ---------------------------------------------------------------------------
TARGET_COLUMN = "target"

# Numeric columns that benefit from scaling (continuous / near-continuous)
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# Categorical / discrete-coded columns (already integer-encoded in the
# source data). Tree-based models don't need scaling for these, but we
# scale everything for the Logistic Regression / SVM candidates.
CATEGORICAL_FEATURES = [
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Human-readable descriptions, used in the README, notebook and the
# Streamlit app so end users don't need to guess what "cp" or "thal" mean.
COLUMN_DESCRIPTIONS = {
    "age": "Age of the patient (years)",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (0: typical angina, 1: atypical angina, "
          "2: non-anginal pain, 3: asymptomatic)",
    "trestbps": "Resting blood pressure (mm Hg on admission)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
    "restecg": "Resting electrocardiographic results (0,1,2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise induced angina (1 = yes, 0 = no)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of the peak exercise ST segment (0,1,2)",
    "ca": "Number of major vessels (0-4) colored by fluoroscopy",
    "thal": "Thalassemia (1 = normal, 2 = fixed defect, 3 = reversible defect)",
    "target": "Presence of heart disease (1 = disease, 0 = no disease)",
}

# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

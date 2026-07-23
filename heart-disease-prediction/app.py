"""
Streamlit demo app for the Heart Disease Prediction project.

Run with:
    streamlit run app.py

Tabs:
- Predict          : interactive form -> live prediction with probability
- Model Insights    : CV/test metrics, confusion matrix, feature importance
- Raw Data          : browsable/filterable view of the (cleaned) dataset
- About             : project background, dataset source, disclaimer
"""

import json

import pandas as pd
import streamlit as st

from src import config
from src.data_preprocessing import load_clean_data
from src.predict import predict_single

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="\u2764\ufe0f", layout="wide")


# ---------------------------------------------------------------------------
# Cached data / artifact loaders
# ---------------------------------------------------------------------------
@st.cache_data
def get_data() -> pd.DataFrame:
    return load_clean_data()


@st.cache_data
def get_metrics() -> dict:
    if config.METRICS_PATH.exists():
        with open(config.METRICS_PATH) as f:
            return json.load(f)
    return {}


@st.cache_data
def get_feature_importance() -> dict:
    if config.FEATURE_IMPORTANCE_PATH.exists():
        with open(config.FEATURE_IMPORTANCE_PATH) as f:
            return json.load(f)
    return {}


def model_is_ready() -> bool:
    return config.MODEL_PATH.exists() and config.SCALER_PATH.exists()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("\u2764\ufe0f Heart Disease Risk Predictor")
st.caption(
    "Educational demo built on the UCI Cleveland Heart Disease dataset. "
    "Not a medical device — see the About tab for details."
)

if not model_is_ready():
    st.error(
        "No trained model found in `models/`. Run `python -m src.train` "
        "from the project root first, then restart this app."
    )
    st.stop()

tab_predict, tab_insights, tab_data, tab_about = st.tabs(
    ["\U0001F52E Predict", "\U0001F4CA Model Insights", "\U0001F5C3\ufe0f Raw Data", "\u2139\ufe0f About"]
)

# --- Predict --------------------------------------------------------------
with tab_predict:
    st.subheader("Enter patient details")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=50)
        sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.selectbox(
            "Chest Pain Type",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "0 - Typical angina", 1: "1 - Atypical angina",
                2: "2 - Non-anginal pain", 3: "3 - Asymptomatic",
            }[x],
        )
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=120)
        thal = st.selectbox(
            "Thalassemia",
            options=[1, 2, 3],
            format_func=lambda x: {1: "1 - Normal", 2: "2 - Fixed defect", 3: "3 - Reversible defect"}[x],
        )

    with col2:
        chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "Yes" if x else "No")
        restecg = st.selectbox("Resting ECG Result", options=[0, 1, 2])
        thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina", options=[0, 1], format_func=lambda x: "Yes" if x else "No")

    with col3:
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        slope = st.selectbox("Slope of Peak Exercise ST Segment", options=[0, 1, 2])
        ca = st.selectbox("Number of Major Vessels Colored (ca)", options=[0, 1, 2, 3, 4])

    st.write("")
    if st.button("Predict", type="primary"):
        record = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        }
        result = predict_single(record)
        prob_pct = result["probability"] * 100

        if result["prediction"] == 1:
            st.error(f"**{result['label']}** — estimated probability: {prob_pct:.1f}%")
        else:
            st.success(f"**{result['label']}** — estimated probability of disease: {prob_pct:.1f}%")

        st.progress(min(max(result["probability"], 0.0), 1.0))
        st.caption(
            "This is a probability estimate from a statistical model trained on a "
            "small public dataset, not a clinical diagnosis."
        )

# --- Model Insights ---------------------------------------------------------
with tab_insights:
    metrics = get_metrics()
    if not metrics:
        st.warning("No metrics file found. Re-run training to generate `models/metrics.json`.")
    else:
        st.subheader(f"Selected model: `{metrics['best_model']}`")

        m = metrics["test_metrics"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", f"{m['accuracy']*100:.1f}%")
        c2.metric("Precision", f"{m['precision']*100:.1f}%")
        c3.metric("Recall", f"{m['recall']*100:.1f}%")
        c4.metric("F1 Score", f"{m['f1_score']*100:.1f}%")
        c5.metric("ROC-AUC", f"{m['roc_auc']:.3f}")

        st.write("")
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("**Cross-validation comparison (ROC-AUC, 5-fold)**")
            cv_df = pd.DataFrame(metrics["cv_results"]).T
            cv_df = cv_df.rename(columns={"cv_roc_auc_mean": "mean", "cv_roc_auc_std": "std"})
            st.bar_chart(cv_df["mean"])
            st.dataframe(cv_df.style.format("{:.4f}"))

        with col_b:
            st.markdown("**Confusion matrix (held-out test set)**")
            cm = pd.DataFrame(
                m["confusion_matrix"],
                index=["Actual: No Disease", "Actual: Disease"],
                columns=["Predicted: No Disease", "Predicted: Disease"],
            )
            st.dataframe(cm)
            st.caption(f"Train size: {metrics['n_train']} | Test size: {metrics['n_test']}")

        st.write("")
        importance = get_feature_importance()
        if importance:
            st.markdown("**Feature importance**")
            imp_df = pd.Series(importance, name="importance").sort_values(ascending=True)
            st.bar_chart(imp_df)

# --- Raw Data ---------------------------------------------------------------
with tab_data:
    df = get_data()
    st.subheader("Cleaned dataset")
    st.caption(
        f"{len(df)} rows after removing duplicates and imputing missing values "
        f"(raw source file had 1025 rows)."
    )

    with st.expander("Column reference"):
        ref = pd.DataFrame(
            {"column": list(config.COLUMN_DESCRIPTIONS.keys()),
             "description": list(config.COLUMN_DESCRIPTIONS.values())}
        )
        st.dataframe(ref, hide_index=True, use_container_width=True)

    target_filter = st.selectbox("Filter by target", options=["All", "Disease (1)", "No Disease (0)"])
    view = df
    if target_filter == "Disease (1)":
        view = df[df["target"] == 1]
    elif target_filter == "No Disease (0)":
        view = df[df["target"] == 0]

    st.dataframe(view, use_container_width=True)
    st.download_button(
        "Download filtered data as CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="heart_disease_filtered.csv",
        mime="text/csv",
    )

# --- About -------------------------------------------------------------------
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
This app predicts the likelihood of heart disease from routine clinical
measurements, using a model trained on the classic **UCI Cleveland Heart
Disease** dataset (as redistributed in the `heart_modif.csv` file bundled
with this repo).

**Pipeline summary**
1. Clean the raw data — fix a corrupted `chol` value, impute missing
   `chol`/`thalach` entries with the median, and drop duplicate rows.
2. Split into train/test **before** scaling to avoid data leakage.
3. Compare Logistic Regression, Random Forest, Gradient Boosting and
   SVM via 5-fold cross-validation (ROC-AUC).
4. Refit the best model on the full training set and evaluate once on
   the untouched test set.
5. Persist the model, scaler and metrics for reuse by this app.

See `notebooks/01_eda_and_modeling.ipynb` for the full exploratory data
analysis and modeling walkthrough, and `README.md` for setup
instructions.

**Disclaimer:** This tool is for educational/portfolio purposes only.
It is **not** a certified medical device and must never be used as a
substitute for professional medical advice, diagnosis, or treatment.
        """
    )

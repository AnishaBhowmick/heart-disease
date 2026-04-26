import os
from typing import List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

try:
    import shap
except ImportError:
    shap = None

MODEL_PATH = os.path.join("models", "best_heart_disease_model.joblib")
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def load_model(model_path: str = MODEL_PATH):
    """Load the saved model pipeline from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found. Train the model first using python src/model_training.py"
        )
    return joblib.load(model_path)


def prepare_patient_input(patient_data: dict) -> pd.DataFrame:
    """Convert a patient dictionary to a DataFrame for prediction."""
    return pd.DataFrame([patient_data])


def get_pipeline_feature_names(model) -> List[str]:
    """Get feature names after preprocessing for importance plots."""
    if not hasattr(model, "named_steps") or "preprocessor" not in model.named_steps:
        return []

    preprocessor = model.named_steps["preprocessor"]
    feature_names = []

    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            continue

        if name == "numeric":
            feature_names.extend(cols)
            continue

        if name == "categorical":
            encoder = transformer.named_steps["encoder"]
            encoded_names = encoder.get_feature_names_out(cols).tolist()
            feature_names.extend(encoded_names)
            continue

        feature_names.extend(cols)

    return feature_names


def get_feature_importance(model, top_n: int = 8) -> List[Tuple[str, float]]:
    """Return the top feature importances or coefficient magnitudes."""
    if not hasattr(model, "named_steps") or "classifier" not in model.named_steps:
        return []

    classifier = model.named_steps["classifier"]
    names = get_pipeline_feature_names(model)
    importances = []

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        coef = np.abs(classifier.coef_).ravel()
        importances = coef
    else:
        return []

    if len(names) != len(importances):
        return []

    importance_pairs = list(zip(names, importances))
    sorted_pairs = sorted(importance_pairs, key=lambda item: item[1], reverse=True)
    return sorted_pairs[:top_n]


def explain_feature_importance(feature_importances: List[Tuple[str, float]], top_n: int = 3) -> str:
    """Create a human-readable explanation from the top features."""
    if not feature_importances:
        return "The model prediction is based on the trained heart disease risk pipeline."

    top_features = [name for name, _ in feature_importances[:top_n]]
    if len(top_features) == 1:
        return f"The most important factor for this prediction was {top_features[0]}."

    feature_list = ", ".join(top_features[:-1]) + f" and {top_features[-1]}"
    return f"The most important factors for this prediction were {feature_list}."


def risk_category(probability: Optional[float]) -> str:
    if probability is None:
        return "Unknown"
    if probability < 0.35:
        return "Low Risk"
    if probability < 0.65:
        return "Medium Risk"
    return "High Risk"


def risk_color(probability: Optional[float]) -> str:
    if probability is None:
        return "gray"
    if probability < 0.35:
        return "#2ecc71"
    if probability < 0.65:
        return "#f1c40f"
    return "#e74c3c"


def health_score(probability: Optional[float]) -> Optional[float]:
    if probability is None:
        return None
    return round((1.0 - probability) * 100, 1)


def predict_patient(model, patient_data: dict) -> dict:
    """Predict heart disease risk for a single patient."""
    X_new = prepare_patient_input(patient_data)
    prediction = int(model.predict(X_new)[0])
    probability = None

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(X_new)[0][1])

    return {
        "prediction": prediction,
        "probability": probability,
        "risk": risk_category(probability),
        "risk_color": risk_color(probability),
        "health_score": health_score(probability),
    }


def explain_prediction(model, patient_data: dict, top_n: int = 3) -> str:
    X_new = prepare_patient_input(patient_data)
    feature_importances = get_feature_importance(model, top_n=top_n)

    if shap is None:
        return explain_feature_importance(feature_importances, top_n=top_n)

    try:
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        X_transformed = preprocessor.transform(X_new)
        explainer = shap.Explainer(classifier, X_transformed)
        shap_values = explainer(X_transformed)
        shap_summary = shap_values.values[0]
        feature_names = get_pipeline_feature_names(model)
        importance_pairs = sorted(
            zip(feature_names, np.abs(shap_summary).tolist()),
            key=lambda item: item[1],
            reverse=True,
        )[:top_n]
        features = [name for name, _ in importance_pairs]
        return explain_feature_importance(features, top_n=top_n)
    except Exception:
        return explain_feature_importance(feature_importances, top_n=top_n)

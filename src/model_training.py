import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_preprocessing import load_data, build_preprocessor, split_data
from src.prediction import get_pipeline_feature_names
from src.evaluation import evaluate_model, plot_confusion_matrix

MODEL_DIR = os.path.join("models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_heart_disease_model.joblib")
DATA_PATH = os.path.join("data", "heart_disease_data.csv")


def build_model_pipelines(preprocessor):
    """Build model pipelines with preprocessing included."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        C=0.5,
                        penalty="elasticnet",
                        l1_ratio=0,
                        solver="saga",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=5,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def save_model(model, output_path: str):
    """Persist the best model pipeline to disk."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)
    print(f"Best model saved to {output_path}")


def analyze_correlations(X):
    """Analyze feature correlations and save a heatmap."""
    corr = X.corr()
    high_corr = []
    for i in corr.columns:
        for j in corr.columns:
            if i < j and abs(corr.loc[i, j]) > 0.9:
                high_corr.append((i, j, corr.loc[i, j]))

    print("\nCorrelation matrix summary:")
    if high_corr:
        for a, b, value in high_corr:
            print(f"Highly correlated pair: {a} vs {b} -> {value:.3f}")
    else:
        print("No feature pairs with correlation above 0.90 detected.")

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    heatmap_path = os.path.join(MODEL_DIR, "feature_correlation_heatmap.png")
    os.makedirs(MODEL_DIR, exist_ok=True)
    plt.savefig(heatmap_path, dpi=150)
    plt.close()
    print(f"Saved correlation heatmap to {heatmap_path}")


def get_feature_importances(pipeline):
    """Return normalized importances for a fitted pipeline."""
    feature_names = get_pipeline_feature_names(pipeline)
    classifier = pipeline.named_steps["classifier"]

    if hasattr(classifier, "coef_"):
        importances = np.abs(classifier.coef_).ravel()
    elif hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    else:
        importances = np.zeros(len(feature_names))

    total = np.sum(importances)
    normalized = importances / total if total > 0 else importances
    return feature_names, normalized


def print_feature_importance_summary(pipeline, model_name):
    feature_names, importances = get_feature_importances(pipeline)
    sorted_pairs = sorted(zip(feature_names, importances), key=lambda item: item[1], reverse=True)

    print(f"\n{model_name} normalized feature importance:")
    for feature, score in sorted_pairs:
        print(f"  {feature}: {score:.4f}")

    if sorted_pairs and sorted_pairs[0][1] > 0.5:
        print(
            f"Warning: {sorted_pairs[0][0]} dominates with {sorted_pairs[0][1]:.2f} importance. "
            "Consider reviewing feature scaling or model configuration."
        )


def train_models():
    """Load data, train balanced models, and persist the best pipeline."""
    print("Loading dataset...")
    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(df)

    print("Analyzing correlations across clinical features...")
    analyze_correlations(X_train)

    preprocessor = build_preprocessor()
    pipelines = build_model_pipelines(preprocessor)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    performance = {}
    for name, pipeline in pipelines.items():
        print(f"\nTraining {name} with StratifiedKFold cross-validation...")
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1"],
            n_jobs=-1,
        )
        print(
            f"{name} CV accuracy: {np.mean(cv_results['test_accuracy']):.4f} "
            f"± {np.std(cv_results['test_accuracy']):.4f}"
        )
        print(
            f"{name} CV F1-score: {np.mean(cv_results['test_f1']):.4f} "
            f"± {np.std(cv_results['test_f1']):.4f}"
        )

        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test, display=False)
        print(f"{name} test Accuracy: {metrics['accuracy']:.4f}, F1-score: {metrics['f1_score']:.4f}")
        print_feature_importance_summary(pipeline, name)

        performance[name] = {
            **metrics,
            "pipeline": pipeline,
            "cv_accuracy": np.mean(cv_results["test_accuracy"]),
            "cv_f1": np.mean(cv_results["test_f1"]),
        }

    best_name = max(performance, key=lambda key: performance[key]["cv_f1"])
    best_pipeline = performance[best_name]["pipeline"]

    print(f"\nBest model selected: {best_name}")
    save_model(best_pipeline, MODEL_PATH)

    print("\nEvaluating best model with a confusion matrix...")
    plot_confusion_matrix(best_pipeline, X_test, y_test, output_path=os.path.join(MODEL_DIR, "confusion_matrix.png"))
    print("Training complete.")
    return best_name, performance


if __name__ == "__main__":
    train_models()

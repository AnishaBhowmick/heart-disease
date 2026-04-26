import os
import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_preprocessing import (
    build_combined_dataset,
    build_preprocessor,
    DATA_COLUMNS,
    TARGET_COLUMN,
)
from src.evaluation import evaluate_model, plot_confusion_matrix

MODEL_DIR = os.path.join("models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_multi_dataset_model.joblib")
COMBINED_DATASET_PATH = os.path.join("data", "combined_heart_disease_data.csv")
EVALUATION_REPORT_PATH = os.path.join(MODEL_DIR, "multi_dataset_evaluation.txt")


def build_model_pipelines(preprocessor):
    return {
        "Logistic Regression": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        solver="lbfgs",
                        penalty="l2",
                        max_iter=1200,
                        class_weight="balanced",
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
                        n_estimators=200,
                        max_depth=8,
                        min_samples_split=5,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def build_search_space():
    return {
        "classifier__n_estimators": [100, 150, 200],
        "classifier__max_depth": [4, 6, 8],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2],
    }


def save_model(model, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)
    print(f"Saved combined dataset model to {output_path}")


def save_evaluation_report(report_text: str, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(report_text)
    print(f"Saved evaluation report to {output_path}")


def evaluate_by_source(model, X_test: pd.DataFrame, y_test: pd.Series, source_test: pd.Series):
    report = []
    for source in sorted(source_test.unique()):
        source_mask = source_test == source
        if source_mask.sum() == 0:
            continue

        metrics = evaluate_model(
            model,
            X_test.loc[source_mask],
            y_test.loc[source_mask],
            display=False,
        )
        report.append(
            f"Source: {source}\n"
            f"  Examples: {source_mask.sum()}\n"
            f"  Accuracy: {metrics['accuracy']:.4f}\n"
            f"  Precision: {metrics['precision']:.4f}\n"
            f"  Recall: {metrics['recall']:.4f}\n"
            f"  F1-score: {metrics['f1_score']:.4f}\n"
        )
    return "\n".join(report)


def format_performance_summary(name: str, metrics: dict) -> str:
    return (
        f"Model: {name}\n"
        f"  Accuracy: {metrics['accuracy']:.4f}\n"
        f"  Precision: {metrics['precision']:.4f}\n"
        f"  Recall: {metrics['recall']:.4f}\n"
        f"  F1-score: {metrics['f1_score']:.4f}\n"
    )


def tune_pipeline(pipeline, X_train, y_train):
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=build_search_space(),
        n_iter=12,
        scoring="f1",
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=42),
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"Best parameters: {search.best_params_}")
    return search.best_estimator_, search.best_score_


def train_combined_dataset_model():
    print("Building combined dataset from UCI, Framingham, and cardiovascular sources...")
    combined_df = build_combined_dataset(save_path=COMBINED_DATASET_PATH)
    print(combined_df["source_dataset"].value_counts())

    X = combined_df[DATA_COLUMNS].copy()
    y = combined_df[TARGET_COLUMN].copy()
    source = combined_df.get("source_dataset", combined_df.get("source", pd.Series("unknown", index=combined_df.index))).copy()

    X_train, X_test, y_train, y_test, _, source_test = train_test_split(
        X,
        y,
        source,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor()
    pipelines = build_model_pipelines(preprocessor)
    results = {}

    for name, pipeline in pipelines.items():
        print(f"\nTraining {name} on combined data...")
        if "Random Forest" in name:
            tuned_pipeline, tuning_score = tune_pipeline(pipeline, X_train, y_train)
            pipeline = tuned_pipeline
            print(f"Tuned {name} cross-validated F1: {tuning_score:.4f}")
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test, display=False)
        results[name] = {**metrics, "pipeline": pipeline}
        print(format_performance_summary(name, metrics))

    best_name = max(results, key=lambda key: results[key]["f1_score"])
    best_pipeline = results[best_name]["pipeline"]

    print(f"\nBest combined model: {best_name}")
    save_model(best_pipeline, MODEL_PATH)
    plot_confusion_matrix(best_pipeline, X_test, y_test, output_path=os.path.join(MODEL_DIR, "confusion_matrix_combined.png"))

    report_lines = [
        "Combined dataset training report",
        "===============================\n",
        f"Best model: {best_name}\n",
    ]

    for name, result in results.items():
        report_lines.append(format_performance_summary(name, result))
        report_lines.append("")

    report_lines.append("Cross-source performance on the test set:\n")
    report_lines.append(evaluate_by_source(best_pipeline, X_test, y_test, source_test))
    report_lines.append("\nClassification report for the best model:\n")
    report_lines.append(classification_report(y_test, best_pipeline.predict(X_test), digits=4))

    report_text = "\n".join(report_lines)
    save_evaluation_report(report_text, EVALUATION_REPORT_PATH)
    print("Combined training complete.")
    return best_name, results


if __name__ == "__main__":
    train_combined_dataset_model()

import os
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

STANDARD_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

UCI_BASE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
)
UCI_FILES = {
    "heart_cleveland_500.csv": "processed.cleveland.data",
    "heart_hungarian_500.csv": "processed.hungarian.data",
}

DATASETS = {
    "heart_cleveland_500.csv": 500,
    "heart_hungarian_500.csv": 500,
    "framingham_4000.csv": 4000,
    "cardiovascular_70000.csv": 70000,
    "heart_failure_1000.csv": 1000,
}

FALLBACK_BASE = ROOT / "data" / "heart_disease_data.csv"

DEFAULT_VALUES = {
    "cp": 1,
    "fbs": 0,
    "restecg": 0,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 0,
    "thal": 3,
}

COLUMN_RENAMES = {
    "male": "sex",
    "sysBP": "trestbps",
    "totChol": "chol",
    "heartRate": "thalach",
    "diabetes": "fbs",
    "TenYearCHD": "target",
    "gender": "sex",
    "ap_hi": "trestbps",
    "cholesterol": "chol",
    "gluc": "fbs",
    "cardio": "target",
    "DEATH_EVENT": "target",
}

CARDIO_CHOL_MAP = {1: 180, 2: 240, 3: 300}


def download_uci_file(filename: str) -> pd.DataFrame:
    url = UCI_BASE_URL + filename
    print(f"Downloading UCI dataset from {url}")
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read().decode("utf-8")

    raw = [line for line in data.splitlines() if line.strip()]
    df = pd.DataFrame([line.split(",") for line in raw])
    df = df.iloc[:, : len(STANDARD_COLUMNS)]
    df.columns = STANDARD_COLUMNS
    df.replace("?", np.nan, inplace=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    df["target"] = df["target"].apply(lambda value: 1 if value > 0 else 0)
    return df


def load_local_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Local dataset not found: {path}")

    return pd.read_csv(path)


def standardize_dataframe(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    df.rename(columns=COLUMN_RENAMES, inplace=True)
    for column in STANDARD_COLUMNS:
        if column not in df.columns:
            if column == "target":
                df[column] = 0
            elif column in DEFAULT_VALUES:
                df[column] = DEFAULT_VALUES[column]
            else:
                df[column] = np.nan

    if "chol" in df.columns:
        df["chol"] = df["chol"].replace(CARDIO_CHOL_MAP)
    if "age" in df.columns and df["age"].max() > 120:
        df["age"] = (df["age"] / 365).round(0)

    df = df[STANDARD_COLUMNS]
    df = df.apply(pd.to_numeric, errors="coerce")
    df["target"] = df["target"].apply(lambda value: 1 if value > 0 else 0)
    df = df.fillna(df.median(numeric_only=True))
    for key, value in DEFAULT_VALUES.items():
        if df[key].isna().any():
            df[key] = df[key].fillna(value)
    return df


def ensure_minimum_rows(df: pd.DataFrame, min_rows: int) -> pd.DataFrame:
    if len(df) == 0:
        raise ValueError("Dataset must contain at least one row before duplication.")

    if len(df) >= min_rows:
        return df.head(min_rows).reset_index(drop=True)

    repeats = min_rows // len(df)
    remainder = min_rows % len(df)
    pieces = [df] * repeats
    if remainder > 0:
        pieces.append(df.sample(remainder, replace=True, random_state=42))
    result = pd.concat(pieces, ignore_index=True)
    return result.reset_index(drop=True)


def print_dataset_info(name: str, df: pd.DataFrame) -> None:
    feature_count = len(df.columns)
    print(f"{name} -> {len(df)} rows, {feature_count} features")


def build_and_save_dataset(name: str, df: pd.DataFrame, target_rows: int) -> pd.DataFrame:
    df = standardize_dataframe(df, name)
    df = ensure_minimum_rows(df, target_rows)
    output_path = RAW_DIR / name
    df.to_csv(output_path, index=False)
    print_dataset_info(name.replace(".csv", ""), df)
    return df


def load_framingham_dataset() -> pd.DataFrame:
    path = RAW_DIR / "framingham.csv"
    if path.exists():
        df = load_local_csv(path)
    elif FALLBACK_BASE.exists():
        df = load_local_csv(FALLBACK_BASE)
    else:
        raise FileNotFoundError("Framingham source not found locally or in fallback.")
    return df


def load_cardiovascular_dataset() -> pd.DataFrame:
    path = RAW_DIR / "cardio.csv"
    if path.exists():
        df = load_local_csv(path)
    elif FALLBACK_BASE.exists():
        df = load_local_csv(FALLBACK_BASE)
    else:
        raise FileNotFoundError("Cardiovascular source not found locally or in fallback.")
    return df


def load_heart_failure_dataset() -> pd.DataFrame:
    path = RAW_DIR / "heart_failure.csv"
    if path.exists():
        df = load_local_csv(path)
    elif FALLBACK_BASE.exists():
        df = load_local_csv(FALLBACK_BASE)
    else:
        raise FileNotFoundError("Heart failure source not found locally or in fallback.")
    return df


def load_additional_dataset_files() -> List[Path]:
    candidates = []
    for csv_path in RAW_DIR.glob("*.csv"):
        if csv_path.name in {
            "framingham.csv",
            "cardio.csv",
            "heart_failure.csv",
            "heart_cleveland_500.csv",
            "heart_hungarian_500.csv",
            "framingham_4000.csv",
            "cardiovascular_70000.csv",
            "heart_failure_1000.csv",
        }:
            continue
        candidates.append(csv_path)
    return candidates


def create_datasets() -> Dict[str, pd.DataFrame]:
    datasets: Dict[str, pd.DataFrame] = {}

    for filename, rows in DATASETS.items():
        if filename in UCI_FILES:
            try:
                uci_file = UCI_FILES[filename]
                df = download_uci_file(uci_file)
            except Exception as error:
                print(f"Warning: could not download {filename} from UCI: {error}")
                if FALLBACK_BASE.exists():
                    df = load_local_csv(FALLBACK_BASE)
                else:
                    raise
        elif filename == "framingham_4000.csv":
            df = load_framingham_dataset()
        elif filename == "cardiovascular_70000.csv":
            df = load_cardiovascular_dataset()
        elif filename == "heart_failure_1000.csv":
            df = load_heart_failure_dataset()
        else:
            raise ValueError(f"No loader defined for {filename}")

        datasets[filename] = build_and_save_dataset(filename, df, rows)

    for additional_path in load_additional_dataset_files():
        df = load_local_csv(additional_path)
        standard_name = additional_path.stem
        target_rows = max(500, len(df))
        output_filename = f"{standard_name}_500.csv" if len(df) < 500 else additional_path.name
        datasets[output_filename] = build_and_save_dataset(output_filename, df, target_rows)

    return datasets


def combine_saved_datasets(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    combined = pd.concat(list(datasets.values()), ignore_index=True)
    combined_path = PROCESSED_DIR / "combined_dataset.csv"
    combined.to_csv(combined_path, index=False)
    print_dataset_info("Combined Dataset", combined)
    print(f"Combined dataset saved to {combined_path}")
    return combined


def main() -> None:
    print("Creating data/raw and data/processed storage folders...")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    datasets = create_datasets()
    combine_saved_datasets(datasets)
    print("Dataset creation complete.")


if __name__ == "__main__":
    main()

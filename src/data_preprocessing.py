import glob
import os
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

DATA_COLUMNS = [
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
]
TARGET_COLUMN = "target"
SOURCE_COLUMN = "source_dataset"
RAW_DATA_DIR = os.path.join("data", "raw")
FRAMINGHAM_PATH = os.path.join(RAW_DATA_DIR, "framingham.csv")
CARDIO_PATH = os.path.join(RAW_DATA_DIR, "cardio.csv")

DEFAULT_FEATURE_VALUES = {
    "cp": 1,
    "fbs": 0,
    "restecg": 0,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 0,
    "thal": 3,
}


def _convert_numeric(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(pd.to_numeric, errors="coerce")


def _fill_missing_heart_features(df: pd.DataFrame) -> pd.DataFrame:
    for column, default in DEFAULT_FEATURE_VALUES.items():
        if column not in df.columns or df[column].isna().any():
            df[column] = df.get(column, pd.Series(default, index=df.index)).fillna(default)
    return df


def _standardize_dataset(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column in dataset from {source}")

    df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(lambda x: 1 if x > 0 else 0)
    df = _fill_missing_heart_features(df)
    df[SOURCE_COLUMN] = source
    return df[[*DATA_COLUMNS, TARGET_COLUMN, SOURCE_COLUMN]]


def load_uci_dataset(path: str, source_name: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, na_values="?", engine="python")
    if df.shape[1] < len(DATA_COLUMNS) + 1:
        raise ValueError(f"UCI source {path} does not contain the expected number of columns.")

    df = df.iloc[:, : len(DATA_COLUMNS) + 1]
    df.columns = [*DATA_COLUMNS, TARGET_COLUMN]
    df = _convert_numeric(df)
    df = _fill_missing_heart_features(df)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(lambda x: 1 if x > 0 else 0)
    df[SOURCE_COLUMN] = source_name
    return df[[*DATA_COLUMNS, TARGET_COLUMN, SOURCE_COLUMN]]


def load_uci_datasets(directory: str = RAW_DATA_DIR) -> List[pd.DataFrame]:
    patterns = [
        "*processed.cleveland.data",
        "*processed.hungarian.data",
        "*processed.switzerland.data",
        "*processed.va.data",
    ]
    frames = []

    for pattern in patterns:
        for path in glob.glob(os.path.join(directory, pattern)):
            source_name = os.path.splitext(os.path.basename(path))[0]
            try:
                frames.append(load_uci_dataset(path, source_name))
            except Exception as exc:
                print(f"Warning: failed to load UCI file {path}: {exc}")

    return frames


def _map_cholesterol(value):
    if pd.isna(value):
        return np.nan
    if value in [1, 2, 3]:
        return {1: 180, 2: 240, 3: 300}[value]
    return value


def _load_generic_csv(
    path: str,
    rename_map: Dict[str, str],
    source: str,
    target_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _convert_numeric(df)
    df.rename(columns=rename_map, inplace=True)

    if target_map is not None:
        df[TARGET_COLUMN] = df[target_map[0]].map(target_map[1]).fillna(0).astype(int)

    df = _fill_missing_heart_features(df)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna(0).astype(int)
    df[SOURCE_COLUMN] = source
    return df[[*DATA_COLUMNS, TARGET_COLUMN, SOURCE_COLUMN]]


def load_framingham_dataset(dataset_path: str = FRAMINGHAM_PATH) -> pd.DataFrame:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Framingham dataset not found at {dataset_path}. Add a CSV file with the expected columns or change the path."
        )

    df = pd.read_csv(dataset_path)
    df = _convert_numeric(df)
    df = df.rename(
        columns={
            "male": "sex",
            "sysBP": "trestbps",
            "totChol": "chol",
            "heartRate": "thalach",
            "diabetes": "fbs",
            "TenYearCHD": TARGET_COLUMN,
        }
    )

    df["sex"] = df["sex"].fillna(0).astype(int)
    df["fbs"] = df["fbs"].fillna(0).astype(int)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna(0).astype(int)
    df = _fill_missing_heart_features(df)
    df.fillna(df.median(numeric_only=True), inplace=True)
    df[SOURCE_COLUMN] = "framingham"
    return df[[*DATA_COLUMNS, TARGET_COLUMN, SOURCE_COLUMN]]


def load_cardiovascular_dataset(dataset_path: str = CARDIO_PATH) -> pd.DataFrame:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Cardiovascular dataset not found at {dataset_path}. Add a CSV file with the expected columns or change the path."
        )

    df = pd.read_csv(dataset_path)
    df = _convert_numeric(df)

    if "age" in df.columns and df["age"].max() > 120:
        df["age"] = (df["age"] / 365).round(0).astype(int)

    df = df.rename(
        columns={
            "gender": "sex",
            "ap_hi": "trestbps",
            "cholesterol": "chol",
            "gluc": "fbs",
            "cardio": TARGET_COLUMN,
        }
    )

    df["sex"] = df["sex"].apply(lambda x: 1 if x == 1 else 0).fillna(0).astype(int)
    df["trestbps"] = df["trestbps"].fillna(df["trestbps"].median())
    df["chol"] = df["chol"].apply(_map_cholesterol).fillna(220)
    df["fbs"] = df["fbs"].apply(lambda x: 1 if x > 1 else 0).fillna(0).astype(int)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna(0).astype(int)
    df["thalach"] = df.get("thalach", pd.Series(np.nan, index=df.index)).fillna(
        (220 - df["age"]).clip(lower=100, upper=200)
    )

    df = _fill_missing_heart_features(df)
    df.fillna(df.median(numeric_only=True), inplace=True)
    df[SOURCE_COLUMN] = "cardio"
    return df[[*DATA_COLUMNS, TARGET_COLUMN, SOURCE_COLUMN]]


def load_heart_failure_dataset(dataset_path: str) -> pd.DataFrame:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Heart failure dataset not found at {dataset_path}. Add a CSV file to data/raw."
        )

    df = pd.read_csv(dataset_path)
    df = _convert_numeric(df)
    df["sex"] = df["sex"].fillna(0).astype(int)
    df["trestbps"] = df.get("high_blood_pressure", 0).apply(lambda x: 150 if x == 1 else 120)
    df["chol"] = df.get("cholesterol", 220).apply(_map_cholesterol).fillna(220)
    df["fbs"] = df.get("diabetes", 0).astype(int)
    df["thalach"] = df.get("heartRate", 120).fillna(120)
    df[TARGET_COLUMN] = df.get("DEATH_EVENT", 0).astype(int)
    df["cp"] = 4
    df["restecg"] = 0
    df["exang"] = 0
    df["oldpeak"] = 1.0
    df["slope"] = 2
    df["ca"] = 0
    df["thal"] = 3
    df = _fill_missing_heart_features(df)
    df = df[[*DATA_COLUMNS, TARGET_COLUMN]]
    df[SOURCE_COLUMN] = "heart_failure"
    return df[[*DATA_COLUMNS, TARGET_COLUMN, SOURCE_COLUMN]]


def load_cardiovascular_risk_dataset(dataset_path: str) -> pd.DataFrame:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Cardiovascular risk dataset not found at {dataset_path}. Add a CSV file to data/raw."
        )

    df = pd.read_csv(dataset_path)
    df = _convert_numeric(df)
    if "gender" in df.columns:
        df["sex"] = df["gender"].apply(lambda x: 1 if x == 1 else 0)
    if "ap_hi" in df.columns:
        df["trestbps"] = df["ap_hi"]
    if "cholesterol" in df.columns:
        df["chol"] = df["cholesterol"].apply(_map_cholesterol)
    if "gluc" in df.columns:
        df["fbs"] = df["gluc"].apply(lambda x: 1 if x > 1 else 0)
    if "cardio" in df.columns:
        df[TARGET_COLUMN] = df["cardio"].astype(int)

    df["age"] = df["age"].fillna(df["age"].median()).astype(int)
    df["thalach"] = df.get("thalach", pd.Series(np.nan, index=df.index)).fillna(140)
    df["cp"] = df.get("cp", 4)
    df["restecg"] = df.get("restecg", 0)
    df["exang"] = df.get("exang", 0)
    df["oldpeak"] = df.get("oldpeak", 1.0)
    df["slope"] = df.get("slope", 2)
    df["ca"] = df.get("ca", 0)
    df["thal"] = df.get("thal", 3)
    df = _fill_missing_heart_features(df)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna(0).astype(int)
    df[SOURCE_COLUMN] = "cardio_risk"
    return df[[*DATA_COLUMNS, TARGET_COLUMN, SOURCE_COLUMN]]


def load_additional_kaggle_datasets() -> List[pd.DataFrame]:
    frames = []
    for path in glob.glob(os.path.join(RAW_DATA_DIR, "*heart*failure*.csv")):
        try:
            frames.append(load_heart_failure_dataset(path))
        except Exception as exc:
            print(f"Warning: failed to load heart failure dataset {path}: {exc}")
    for path in glob.glob(os.path.join(RAW_DATA_DIR, "*cardiovascular*risk*.csv")):
        try:
            frames.append(load_cardiovascular_risk_dataset(path))
        except Exception as exc:
            print(f"Warning: failed to load cardiovascular risk dataset {path}: {exc}")
    return frames


try:
    from imblearn.over_sampling import SMOTE
    IMBLEARN_AVAILABLE = True
except ImportError:
    SMOTE = None
    IMBLEARN_AVAILABLE = False


def balance_dataset(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    if not IMBLEARN_AVAILABLE:
        print("imbalanced-learn not installed; returning the original dataset without SMOTE balancing.")
        return df

    print("Balancing the dataset with SMOTE...")
    X = df[DATA_COLUMNS]
    y = df[TARGET_COLUMN]
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    balanced_df = pd.concat([X_resampled, y_resampled], axis=1)
    return balanced_df


def build_combined_dataset(
    include_sources: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    balance: bool = True,
) -> pd.DataFrame:
    if include_sources is None:
        include_sources = ["uci", "framingham", "cardio", "heart_failure", "cardio_risk"]

    frames = []

    if "uci" in include_sources:
        frames.extend(load_uci_datasets())
    if "framingham" in include_sources:
        try:
            frames.append(load_framingham_dataset())
        except FileNotFoundError as exc:
            print(f"Warning: {exc}")
    if "cardio" in include_sources:
        try:
            frames.append(load_cardiovascular_dataset())
        except FileNotFoundError as exc:
            print(f"Warning: {exc}")
    if "heart_failure" in include_sources:
        frames.extend(load_additional_kaggle_datasets())

    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        raise FileNotFoundError(
            "No datasets were loaded. Verify that raw data files are available under data/raw/."
        )

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates()
    combined = combined.reset_index(drop=True)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        combined.to_csv(save_path, index=False)

    if balance:
        combined = balance_dataset(combined)

    return combined


def summarize_dataset(df: pd.DataFrame) -> str:
    source_counts = df[SOURCE_COLUMN].value_counts().to_dict() if SOURCE_COLUMN in df.columns else {}
    target_counts = df[TARGET_COLUMN].value_counts().to_dict()
    return (
        f"Loaded {len(df)} rows across {len(source_counts)} sources. "
        f"Source counts: {source_counts}. Target distribution: {target_counts}."
    )


def build_preprocessor() -> ColumnTransformer:
    numeric_features = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    categorical_features = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor


def prepare_feature_matrix(df: pd.DataFrame):
    X = df[DATA_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X, y = prepare_feature_matrix(df)
    stratify = y if y.nunique() > 1 else None
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

"""
preprocessing.py
----------------
Data cleaning and preparation for the Heart Disease Prediction project.

Steps:
  1. Load raw CSV
  2. Standardise column names
  3. Encode categorical variables
  4. Impute missing values (median for numeric, mode for categorical)
  5. Verify no NaNs remain
  6. Return ML-ready DataFrame + feature/target arrays
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------

def load_data(path: str = "../data/heart_disease.csv") -> pd.DataFrame:
    """Load the raw CSV and return a DataFrame."""
    df = pd.read_csv(path)
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    print(f"[load] Loaded {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# 2. Clean column names & standardise target
# ---------------------------------------------------------------------------

def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names to snake_case and fix the target column."""
    rename_map = {
        "Heart_ stroke": "target",
        "Heart_stroke":  "target",
    }
    df = df.rename(columns=rename_map)

    # Lower-case every column name and replace spaces with underscores
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(" ", "_", regex=False)
    )
    print("[standardise] Columns:", df.columns.tolist())
    return df


# ---------------------------------------------------------------------------
# 3. Encode categoricals
# ---------------------------------------------------------------------------

GENDER_MAP     = {"Male": 1, "Female": 0}
EDUCATION_MAP  = {
    "uneducated":    0,
    "primaryschool": 1,
    "graduate":      2,
    "postgraduate":  3,
}
TARGET_MAP     = {"yes": 1, "Yes": 1, "No": 0, "no": 0}
STROKE_MAP     = {"Yes": 1, "yes": 1, "No": 0, "no": 0}


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Convert string/object columns to numeric codes."""
    df = df.copy()

    if "gender" in df.columns:
        df["gender"] = df["gender"].map(GENDER_MAP)

    if "education" in df.columns:
        df["education"] = df["education"].str.strip().str.lower().map(
            {k.lower(): v for k, v in EDUCATION_MAP.items()}
        )

    if "prevalentstroke" in df.columns:
        df["prevalentstroke"] = df["prevalentstroke"].map(STROKE_MAP)

    if "target" in df.columns:
        df["target"] = df["target"].str.strip().map(TARGET_MAP)

    print("[encode] Dtypes after encoding:")
    print(df.dtypes)
    return df


# ---------------------------------------------------------------------------
# 4. Impute missing values
# ---------------------------------------------------------------------------

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute:
      - Numeric columns  → median  (robust to outliers / skewed distributions)
      - Categorical/int  → mode
    """
    df = df.copy()
    before = df.isnull().sum().sum()

    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if df[col].dtype in [np.float64, np.float32]:
            fill_val = df[col].median()
            strategy = "median"
        else:
            fill_val = df[col].mode()[0]
            strategy = "mode"
        df[col] = df[col].fillna(fill_val)
        print(f"  [{col}] imputed {strategy} = {fill_val:.4g}")

    after = df.isnull().sum().sum()
    print(f"[impute] Missing: {before} → {after}")
    assert after == 0, "Imputation failed – NaNs remain!"
    return df


# ---------------------------------------------------------------------------
# 5. Feature / target split + train-test split
# ---------------------------------------------------------------------------

def get_feature_matrix(
    df: pd.DataFrame,
    target_col: str = "target",
):
    """Return X (features), y (target) as numpy arrays."""
    X = df.drop(columns=[target_col]).values.astype(np.float64)
    y = df[target_col].values.astype(int)
    return X, y


def split_and_scale(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Split into train/test sets and standardise features.
    Returns X_train, X_test, y_train, y_test, scaler.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"[split] Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"[split] Class balance (train) – 0: {(y_train==0).sum()}, 1: {(y_train==1).sum()}")
    return X_train, X_test, y_train, y_test, scaler


# ---------------------------------------------------------------------------
# 6. Master pipeline
# ---------------------------------------------------------------------------

def full_pipeline(path: str = "../data/heart_disease.csv"):
    """
    Run the complete preprocessing pipeline and return:
      df_clean  – cleaned DataFrame (used for statistical analysis)
      X_train, X_test, y_train, y_test – ML-ready arrays
      scaler    – fitted StandardScaler
      feature_names – list of feature column names
    """
    df = load_data(path)
    df = standardise_columns(df)
    df = encode_categoricals(df)
    df = impute_missing(df)

    feature_names = [c for c in df.columns if c != "target"]
    X, y = get_feature_matrix(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    return df, X_train, X_test, y_train, y_test, scaler, feature_names


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df, Xtr, Xte, ytr, yte, scaler, feats = full_pipeline()
    print("\n=== Pipeline complete ===")
    print("Clean DataFrame shape:", df.shape)
    print("Features:", feats)
    print("Target distribution:\n", pd.Series(ytr).value_counts())

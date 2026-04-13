import pandas as pd
import numpy as np


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def get_target_column(df: pd.DataFrame, target_col: str = "explicit_flag") -> str:
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found")
    return target_col


def to_binary_target(series: pd.Series):
    s = series.astype(str).str.strip().str.lower()
    mapping = {"explicit": 1, "clean": -1}
    if not set(s.unique()).issubset(mapping):
        raise ValueError(f"Unexpected target labels: {sorted(set(s.unique()))}")
    return s.map(mapping).to_numpy(dtype=float), mapping


def make_numeric_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    X = df.drop(columns=[target_col]).copy()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    return X[numeric_cols].fillna(0.0)

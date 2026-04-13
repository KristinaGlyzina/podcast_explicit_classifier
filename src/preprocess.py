import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer

BASE = Path(__file__).resolve().parent
PROJ = BASE.parent

IN_TSV = PROJ / "data" / "data.tsv"
OUT_CSV = PROJ / "data" / "data.csv"

TARGET = "explicit_flag"
NUM_COLS = ["rating_value_stars_0_5", "rating_count_reviews", "title_len", "description_len"]
LOW_CARD = ["store_country", "category_primary"]
HIGH_CARD = ["publisher"]
ALLOWED_TARGETS = {"explicit", "clean"}


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, normalize: bool = True, handle_unknown: str = "min"):
        self.normalize = normalize
        self.handle_unknown = handle_unknown

    def _series(self, X):
        if isinstance(X, pd.Series):
            s = X
        elif isinstance(X, pd.DataFrame):
            s = X.iloc[:, 0]
        else:
            s = pd.Series(np.asarray(X).ravel())
        return s.astype(str)

    def fit(self, X, y=None):
        s = self._series(X)
        vc = s.value_counts(dropna=False)
        self.freq_ = (vc / len(s) if self.normalize else vc).astype(float)
        self.default_ = float(self.freq_.min() if self.handle_unknown == "min" else 0.0)
        return self

    def transform(self, X):
        s = self._series(X)
        z = s.map(self.freq_).fillna(self.default_).astype("float32").to_numpy()[:, None]
        return z


def load_raw_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="	")
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
    df = df[df[TARGET].isin(ALLOWED_TARGETS)].copy()
    df["title_len"] = df["title"].fillna("").astype(str).str.len()
    df["description_len"] = df["description_short"].fillna("").astype(str).str.len()
    return df


def main():
    df = load_raw_dataset(IN_TSV)

    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", MinMaxScaler()),
    ])
    ohe_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    freq_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("freq", FrequencyEncoder(normalize=True, handle_unknown="min")),
    ])

    ct = ColumnTransformer(
        [("num", num_pipe, NUM_COLS), ("ohe", ohe_pipe, LOW_CARD), ("freq", freq_pipe, HIGH_CARD)],
        sparse_threshold=0.0,
    )
    X = ct.fit_transform(df)

    ohe_names = list(ct.named_transformers_["ohe"].named_steps["ohe"].get_feature_names_out(LOW_CARD))
    freq_names = [f"{c}_freq" for c in HIGH_CARD]
    feature_names = NUM_COLS + ohe_names + freq_names

    X_df = pd.DataFrame(X, columns=feature_names).astype("float32")
    X_df.insert(0, TARGET, df[TARGET].values)

    if not np.isfinite(X_df.drop(columns=[TARGET]).to_numpy()).all():
        raise ValueError("NaN or Inf detected in generated features")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    X_df.to_csv(OUT_CSV, index=False, encoding="utf-8", float_format="%.6f")
    print(f"Saved: {OUT_CSV} (rows={len(X_df)}, cols={X_df.shape[1]})")


if __name__ == "__main__":
    main()

"""Day 8: reusable feature engineering and preprocessing pipeline."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TEXT_COL = "text"
NUMERIC_COLS = ["text_words", "chars", "upper_ratio", "digit_ratio",
                "exclaim_count", "url_count", "subject_words"]
CATEGORICAL_COLS = ["subject_style", "length_bucket", "has_link"]


def _subject_style(subject):
    s = str(subject).strip()
    if not s:
        return "empty"
    if not any(c.isalpha() for c in s):
        return "no_letters"
    if s.isupper():
        return "all_caps"
    if s.islower():
        return "all_lower"
    return "mixed"


def add_features(df):
    """Create numeric and categorical features from the 'subject' and 'text' columns."""
    df = df.copy()
    df["subject"] = df["subject"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["text_words"] = df["text"].str.split().str.len().fillna(0)
    df["chars"] = df["text"].str.len()
    df["upper_ratio"] = df["text"].str.count(r"[A-Z]") / df["chars"].clip(lower=1)
    df["digit_ratio"] = df["text"].str.count(r"[0-9]") / df["chars"].clip(lower=1)
    df["exclaim_count"] = df["text"].str.count("!")
    df["url_count"] = df["text"].str.count(r"\bURL\b")
    df["subject_words"] = df["subject"].str.split().str.len().fillna(0)
    df["subject_style"] = df["subject"].map(_subject_style)
    df["length_bucket"] = pd.cut(df["text_words"], bins=[-1, 19, 149, np.inf],
                                 labels=["short", "medium", "long"]).astype(str)
    df["has_link"] = np.where(df["url_count"] > 0, "yes", "no")
    return df


def build_preprocessor(max_features=20000):
    """TF-IDF for text, log + standard scaling for numbers, one-hot for categories."""
    text_tfidf = TfidfVectorizer(
        max_features=max_features, min_df=5, max_df=0.95, sublinear_tf=True,
        stop_words="english", strip_accents="unicode", dtype=np.float32,
    )
    numeric_pipe = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([
        ("text", text_tfidf, TEXT_COL),
        ("num", numeric_pipe, NUMERIC_COLS),
        ("cat", categorical, CATEGORICAL_COLS),
    ])
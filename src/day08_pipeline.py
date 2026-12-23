"""Day 8: train/validation/test split and the reusable preprocessing pipeline."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from features import CATEGORICAL_COLS, NUMERIC_COLS, add_features, build_preprocessor

IN_PATH = Path("data/processed/emails_clean.csv")
PROC = Path("data/processed")
MODELS = Path("models")
REPORTS = Path("reports")
RANDOM_STATE = 42
log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def split_summary(name, part):
    return {"split": name, "emails": len(part),
            "spam_pct": round((part["label"] == "spam").mean() * 100, 1)}


def main():
    MODELS.mkdir(exist_ok=True)
    df = pd.read_csv(IN_PATH, usecols=["source", "label", "subject", "text"])
    df = add_features(df)

    note("Day 8 report: ML workflow, feature engineering and preprocessing pipeline\n")
    note(f"Emails loaded: {len(df)}")

    # ---------- 1. Label encoding of the target ----------
    le = LabelEncoder()
    df["target"] = le.fit_transform(df["label"])
    note("\n1) Target label encoding")
    note("    " + ", ".join(f"{c} -> {i}" for i, c in enumerate(le.classes_)))

    # ---------- 2. Train / validation / test split (70 / 15 / 15) ----------
    strat = df["label"] + "_" + df["source"]
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=strat, random_state=RANDOM_STATE)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"] + "_" + temp_df["source"],
        random_state=RANDOM_STATE)
    assert set(train_df.index).isdisjoint(val_df.index)
    assert set(train_df.index).isdisjoint(test_df.index)
    assert set(val_df.index).isdisjoint(test_df.index)

    note("\n2) Stratified split (70% train, 15% validation, 15% test)")
    note("   Stratified on label + dataset, so each split has the same mix.")
    block(pd.DataFrame([split_summary("train", train_df),
                        split_summary("validation", val_df),
                        split_summary("test", test_df)]).set_index("split"))
    note("   No row appears in more than one split (checked).")

    # ---------- 3. Scaling demo: Standard vs MinMax ----------
    note("\n3) Scaling demo on the 'chars' feature (fitted on train only)")
    x_train = train_df[["chars"]].astype(float)
    std = StandardScaler().fit(x_train)
    mm = MinMaxScaler().fit(x_train)
    rows = {}
    for name, values in {"raw": x_train["chars"].to_numpy(),
                         "standard": std.transform(x_train).ravel(),
                         "minmax": mm.transform(x_train).ravel()}.items():
        rows[name] = {"mean": values.mean(), "std": values.std(),
                      "min": values.min(), "max": values.max()}
    block(pd.DataFrame(rows).T.round(3))
    note("   StandardScaler gives mean 0 and std 1; MinMaxScaler squeezes values into 0..1.")
    note("   The pipeline uses log + StandardScaler, because email lengths are heavily skewed.")

    # ---------- 4. Build, fit and reuse the pipeline ----------
    full = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000, solver="liblinear")),
    ])
    y_train = train_df["target"].to_numpy()
    y_val = val_df["target"].to_numpy()
    full.fit(train_df, y_train)          # everything is learned from TRAIN only
    prep = full.named_steps["prep"]

    X_train = prep.transform(train_df)
    X_val = prep.transform(val_df)
    X_test = prep.transform(test_df)

    n_tfidf = len(prep.named_transformers_["text"].vocabulary_)
    n_total = X_train.shape[1]
    note("\n4) Pipeline output")
    note(f"    Train matrix:      {X_train.shape[0]} x {X_train.shape[1]}")
    note(f"    Validation matrix: {X_val.shape[0]} x {X_val.shape[1]}")
    note(f"    Test matrix:       {X_test.shape[0]} x {X_test.shape[1]}")
    note(f"    Features: {n_tfidf} TF-IDF words + {len(NUMERIC_COLS)} scaled numeric "
         f"+ {n_total - n_tfidf - len(NUMERIC_COLS)} one-hot categories = {n_total}")
    if sparse.issparse(X_train):
        csr = X_train.tocsr()
        density = csr.nnz / (csr.shape[0] * csr.shape[1]) * 100
        mb = (csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes) / 1e6
        note(f"    Sparse matrix: only {density:.2f}% of cells are non-zero, about {mb:.0f} MB in memory")

    note("\n5) One-hot encoded categories")
    cats = prep.named_transformers_["cat"].categories_
    for col, values in zip(CATEGORICAL_COLS, cats):
        note(f"    {col}: {list(values)}")

    # ---------- 5. Sanity check ----------
    note("\n6) Sanity check: logistic regression on the pipeline output (validation set)")
    note("   This only proves the pipeline works end to end. Proper model comparison is Days 11-13.")
    pred = full.predict(val_df)
    report = classification_report(y_val, pred, target_names=le.classes_, digits=4)
    note("\n".join("    " + line for line in report.splitlines()))

    # ---------- 6. Save everything ----------
    joblib.dump(prep, MODELS / "preprocessor.joblib")
    joblib.dump(le, MODELS / "label_encoder.joblib")
    cols = ["source", "label", "subject", "text"]
    train_df[cols].to_csv(PROC / "train.csv", index=False)
    val_df[cols].to_csv(PROC / "val.csv", index=False)
    test_df[cols].to_csv(PROC / "test.csv", index=False)

    note("\nWhy these choices")
    note("    - The pipeline is fitted on TRAIN only, then reused on validation and test.")
    note("      Fitting on all data would leak test information into training.")
    note("    - The dataset name (source) is NOT a feature: the model would learn which")
    note("      dataset an email came from instead of what makes it spam.")
    note("    - The test set stays untouched until the final evaluation.")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "day08_pipeline.md").write_text("\n".join(log), encoding="utf-8")
    print("\nSaved models/preprocessor.joblib, models/label_encoder.joblib,")
    print("data/processed/train.csv, val.csv, test.csv and reports/day08_pipeline.md")


if __name__ == "__main__":
    main()
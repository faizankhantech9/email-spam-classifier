"""Shared helpers for Days 12-14: load the saved splits and pipeline, and score predictions."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from features import add_features

PROC = Path("data/processed")
MODELS = Path("models")
REPORTS = Path("reports")
FIG = REPORTS / "figures"


def load_data():
    """Load the train/validation splits, the fitted Day 8 pipeline and the matrices."""
    train = add_features(pd.read_csv(PROC / "train.csv"))
    val = add_features(pd.read_csv(PROC / "val.csv"))
    prep = joblib.load(MODELS / "preprocessor.joblib")
    le = joblib.load(MODELS / "label_encoder.joblib")
    n_text = len(prep.named_transformers_["text"].vocabulary_)
    names = np.array([n.split("__", 1)[1] for n in prep.get_feature_names_out()])
    return {
        "train_df": train, "val_df": val, "prep": prep, "le": le,
        "X_train": sparse.csr_matrix(prep.transform(train)),
        "X_val": sparse.csr_matrix(prep.transform(val)),
        "y_train": le.transform(train["label"]),
        "y_val": le.transform(val["label"]),
        "n_text": n_text, "names": names,
    }


def scores(y, pred, prob=None):
    """Accuracy, precision, recall, F1, ROC-AUC and false positive rate (spam = 1)."""
    y, pred = np.asarray(y), np.asarray(pred)
    out = {"accuracy": accuracy_score(y, pred),
           "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0)}
    if prob is not None:
        out["roc_auc"] = roc_auc_score(y, prob)
    ham = y == 0
    out["false_pos_rate"] = float(((pred == 1) & ham).sum() / max(int(ham.sum()), 1))
    return out
"""Day 11: logistic regression spam detector with ROC, precision-recall and threshold analysis."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from features import add_features

PROC = Path("data/processed")
MODELS = Path("models")
REPORTS = Path("reports")
FIG = REPORTS / "figures"
log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def all_metrics(y, pred, prob):
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, prob),
            "avg_precision": average_precision_score(y, prob)}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    train = add_features(pd.read_csv(PROC / "train.csv"))
    val = add_features(pd.read_csv(PROC / "val.csv"))
    prep = joblib.load(MODELS / "preprocessor.joblib")
    le = joblib.load(MODELS / "label_encoder.joblib")
    y_train, y_val = le.transform(train["label"]), le.transform(val["label"])
    X_train, X_val = prep.transform(train), prep.transform(val)
    spam_code = int(list(le.classes_).index("spam"))

    note("Day 11 report: logistic regression for spam detection")
    note(f"Train: {X_train.shape[0]} emails, validation: {X_val.shape[0]} emails, "
         f"{X_train.shape[1]} features")
    note(f"Spam share in validation: {(y_val == spam_code).mean() * 100:.1f}%")
    note("Positive class = spam. Precision = of emails marked spam, how many really are. "
         "Recall = of all spam, how many we caught.")

    z = np.array([-4, -2, 0, 2, 4])
    note("\n1) Sigmoid function turns a score z into a probability: 1 / (1 + e^-z)")
    note("    " + ", ".join(f"z={v}: {1 / (1 + np.exp(-v)):.3f}" for v in z))

    # ---------- 2. Choose C on the validation set ----------
    note("\n2) Choosing the regularization strength C (smaller C = stronger regularization)")
    models, rows = {}, []
    for C in [0.01, 0.1, 1, 10, 100]:
        m = LogisticRegression(C=C, solver="liblinear", max_iter=1000).fit(X_train, y_train)
        prob = m.predict_proba(X_val)[:, spam_code]
        met = all_metrics(y_val, (prob >= 0.5).astype(int), prob)
        met["C"] = C
        rows.append(met)
        models[C] = m
    c_table = pd.DataFrame(rows).set_index("C").round(4)
    block(c_table)
    best_C = c_table["f1"].idxmax()
    model = models[best_C]
    note(f"    Best C by validation F1: {best_C}")

    prob = model.predict_proba(X_val)[:, spam_code]
    pred = (prob >= 0.5).astype(int)

    # ---------- 3. Metrics at the default threshold ----------
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
    note(f"\n3) Final metrics on the validation set (threshold 0.5, C={best_C})")
    block(pd.Series(all_metrics(y_val, pred, prob)).round(4).to_frame("value"))
    note(f"    Confusion matrix: {tp} spam caught, {fn} spam missed, "
         f"{fp} real emails wrongly marked spam, {tn} real emails correctly kept")
    note(f"    False positive rate: {fp / (fp + tn) * 100:.2f}% of real emails were marked spam")

    # ---------- 4. Threshold analysis (precision vs recall) ----------
    note("\n4) Precision-recall tradeoff: moving the decision threshold")
    t_rows = []
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        p = (prob >= t).astype(int)
        _, fp_t, fn_t, _ = confusion_matrix(y_val, p).ravel()
        t_rows.append({"threshold": t,
                       "precision": precision_score(y_val, p, zero_division=0),
                       "recall": recall_score(y_val, p, zero_division=0),
                       "f1": f1_score(y_val, p, zero_division=0),
                       "real_marked_spam": fp_t, "spam_missed": fn_t})
    t_table = pd.DataFrame(t_rows).set_index("threshold").round(4)
    block(t_table)
    t_table.to_csv(REPORTS / "day11_threshold_table.csv")
    note("    A higher threshold means fewer real emails wrongly marked spam but more spam slips through.")
    note("    For an email app, wrongly hiding a real email is usually worse, so a threshold above 0.5 is worth considering.")

    # ---------- 5. Plots ----------
    fpr, tpr, _ = roc_curve(y_val, prob)
    prec, rec, _ = precision_recall_curve(y_val, prob)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_val, prob):.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", label="random guess")
    axes[0].set_title("ROC curve")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate (recall)")
    axes[0].legend()
    axes[1].plot(rec, prec, label=f"AP = {average_precision_score(y_val, prob):.4f}")
    axes[1].set_title("Precision-recall curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    ConfusionMatrixDisplay(confusion_matrix(y_val, pred), display_labels=le.classes_).plot(
        ax=axes[2], colorbar=False)
    axes[2].set_title("Confusion matrix (threshold 0.5)")
    plt.tight_layout()
    plt.savefig(FIG / "day11_roc_pr_confusion.png", dpi=150)
    plt.close()
    note("\n5) Saved reports/figures/day11_roc_pr_confusion.png")

    # ---------- 6. Per dataset ----------
    note("\n6) Performance per dataset (validation set)")
    s_rows = {}
    for src in sorted(val["source"].unique()):
        mask = (val["source"] == src).to_numpy()
        if len(np.unique(y_val[mask])) < 2:
            continue
        s_rows[src] = all_metrics(y_val[mask], pred[mask], prob[mask])
    block(pd.DataFrame(s_rows).T.round(4))

    # ---------- 7. What the model learned ----------
    names = prep.get_feature_names_out()
    coef = model.coef_.ravel()
    sign = 1 if spam_code == 1 else -1
    text_mask = np.array([n.startswith("text__") for n in names])
    words = pd.Series(coef[text_mask] * sign, index=[n.replace("text__", "") for n in names[text_mask]])
    note("\n7) Words that push an email toward SPAM: " + ", ".join(words.sort_values(ascending=False).index[:15]))
    note("   Words that push an email toward NOT SPAM: " + ", ".join(words.sort_values().index[:15]))

    # ---------- 8. Mistakes ----------
    wrong_spam = val[(y_val != spam_code) & (pred == spam_code)]
    missed = val[(y_val == spam_code) & (pred != spam_code)]
    note("\n8) A few mistakes (subjects only)")
    note("   Real emails marked spam: " + " | ".join(wrong_spam["subject"].fillna("").str.slice(0, 50).head(5)))
    note("   Spam that was missed:    " + " | ".join(missed["subject"].fillna("").str.slice(0, 50).head(5)))

    joblib.dump(model, MODELS / "logreg_baseline.joblib")
    note("\nThe test set was NOT used today. It stays untouched until the final evaluation.")
    note("These scores are on older datasets, so they will look high. Do not quote them as real-world accuracy.")

    (REPORTS / "day11_logistic.md").write_text("\n".join(log), encoding="utf-8")
    print("\nSaved models/logreg_baseline.joblib, reports/day11_logistic.md and day11_threshold_table.csv")


if __name__ == "__main__":
    main()
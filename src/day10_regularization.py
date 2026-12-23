"""Day 10: Linear vs Ridge vs Lasso. Predict log(1 + words) from subject words and style."""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from day09_regression import FEATURES, load_regression_data, reg_metrics

REPORTS = Path("reports")
FIG = REPORTS / "figures"
log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    Xtr_num, ytr, subj_tr, Xva_num, yva, subj_va = load_regression_data()

    tfidf = TfidfVectorizer(max_features=3000, min_df=5, sublinear_tf=True)
    scaler = StandardScaler().fit(Xtr_num)
    Xtr = sparse.hstack([tfidf.fit_transform(subj_tr),
                         sparse.csr_matrix(scaler.transform(Xtr_num))]).tocsr()
    Xva = sparse.hstack([tfidf.transform(subj_va),
                         sparse.csr_matrix(scaler.transform(Xva_num))]).tocsr()
    names = np.array(list(tfidf.get_feature_names_out()) + FEATURES)

    note("Day 10 report: regularization and generalization")
    note(f"Features: {Xtr.shape[1]} ({len(names) - len(FEATURES)} subject words + {len(FEATURES)} style features)")
    note(f"Train rows: {Xtr.shape[0]}, validation rows: {Xva.shape[0]}\n")

    results, fitted = [], {}

    def evaluate(family, alpha, model):
        start = time.time()
        model.fit(Xtr, ytr)
        m_tr = reg_metrics(ytr, model.predict(Xtr))
        m_va = reg_metrics(yva, model.predict(Xva))
        row = {"model": family, "alpha": alpha, "train_R2": m_tr["R2"], "val_R2": m_va["R2"],
               "val_RMSE": m_va["RMSE"], "gap": m_tr["R2"] - m_va["R2"],
               "nonzero_coefs": int(np.count_nonzero(model.coef_))}
        results.append(row)
        fitted[(family, alpha)] = model
        note(f"    {family:<7} alpha={str(alpha):<7} train R2={row['train_R2']:.3f}  "
             f"val R2={row['val_R2']:.3f}  nonzero={row['nonzero_coefs']}  ({time.time() - start:.1f}s)")

    note("Fitting models and logging validation scores:")
    evaluate("Linear", 0, LinearRegression())
    for a in [0.01, 0.1, 1, 10, 100, 1000]:
        evaluate("Ridge", a, Ridge(alpha=a))
    for a in [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]:
        evaluate("Lasso", a, Lasso(alpha=a, max_iter=3000, tol=1e-3))

    table = pd.DataFrame(results).round(4)
    table.to_csv(REPORTS / "day10_alpha_scores.csv", index=False)
    note("\nFull comparison table")
    block(table.set_index(["model", "alpha"]))

    note("\nBest model per family (by validation R2)")
    best = table.loc[table.groupby("model")["val_R2"].idxmax()].set_index("model")
    block(best[["alpha", "train_R2", "val_R2", "val_RMSE", "gap", "nonzero_coefs"]])

    lin = table[table["model"] == "Linear"].iloc[0]
    note("\nWhat to look for")
    note(f"    - Plain linear regression: train R2 {lin['train_R2']:.3f} vs validation R2 {lin['val_R2']:.3f}. "
         "A big gap means it memorizes noise in the 3,000 word features (overfitting, high variance).")
    note("    - Ridge (L2) shrinks all coefficients; the gap closes as alpha grows, but too much alpha "
         "pushes both scores down (underfitting, high bias).")
    note("    - Lasso (L1) shrinks some coefficients to exactly 0, so it also selects features. "
         "See the nonzero_coefs column fall as alpha rises.")
    note("    - The best alpha is the one with the highest VALIDATION score, not the highest train score.")

    ridge = table[table["model"] == "Ridge"]
    lasso = table[table["model"] == "Lasso"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(ridge["alpha"], ridge["val_R2"], marker="o", label="Ridge validation R2")
    axes[0].plot(ridge["alpha"], ridge["train_R2"], marker="o", linestyle="--", label="Ridge train R2")
    axes[0].plot(lasso["alpha"], lasso["val_R2"], marker="s", label="Lasso validation R2")
    axes[0].plot(lasso["alpha"], lasso["train_R2"], marker="s", linestyle="--", label="Lasso train R2")
    axes[0].axhline(lin["val_R2"], color="gray", linestyle=":", label="Linear validation R2")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("alpha (log scale)")
    axes[0].set_ylabel("R2")
    axes[0].set_title("Effect of regularization strength")
    axes[0].legend(fontsize=8)
    axes[1].plot(lasso["alpha"], lasso["nonzero_coefs"], marker="o", color="tab:purple")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("alpha (log scale)")
    axes[1].set_ylabel("Number of non-zero coefficients")
    axes[1].set_title("Lasso feature selection")
    plt.tight_layout()
    plt.savefig(FIG / "day10_alpha_curves.png", dpi=150)
    plt.close()

    # ---------- Which subject words matter most (best Lasso) ----------
    best_alpha = best.loc["Lasso", "alpha"]
    lasso_best = fitted[("Lasso", best_alpha)]
    coef = pd.Series(lasso_best.coef_, index=names)
    coef = coef[coef != 0].sort_values()
    note(f"\nBest Lasso (alpha={best_alpha}) keeps {len(coef)} features.")
    note("    Features linked to SHORTER emails: " + ", ".join(coef.index[:10]))
    note("    Features linked to LONGER emails:  " + ", ".join(coef.index[::-1][:10]))

    (REPORTS / "day10_regularization.md").write_text("\n".join(log), encoding="utf-8")
    print("\nSaved reports/day10_regularization.md, day10_alpha_scores.csv and day10_alpha_curves.png")


if __name__ == "__main__":
    main()
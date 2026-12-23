"""Day 9: linear and polynomial regression. Task: predict log(1 + words) of an email body."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

PROC = Path("data/processed")
REPORTS = Path("reports")
FIG = REPORTS / "figures"
FEATURES = ["subject_words", "subject_chars", "subject_upper_ratio",
            "subject_digit_ratio", "subject_exclaim", "subject_question", "is_spam"]
log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def _make(df):
    subj = df["subject"].fillna("").astype(str)
    text = df["text"].fillna("").astype(str)
    chars = subj.str.len().clip(lower=1)
    X = pd.DataFrame({
        "subject_words": subj.str.split().str.len().fillna(0),
        "subject_chars": subj.str.len(),
        "subject_upper_ratio": subj.str.count(r"[A-Z]") / chars,
        "subject_digit_ratio": subj.str.count(r"[0-9]") / chars,
        "subject_exclaim": subj.str.count("!"),
        "subject_question": subj.str.count(r"\?"),
        "is_spam": (df["label"] == "spam").astype(int),
    }, index=df.index)
    y = np.log1p(text.str.split().str.len().fillna(0))
    return X, y, subj


def load_regression_data(max_train=20000, seed=42):
    cols = ["label", "subject", "text"]
    train = pd.read_csv(PROC / "train.csv", usecols=cols)
    val = pd.read_csv(PROC / "val.csv", usecols=cols)
    if len(train) > max_train:
        train = train.sample(max_train, random_state=seed)
    Xtr, ytr, subj_tr = _make(train)
    Xva, yva, subj_va = _make(val)
    return Xtr, ytr, subj_tr, Xva, yva, subj_va


def reg_metrics(y, pred):
    mse = mean_squared_error(y, pred)
    return {"MAE": mean_absolute_error(y, pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y, pred)}


def gradient_descent(X, y, lr=0.1, epochs=300):
    """Linear regression learned step by step by minimizing the MSE cost."""
    n, d = X.shape
    w, b, history = np.zeros(d), 0.0, []
    for _ in range(epochs):
        err = X @ w + b - y
        history.append(float((err ** 2).mean()))
        w -= lr * (2 / n) * (X.T @ err)
        b -= lr * (2 / n) * err.sum()
    return w, b, history


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, _, Xva, yva, _ = load_regression_data()
    note("Day 9 report: linear and polynomial regression")
    note(f"Target: log(1 + words in email body). Train rows: {len(Xtr)}, validation rows: {len(Xva)}")
    note("Features come from the subject line plus the spam label. Expect a modest R2:")
    note("a subject line only partly tells you how long the email is.")

    # ---------- 1. Simple linear regression (one feature) ----------
    best = Xtr.corrwith(ytr).abs().idxmax()
    simple = LinearRegression().fit(Xtr[[best]], ytr)
    pred = simple.predict(Xva[[best]])
    note(f"\n1) Simple linear regression using the single best feature: {best}")
    note(f"    equation: y = {simple.intercept_:.3f} + {simple.coef_[0]:.3f} * {best}")
    note(f"    validation R2 = {r2_score(yva, pred):.3f}")

    # ---------- 2. Multiple linear regression ----------
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s = scaler.transform(Xtr), scaler.transform(Xva)
    multi = LinearRegression().fit(Xtr_s, ytr)
    p_tr, p_va = multi.predict(Xtr_s), multi.predict(Xva_s)
    table = pd.DataFrame({"train": reg_metrics(ytr, p_tr), "validation": reg_metrics(yva, p_va)}).round(4)
    note("\n2) Multiple linear regression (all 7 features, standardized)")
    block(table)
    coefs = pd.Series(multi.coef_, index=FEATURES).sort_values(key=abs, ascending=False).round(3)
    note("    Standardized coefficients (bigger absolute value = stronger effect):")
    block(coefs.to_frame("coef"))
    note(f"    MAE in log units is {table.loc['MAE', 'validation']:.2f}, so a typical prediction is off "
         f"by a factor of about {np.exp(table.loc['MAE', 'validation']):.1f}x in words.")

    # ---------- 3. Cost function and gradient descent from scratch ----------
    w, b, history = gradient_descent(Xtr_s, ytr.to_numpy())
    diff = float(np.max(np.abs(w - multi.coef_)))
    note("\n3) Gradient descent from scratch (cost function = MSE)")
    note(f"    cost at step 1: {history[0]:.4f}, after {len(history)} steps: {history[-1]:.4f}")
    note(f"    largest difference from scikit-learn coefficients: {diff:.5f} (close to 0 means it matches)")

    plt.figure(figsize=(6, 4))
    plt.plot(history)
    plt.title("Gradient descent: cost (MSE) per step")
    plt.xlabel("Step")
    plt.ylabel("MSE cost")
    plt.tight_layout()
    plt.savefig(FIG / "day09_gradient_descent.png", dpi=150)
    plt.close()

    # ---------- 4. Polynomial regression ----------
    note("\n4) Polynomial regression: R2 by degree")
    rows = []
    for degree in [1, 2, 3, 4]:
        model = make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False),
                              LinearRegression())
        model.fit(Xtr, ytr)
        rows.append({"degree": degree,
                     "features": model.named_steps["polynomialfeatures"].n_output_features_,
                     "train_R2": r2_score(ytr, model.predict(Xtr)),
                     "val_R2": r2_score(yva, model.predict(Xva)),
                     "val_RMSE": reg_metrics(yva, model.predict(Xva))["RMSE"]})
    poly = pd.DataFrame(rows).set_index("degree").round(4)
    block(poly)
    best_degree = int(poly["val_R2"].idxmax())
    note(f"    Best validation R2 at degree {best_degree}. If train R2 keeps rising while "
         "validation R2 stalls or drops, the model is overfitting (more on Day 10).")
    poly.to_csv(REPORTS / "day09_polynomial.csv")

    plt.figure(figsize=(6, 4))
    plt.plot(poly.index, poly["train_R2"], marker="o", label="train")
    plt.plot(poly.index, poly["val_R2"], marker="o", label="validation")
    plt.title("Polynomial degree vs R2")
    plt.xlabel("Degree")
    plt.ylabel("R2")
    plt.xticks(poly.index)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "day09_polynomial_r2.png", dpi=150)
    plt.close()

    # ---------- 5. Residual analysis ----------
    resid = yva.to_numpy() - p_va
    within = float((np.abs(resid) < 0.5).mean() * 100)
    note("\n5) Residual analysis (validation set, multiple linear regression)")
    note(f"    mean residual: {resid.mean():.3f} (should be near 0)")
    note(f"    residual std: {resid.std():.3f}")
    note(f"    {within:.1f}% of predictions are within 0.5 log units of the truth")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(p_va, yva, s=4, alpha=0.3)
    lims = [min(p_va.min(), yva.min()), max(p_va.max(), yva.max())]
    axes[0].plot(lims, lims, "r--")
    axes[0].set_title("Actual vs predicted")
    axes[0].set_xlabel("Predicted log(1 + words)")
    axes[0].set_ylabel("Actual log(1 + words)")
    axes[1].scatter(p_va, resid, s=4, alpha=0.3)
    axes[1].axhline(0, color="r", linestyle="--")
    axes[1].set_title("Residuals vs predicted")
    axes[1].set_xlabel("Predicted log(1 + words)")
    axes[1].set_ylabel("Residual")
    axes[2].hist(resid, bins=50)
    axes[2].set_title("Residual distribution")
    axes[2].set_xlabel("Residual")
    plt.tight_layout()
    plt.savefig(FIG / "day09_residuals.png", dpi=150)
    plt.close()

    note("\nHow to read the residual plots")
    note("    - Points hugging the red line in the first plot mean good predictions.")
    note("    - A shapeless cloud around 0 in the second plot is what we want; a curve or")
    note("      funnel shape means the model is missing a pattern or the error changes with size.")
    note("    - A bell-shaped histogram centred on 0 means the errors are roughly unbiased.")

    (REPORTS / "day09_regression.md").write_text("\n".join(log), encoding="utf-8")
    print("\nSaved reports/day09_regression.md, day09_polynomial.csv and 3 charts in reports/figures/")


if __name__ == "__main__":
    main()
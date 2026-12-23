"""Day 15: Bagging and Random Forest for spam detection."""
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from model_utils import FIG, MODELS, REPORTS, load_data, scores

log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = load_data()
    X_tr, X_va = d["X_train"], d["X_val"]
    y_tr, y_va, names = d["y_train"], d["y_val"], d["names"]
    n = X_tr.shape[0]

    note("Day 15 report: bagging and Random Forest")
    note(f"Train: {n} emails, validation: {X_va.shape[0]} emails, {X_tr.shape[1]} features")

    # ---------- 1. Bootstrap sampling ----------
    rng = np.random.default_rng(42)
    fracs = [len(np.unique(rng.integers(0, n, n))) / n for _ in range(20)]
    note("\n1) Bootstrap sampling (the 'bootstrap' in bootstrap aggregating)")
    note(f"   Drawing {n} emails WITH replacement keeps on average {np.mean(fracs) * 100:.1f}% "
         "unique emails (theory: 63.2%).")
    note(f"   The other {100 - np.mean(fracs) * 100:.1f}% are 'out of bag' for that tree, so each tree "
         "can be tested on emails it never saw.")
    note("   Random Forest = many deep trees, each trained on a bootstrap sample and a random subset "
         "of features at every split. The trees vote, which cancels out their individual mistakes.")

    # ---------- 2. Forest size and out-of-bag error ----------
    note("\n2) Random Forest: more trees (OOB error needs no separate test set)")
    rf = RandomForestClassifier(n_estimators=50, max_features="sqrt", oob_score=True,
                                warm_start=True, n_jobs=-1, random_state=42)
    rows, total_fit = [], 0.0
    for n_trees in [50, 100, 150, 200]:
        rf.set_params(n_estimators=n_trees)
        start = time.perf_counter()
        rf.fit(X_tr, y_tr)
        total_fit += time.perf_counter() - start
        val_err = 1 - accuracy_score(y_va, rf.predict(X_va))
        rows.append({"trees": n_trees, "oob_error": 1 - rf.oob_score_, "val_error": val_err})
        note(f"   {n_trees:>3} trees: OOB error {rows[-1]['oob_error']:.4f}, "
             f"validation error {val_err:.4f}  (total fit time {total_fit:.0f}s)")
    curve = pd.DataFrame(rows).set_index("trees").round(4)
    note("   OOB error and validation error should be close, so OOB is a free estimate of generalization.")

    # ---------- 3. Final metrics ----------
    start = time.perf_counter()
    prob = rf.predict_proba(X_va)[:, 1]
    pred_s = time.perf_counter() - start
    pred = (prob >= 0.5).astype(int)
    final = scores(y_va, pred, prob)
    tn, fp, fn, tp = confusion_matrix(y_va, pred).ravel()
    note("\n3) Random Forest (200 trees) on the validation set")
    block(pd.Series(final).round(4).to_frame("value"))
    note(f"   {tp} spam caught, {fn} missed, {fp} real emails wrongly marked spam, {tn} kept")

    # ---------- 4. Feature importance ----------
    imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
    note("\n4) Top 10 most important features (mean decrease in impurity)")
    block(imp.head(10).round(4).to_frame("importance"))
    note(f"   The top 10 features carry {imp.head(10).sum() * 100:.1f}% of the importance, "
         f"the top 100 carry {imp.head(100).sum() * 100:.1f}%.")
    note("   Check this list for dataset words (names, years, enron-specific terms): they are shortcuts, not spam signals.")
    note("   Impurity importance favors features with many distinct values, so read it as a guide, not a proof.")

    # ---------- 5. Comparison ----------
    results = [{"model": "Random Forest (200 trees)", **final, "fit_s": total_fit, "predict_s": pred_s}]
    lr = joblib.load(MODELS / "logreg_baseline.joblib")
    lr_prob = lr.predict_proba(X_va)[:, 1]
    results.append({"model": "LogisticRegression C=100 (Day 11)",
                    **scores(y_va, (lr_prob >= 0.5).astype(int), lr_prob)})
    path = REPORTS / "day13_model_comparison.csv"
    if path.exists():
        prev = pd.read_csv(path)
        results += prev[prev["model"].str.startswith("Decision tree")].to_dict("records")
    table = pd.DataFrame(results).set_index("model").sort_values("f1", ascending=False)
    note("\n5) Single tree vs forest vs logistic regression (validation set)")
    block(table.round(4))
    table.round(4).to_csv(REPORTS / "day15_model_comparison.csv")
    note("   Averaging many different trees reduces variance, so the forest should beat the single tree clearly.")

    # ---------- 6. Plots ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(curve.index, curve["oob_error"], marker="o", label="OOB error")
    axes[0].plot(curve.index, curve["val_error"], marker="s", label="Validation error")
    axes[0].set_xlabel("Number of trees")
    axes[0].set_ylabel("Error rate")
    axes[0].set_title("Random Forest: error vs number of trees")
    axes[0].legend()
    top = imp.head(10)[::-1]
    axes[1].barh(top.index, top.values, color="tab:green")
    axes[1].set_xlabel("Importance")
    axes[1].set_title("Top 10 most important features")
    plt.tight_layout()
    plt.savefig(FIG / "day15_rf.png", dpi=150)
    plt.close()
    note("\nSaved reports/figures/day15_rf.png. The forest is not saved to disk because it would be too large for GitHub.")
    note("The test set was NOT used today.")

    (REPORTS / "day15_random_forest.md").write_text("\n".join(log), encoding="utf-8")
    print("Saved reports/day15_random_forest.md and day15_model_comparison.csv")


if __name__ == "__main__":
    main()
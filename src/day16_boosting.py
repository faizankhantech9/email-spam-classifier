"""Day 16: boosting for spam detection: AdaBoost, Gradient Boosting, XGBoost and LightGBM."""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from model_utils import FIG, REPORTS, load_data, scores

try:
    import xgboost as xgb
except Exception:
    xgb = None
try:
    import lightgbm as lgb
except Exception:
    lgb = None

log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def run(name, model, Xa, ya, Xb, yb, **fit_kwargs):
    start = time.perf_counter()
    model.fit(Xa, ya, **fit_kwargs)
    fit_s = time.perf_counter() - start
    start = time.perf_counter()
    prob = model.predict_proba(Xb)[:, 1]
    pred_s = time.perf_counter() - start
    note(f"   {name}: fitted in {fit_s:.0f}s")
    return {"model": name, **scores(yb, (prob >= 0.5).astype(int), prob),
            "fit_s": fit_s, "predict_s": pred_s}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = load_data()
    X_tr, X_va = d["X_train"], d["X_val"]
    y_tr, y_va, n_text, names = d["y_train"], d["y_val"], d["n_text"], d["names"]

    note("Day 16 report: boosting algorithms")
    note(f"Train: {X_tr.shape[0]} emails, validation: {X_va.shape[0]} emails, {X_tr.shape[1]} features")
    note("Boosting builds trees one after another, and each new tree focuses on the emails the earlier trees got wrong.")
    note(f"XGBoost available: {xgb is not None} | LightGBM available: {lgb is not None}")

    results, curves, importances = [], {}, {}

    # ---------- 1. AdaBoost ----------
    note("\n1) AdaBoost: 100 decision stumps (one split each)")
    ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                             n_estimators=100, learning_rate=0.5, random_state=42)
    results.append(run("AdaBoost (100 stumps)", ada, X_tr, y_tr, X_va, y_va))
    stage_acc = [accuracy_score(y_va, p) for p in ada.staged_predict(X_va)]
    note(f"   Validation accuracy after 1 / 10 / 50 / 100 stumps: "
         f"{stage_acc[0]:.3f} / {stage_acc[9]:.3f} / {stage_acc[49]:.3f} / {stage_acc[-1]:.3f}")
    stump_words = [str(names[e.tree_.feature[0]]) for e in ada.estimators_[:10]]
    note("   Features used by the first 10 stumps: " + ", ".join(stump_words))
    note("   Each stump is weighted by its accuracy, and misclassified emails get more weight for the next stump.")

    # ---------- 2. Gradient Boosting (sklearn) ----------
    note("\n2) Gradient Boosting (scikit-learn) on the 1,500 best word features (chi-squared)")
    sel = SelectKBest(chi2, k=1500).fit(X_tr[:, :n_text], y_tr)
    Xtr_sel = sel.transform(X_tr[:, :n_text])
    Xva_sel = sel.transform(X_va[:, :n_text])
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                    subsample=0.5, random_state=42)
    results.append(run("GradientBoosting (100 trees, 1500 words)", gb, Xtr_sel, y_tr, Xva_sel, y_va))
    note("   Each new tree fits the remaining errors (gradient) of the model so far.")

    # ---------- 3. XGBoost ----------
    if xgb is not None:
        note("\n3) XGBoost with early stopping on validation log loss")
        xg = xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=6, subsample=0.8,
                               colsample_bytree=0.3, tree_method="hist", n_jobs=-1,
                               eval_metric="logloss", early_stopping_rounds=30, random_state=42)
        results.append(run("XGBoost", xg, X_tr, y_tr, X_va, y_va,
                           eval_set=[(X_va, y_va)], verbose=False))
        note(f"   Best number of rounds: {xg.best_iteration + 1} of 400 allowed")
        curves["XGBoost"] = xg.evals_result()["validation_0"]["logloss"]
        importances["XGBoost"] = pd.Series(xg.feature_importances_, index=names)
    else:
        note("\n3) XGBoost is not installed (pip install xgboost), skipped.")

    # ---------- 4. LightGBM ----------
    if lgb is not None:
        note("\n4) LightGBM with early stopping on validation log loss")
        lg = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.1, num_leaves=31, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.3, n_jobs=-1, random_state=42,
                                importance_type="gain", verbose=-1)
        results.append(run("LightGBM", lg, X_tr, y_tr, X_va, y_va, eval_set=[(X_va, y_va)],
                           callbacks=[lgb.early_stopping(30, verbose=False)]))
        note(f"   Best number of rounds: {lg.best_iteration_} of 400 allowed")
        curves["LightGBM"] = lg.evals_result_["valid_0"]["binary_logloss"]
        importances["LightGBM"] = pd.Series(lg.feature_importances_, index=names)
    else:
        note("\n4) LightGBM is not installed (pip install lightgbm), skipped.")

    # ---------- 5. Comparison with earlier models ----------
    table = pd.DataFrame(results).set_index("model").sort_values("f1", ascending=False)
    table.round(4).to_csv(REPORTS / "day16_model_comparison.csv")
    note("\n5) Boosting models on the validation set")
    block(table.round(4))

    parts = [pd.read_csv(REPORTS / f) for f in
             ["day12_model_comparison.csv", "day13_model_comparison.csv", "day15_model_comparison.csv"]
             if (REPORTS / f).exists()]
    board = (pd.concat(parts + [table.reset_index()])
             .drop_duplicates("model", keep="last").set_index("model")
             .sort_values("f1", ascending=False))
    board.round(4).to_csv(REPORTS / "day16_all_models.csv")
    note("\n6) Leaderboard of every model so far (validation set, sorted by F1)")
    block(board[["accuracy", "precision", "recall", "f1", "roc_auc", "false_pos_rate", "fit_s", "predict_s"]].round(4))
    note("   Compare Random Forest with the boosting models above: boosting usually wins on accuracy,")
    note("   but the simple linear models may still be hard to beat on sparse text.")

    # ---------- 6. Top features ----------
    for name, imp in importances.items():
        top = imp.sort_values(ascending=False).head(10)
        note(f"\n7) {name} top 10 features: " + ", ".join(top.index))

    # ---------- 7. Plots ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(range(1, len(stage_acc) + 1), stage_acc)
    axes[0].set_xlabel("Number of stumps")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("AdaBoost: sequential error correction")
    for name, curve in curves.items():
        axes[1].plot(range(1, len(curve) + 1), curve, label=name)
    axes[1].set_xlabel("Boosting round")
    axes[1].set_ylabel("Validation log loss")
    axes[1].set_title("XGBoost and LightGBM learning curves")
    if curves:
        axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIG / "day16_boosting.png", dpi=150)
    plt.close()

    if importances:
        fig, axes = plt.subplots(1, len(importances), figsize=(7 * len(importances), 5), squeeze=False)
        for ax, (name, imp) in zip(axes[0], importances.items()):
            top = imp.sort_values(ascending=False).head(10)[::-1]
            ax.barh(top.index, top.values, color="tab:orange")
            ax.set_title(f"{name}: top 10 features")
        plt.tight_layout()
        plt.savefig(FIG / "day16_importances.png", dpi=150)
        plt.close()
    note("\nSaved reports/figures/day16_boosting.png and day16_importances.png")
    note("The test set was NOT used today.")

    (REPORTS / "day16_boosting.md").write_text("\n".join(log), encoding="utf-8")
    print("Saved reports/day16_boosting.md, day16_model_comparison.csv and day16_all_models.csv")


if __name__ == "__main__":
    main()
"""Day 17: cross-validation, tuning, class imbalance and a dataset-shortcut experiment."""
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score, train_test_split)
from sklearn.utils import resample

from model_utils import MODELS, REPORTS, load_data, scores

warnings.filterwarnings("ignore")
try:
    import xgboost as xgb
except Exception:
    xgb = None
try:
    import lightgbm as lgb
except Exception:
    lgb = None
try:
    from imblearn.over_sampling import SMOTE
except Exception:
    SMOTE = None

log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def main():
    d = load_data()
    X_tr, X_va = d["X_train"], d["X_val"]
    y_tr, y_va, n_text = d["y_train"], d["y_val"], d["n_text"]
    src_tr = d["train_df"]["source"].to_numpy()
    src_va = d["val_df"]["source"].to_numpy()

    note("Day 17 report: cross-validation, tuning, class imbalance and dataset shortcuts")
    note(f"Train: {X_tr.shape[0]} emails, validation: {X_va.shape[0]} emails")

    # ---------- 1. Cross-validation strategies ----------
    note("\n1) Cross-validation: KFold vs StratifiedKFold vs grouping by dataset (logistic regression, F1)")
    lr = LogisticRegression(C=10, solver="liblinear")
    rows = []
    for name, cv in [("KFold (5, shuffled)", KFold(5, shuffle=True, random_state=42)),
                     ("StratifiedKFold (5)", StratifiedKFold(5, shuffle=True, random_state=42))]:
        s = cross_val_score(lr, X_tr, y_tr, cv=cv, scoring="f1")
        spam_pct = [y_tr[te].mean() * 100 for _, te in cv.split(X_tr, y_tr)]
        rows.append({"strategy": name, "mean_f1": s.mean(), "std": s.std(),
                     "spam_pct_min": min(spam_pct), "spam_pct_max": max(spam_pct)})
    for tr_idx, te_idx in GroupKFold(n_splits=2).split(X_tr, y_tr, src_tr):
        held = np.unique(src_tr[te_idx])[0]
        m = LogisticRegression(C=10, solver="liblinear").fit(X_tr[tr_idx], y_tr[tr_idx])
        sc = scores(y_tr[te_idx], m.predict(X_tr[te_idx]))
        rows.append({"strategy": f"GroupKFold, held-out dataset: {held}", "mean_f1": sc["f1"],
                     "std": np.nan, "spam_pct_min": y_tr[te_idx].mean() * 100,
                     "spam_pct_max": y_tr[te_idx].mean() * 100})
    cv_table = pd.DataFrame(rows).set_index("strategy").round(4)
    block(cv_table)
    cv_table.to_csv(REPORTS / "day17_cv_strategies.csv")
    note("   Stratified folds keep the spam share equal in every fold, which matters most for imbalanced data.")
    note("   Grouped folds test on a dataset the model never trained on: a much harsher and more honest check.")

    # ---------- 2. GridSearchCV ----------
    note("\n2) GridSearchCV on logistic regression (12 combinations x 3 folds)")
    grid = GridSearchCV(LogisticRegression(solver="liblinear", max_iter=2000),
                                                {"C": [0.3, 1, 3, 10, 30, 100], "class_weight": [None, "balanced"]},
                        cv=StratifiedKFold(3, shuffle=True, random_state=42), scoring="f1", n_jobs=2)
    grid.fit(X_tr, y_tr)
    res = pd.DataFrame(grid.cv_results_)
    top = res.sort_values("mean_test_score", ascending=False).head(5)[["params", "mean_test_score", "std_test_score"]].copy()
    top["params"] = top["params"].astype(str)
    block(top.round(4).set_index("params"))
    best_lr = grid.best_estimator_
    lr_prob = best_lr.predict_proba(X_va)[:, 1]
    note(f"   Best: {grid.best_params_}, CV F1 {grid.best_score_:.4f}, "
         f"validation F1 {scores(y_va, (lr_prob >= 0.5).astype(int), lr_prob)['f1']:.4f}")

    # ---------- 3. RandomizedSearchCV on the best ensemble ----------
    kind = None
    if lgb is not None:
        kind = "LightGBM"
        default = lgb.LGBMClassifier(n_estimators=100, n_jobs=-1, random_state=42, verbose=-1)
        base = lgb.LGBMClassifier(n_jobs=-1, random_state=42, verbose=-1, subsample_freq=1)
        space = {"n_estimators": [100, 200, 300], "learning_rate": loguniform(0.03, 0.3),
                 "num_leaves": [15, 31, 63], "min_child_samples": [10, 20, 50],
                 "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.2, 0.3, 0.5],
                 "reg_lambda": [0, 1, 5]}
    elif xgb is not None:
        kind = "XGBoost"
        default = xgb.XGBClassifier(n_estimators=100, tree_method="hist", n_jobs=-1, random_state=42,
                                    eval_metric="logloss")
        base = xgb.XGBClassifier(tree_method="hist", n_jobs=-1, random_state=42, eval_metric="logloss")
        space = {"n_estimators": [100, 200, 300], "learning_rate": loguniform(0.03, 0.3),
                 "max_depth": [3, 5, 7], "min_child_weight": [1, 3, 5],
                 "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.2, 0.3, 0.5],
                 "reg_lambda": [0, 1, 5]}

    tuned = None
    if kind:
        note(f"\n3) RandomizedSearchCV on {kind}: 10 random settings x 3 folds on a 12,000-email sample")
        idx_sub, _ = train_test_split(np.arange(len(y_tr)), train_size=12000, stratify=y_tr, random_state=42)
        search = RandomizedSearchCV(base, space, n_iter=10, cv=StratifiedKFold(3, shuffle=True, random_state=42),
                                    scoring="f1", random_state=42, n_jobs=1, refit=False)
        start = time.perf_counter()
        search.fit(X_tr[idx_sub], y_tr[idx_sub])
        note(f"   Search took {time.perf_counter() - start:.0f}s")
        sres = pd.DataFrame(search.cv_results_).sort_values("mean_test_score", ascending=False)
        show = sres.head(5)[["params", "mean_test_score", "std_test_score"]].copy()
        show["params"] = show["params"].astype(str)
        block(show.round(4).set_index("params"))
        note(f"   Best settings: {search.best_params_} (CV F1 {search.best_score_:.4f})")

        pre_row, post_row = {}, {}
        for label, model, store in [("Default settings", default, pre_row),
                                    ("Tuned settings", clone(base).set_params(**search.best_params_), post_row)]:
            start = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - start
            prob = model.predict_proba(X_va)[:, 1]
            store.update({"model": f"{kind} - {label}", **scores(y_va, (prob >= 0.5).astype(int), prob),
                          "fit_s": fit_s})
            store["prob"] = prob
            if label == "Tuned settings":
                tuned = model
        gains = pd.DataFrame([{k: v for k, v in r.items() if k != "prob"} for r in (pre_row, post_row)]).set_index("model")
        note(f"\n   Pre- vs post-tuning ({kind}, validation set, full training data)")
        block(gains.round(4))
        gains.round(4).to_csv(REPORTS / "day17_tuning_gains.csv")
        note(f"   F1 gain from tuning: {post_row['f1'] - pre_row['f1']:+.4f}, "
             f"false positive rate change: {post_row['false_pos_rate'] - pre_row['false_pos_rate']:+.4f}")
        note("   Tuning used cross-validation on training data only; the validation set only compares before and after.")
        joblib.dump(tuned, MODELS / "tuned_boosting.joblib", compress=3)

        note("\n   Threshold table for the tuned model (validation set)")
        t_rows = []
        for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            sc = scores(y_va, (post_row["prob"] >= t).astype(int))
            sc["threshold"] = t
            t_rows.append(sc)
        t_table = pd.DataFrame(t_rows).set_index("threshold").round(4)
        block(t_table)
        t_table.to_csv(REPORTS / "day17_threshold_table.csv")
    else:
        note("\n3) Neither LightGBM nor XGBoost is installed, so the ensemble tuning was skipped.")

    # ---------- 4. Class imbalance ----------
    note("\n4) Class imbalance: keeping only 10% of the spam in train and validation (about 5% spam)")
    rng = np.random.default_rng(42)

    def make_imbalanced(X, y):
        ham = np.where(y == 0)[0]
        spam = np.where(y == 1)[0]
        keep = np.concatenate([ham, rng.choice(spam, size=int(len(spam) * 0.1), replace=False)])
        rng.shuffle(keep)
        return X[keep], y[keep]

    X_imb, y_imb = make_imbalanced(X_tr, y_tr)
    Xvi, yvi = make_imbalanced(X_va, y_va)
    note(f"   Train: {len(y_imb)} emails, {y_imb.mean() * 100:.1f}% spam | "
         f"Validation: {len(yvi)} emails, {yvi.mean() * 100:.1f}% spam")
    note(f"   A model that calls every email 'not spam' would already be {(1 - yvi.mean()) * 100:.1f}% accurate, "
         "so accuracy is misleading here. Watch recall and F1.")

    def eval_imb(name, model, Xa, ya):
        model.fit(Xa, ya)
        prob = model.predict_proba(Xvi)[:, 1]
        return {"method": name, **scores(yvi, (prob >= 0.5).astype(int)),
                "avg_precision": average_precision_score(yvi, prob)}

    imb_rows = [eval_imb("Plain logistic regression", LogisticRegression(C=10, solver="liblinear"), X_imb, y_imb),
                eval_imb("class_weight=balanced", LogisticRegression(C=10, solver="liblinear", class_weight="balanced"),
                         X_imb, y_imb)]
    n_ham = int((y_imb == 0).sum())
    X_up = resample(X_imb[y_imb == 1], replace=True, n_samples=n_ham, random_state=42)
    imb_rows.append(eval_imb("Random oversampling of spam", LogisticRegression(C=10, solver="liblinear"),
                             sparse.vstack([X_imb[y_imb == 0], X_up]).tocsr(),
                             np.concatenate([np.zeros(n_ham, dtype=int), np.ones(n_ham, dtype=int)])))
    if SMOTE is not None:
        Xs, ys = SMOTE(random_state=42).fit_resample(X_imb, y_imb)
        imb_rows.append(eval_imb("SMOTE (synthetic spam)", LogisticRegression(C=10, solver="liblinear"), Xs, ys))
    else:
        note("   imbalanced-learn is not installed (pip install imbalanced-learn), so SMOTE was skipped.")
    imb_table = pd.DataFrame(imb_rows).set_index("method").round(4)
    block(imb_table)
    imb_table.to_csv(REPORTS / "day17_imbalance.csv")
    note("   Resampling is applied to the TRAINING data only; the validation set keeps its natural imbalance.")

    # ---------- 5. Dataset-shortcut experiment ----------
    note("\n5) Experiment: remove dataset-specific words and retest across datasets")
    words = d["names"][:n_text]
    Xtr_text = X_tr[:, :n_text].tocsr()
    Xva_text = X_va[:, :n_text].tocsr()
    src_model = LogisticRegression(C=1, solver="liblinear").fit(Xtr_text, (src_tr == "enron_spam").astype(int))
    order = np.argsort(src_model.coef_.ravel())
    masked = np.zeros(n_text, dtype=bool)
    masked[order[:300]] = True
    masked[order[-300:]] = True
    masked |= np.array([str(w).isdigit() for w in words])
    keep_idx = np.flatnonzero(~masked)
    note(f"   A classifier that guesses the DATASET picked the 600 most dataset-revealing words; "
         f"with numeric tokens like years, {masked.sum()} of {n_text} words are removed.")
    note("   Examples (Enron-like): " + ", ".join(words[order[-12:]]))
    note("   Examples (SpamAssassin-like): " + ", ".join(words[order[:12]]))

    def cross_eval(cols, label):
        out = []
        for train_src, test_src, same in [("enron_spam", "enron_spam", True), ("enron_spam", "spamassassin", False),
                                          ("spamassassin", "spamassassin", True), ("spamassassin", "enron_spam", False)]:
            tr = src_tr == train_src
            clf = LogisticRegression(C=10, solver="liblinear").fit(Xtr_text[tr][:, cols], y_tr[tr])
            if same:
                m = src_va == test_src
                Xt, yt = Xva_text[m][:, cols], y_va[m]
                where = f"{test_src} (validation)"
            else:
                Xt = sparse.vstack([Xtr_text[src_tr == test_src], Xva_text[src_va == test_src]]).tocsr()[:, cols]
                yt = np.concatenate([y_tr[src_tr == test_src], y_va[src_va == test_src]])
                where = f"{test_src} (other dataset)"
            prob = clf.predict_proba(Xt)[:, 1]
            out.append({"words": label, "train_on": train_src, "test_on": where,
                        **scores(yt, (prob >= 0.5).astype(int), prob)})
        return out

    all_cols = np.arange(n_text)
    exp = pd.DataFrame(cross_eval(all_cols, "all words") + cross_eval(keep_idx, "dataset words removed"))
    exp = exp.set_index(["train_on", "test_on", "words"]).sort_index()
    block(exp[["accuracy", "f1", "roc_auc", "false_pos_rate"]].round(4))
    exp.round(4).to_csv(REPORTS / "day17_dataset_shortcut_experiment.csv")
    note("   Compare the rows for the same train/test pair. Lower accuracy on the SAME dataset with better numbers on the OTHER dataset")
    note("   means the model gave up some shortcuts and became more general. If nothing improves, the datasets simply differ too much.")

    note("\nThe test set was NOT used today.")
    (REPORTS / "day17_cv_tuning.md").write_text("\n".join(log), encoding="utf-8")
    print("Saved reports/day17_cv_tuning.md and the day17_*.csv files")


if __name__ == "__main__":
    main()
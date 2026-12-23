"""Day 13: Decision Tree and SVM for spam detection, with tree splits and decision boundaries."""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from model_utils import FIG, REPORTS, load_data, scores

log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = load_data()
    X_tr, X_va = d["X_train"], d["X_val"]
    y_tr, y_va, n_text, names = d["y_train"], d["y_val"], d["n_text"], d["names"]
    Xtr_text = X_tr[:, :n_text].tocsr()
    Xva_text = X_va[:, :n_text].tocsr()

    note("Day 13 report: decision tree and SVM for spam detection")
    note(f"Train: {X_tr.shape[0]} emails, validation: {X_va.shape[0]} emails, {X_tr.shape[1]} features")

    # ---------- 1. Decision tree ----------
    note("\n1) Decision tree: depth, split criterion and pruning (validation scores)")
    tree_rows, trees = [], {}

    def run_tree(label, **params):
        model = DecisionTreeClassifier(random_state=42, **params)
        _, fit_s = timed(lambda: model.fit(X_tr, y_tr))
        prob, pred_s = timed(lambda: model.predict_proba(X_va)[:, 1])
        row = {"setting": label, "max_depth_param": params.get("max_depth"),
               **scores(y_va, (prob >= 0.5).astype(int), prob),
               "train_f1": f1_score(y_tr, model.predict(X_tr)),
               "depth": model.get_depth(), "leaves": model.get_n_leaves(),
               "fit_s": fit_s, "predict_s": pred_s}
        tree_rows.append(row)
        trees[label] = model
        note(f"    {label:<34} val F1={row['f1']:.4f}  train F1={row['train_f1']:.4f}  "
             f"leaves={row['leaves']}  ({fit_s:.0f}s)")

    for depth in [2, 4, 6, 10, 15, 25]:
        run_tree(f"gini depth={depth}", criterion="gini", max_depth=depth)
    best_depth = max(tree_rows, key=lambda r: r["f1"])["max_depth_param"]
    run_tree(f"entropy depth={best_depth}", criterion="entropy", max_depth=best_depth)
    run_tree("gini depth=25, min leaf 10", max_depth=25, min_samples_leaf=10)
    run_tree("gini depth=25, min leaf 50", max_depth=25, min_samples_leaf=50)
    run_tree("gini depth=25, ccp_alpha 0.0005", max_depth=25, ccp_alpha=0.0005)
    run_tree("gini depth=25, ccp_alpha 0.002", max_depth=25, ccp_alpha=0.002)

    tree_table = pd.DataFrame(tree_rows).set_index("setting")
    note("\n   Full tree comparison")
    block(tree_table[["depth", "leaves", "train_f1", "f1", "accuracy", "roc_auc", "fit_s"]]
          .rename(columns={"f1": "val_f1"}).round(4))
    tree_table.round(4).to_csv(REPORTS / "day13_tree_table.csv")
    best_label = tree_table["f1"].idxmax()
    best_tree = trees[best_label]
    note(f"   Best tree by validation F1: {best_label}")
    note("   A gap between train F1 and validation F1 means the tree memorized the training data.")
    note("   Pruning (limiting depth, leaf size or cost-complexity) trades training fit for generalization.")

    imp = pd.Series(best_tree.feature_importances_, index=names).sort_values(ascending=False).head(10)
    note("\n   Top 10 features of the best tree")
    block(imp.round(4).to_frame("importance"))

    # ---------- 2. Visualize the tree splits ----------
    shallow = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_tr, y_tr)
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(shallow, feature_names=list(names), class_names=list(d["le"].classes_),
              filled=True, rounded=True, fontsize=8, ax=ax)
    plt.tight_layout()
    plt.savefig(FIG / "day13_tree_splits.png", dpi=120)
    plt.close()
    note("\n2) First splits of the tree (depth 3), the same ones drawn in day13_tree_splits.png")
    note("\n".join("    " + line for line in
                   export_text(shallow, feature_names=list(names), max_depth=3).splitlines()))

    # ---------- 3. Linear SVM on all features ----------
    note("\n3) Linear SVM on all 20,017 features: choosing C")
    svm_rows, svms = [], {}
    for C in [0.01, 0.1, 1, 10]:
        m = LinearSVC(C=C, max_iter=5000)
        _, fit_s = timed(lambda: m.fit(X_tr, y_tr))
        f_va, pred_s = timed(lambda: m.decision_function(X_va))
        svms[C] = m
        svm_rows.append({"C": C, **scores(y_va, (f_va > 0).astype(int), f_va),
                         "train_f1": f1_score(y_tr, m.predict(X_tr)),
                         "fit_s": fit_s, "predict_s": pred_s})
    svm_table = pd.DataFrame(svm_rows).set_index("C")
    block(svm_table[["train_f1", "f1", "accuracy", "roc_auc", "fit_s"]]
          .rename(columns={"f1": "val_f1"}).round(4))
    best_C = svm_table["f1"].idxmax()
    best_svm = svms[best_C]
    note(f"   Best C by validation F1: {best_C}")

    w = best_svm.coef_.ravel()
    margin = 2 / np.linalg.norm(w)
    signed = np.where(y_tr == 1, 1, -1) * best_svm.decision_function(X_tr)
    inside = int((signed <= 1).sum())
    note(f"   Margin width = 2 / ||w|| = {margin:.3f}")
    note(f"   {inside} of {len(y_tr)} training emails sit on or inside the margin or are misclassified; "
         "these act as the support vectors.")
    words = names[:n_text]
    note("   Words pushing toward SPAM: " + ", ".join(words[np.argsort(w[:n_text])[::-1][:12]]))
    note("   Words pushing toward NOT SPAM: " + ", ".join(words[np.argsort(w[:n_text])[:12]]))

    # ---------- 4. Linear vs RBF kernel on compressed features ----------
    note("\n4) Linear vs RBF kernel (100 compressed features, 6,000 training emails)")
    svd = TruncatedSVD(n_components=100, random_state=42)
    Ztr = svd.fit_transform(Xtr_text)
    Zva = svd.transform(Xva_text)
    note(f"   100 SVD components keep {svd.explained_variance_ratio_.sum() * 100:.1f}% of the variance")
    rng = np.random.default_rng(42)
    sub = rng.choice(len(Ztr), size=6000, replace=False)
    kernel_rows = []
    for name, model in [("LinearSVC C=1", LinearSVC(C=1, max_iter=5000)),
                        ("SVC linear kernel C=1", SVC(kernel="linear", C=1)),
                        ("SVC RBF kernel C=1", SVC(kernel="rbf", C=1, gamma="scale")),
                        ("SVC RBF kernel C=10", SVC(kernel="rbf", C=10, gamma="scale"))]:
        _, fit_s = timed(lambda: model.fit(Ztr[sub], y_tr[sub]))
        f_va, pred_s = timed(lambda: model.decision_function(Zva))
        n_sv = int(model.n_support_.sum()) if hasattr(model, "n_support_") else np.nan
        kernel_rows.append({"model": name, **scores(y_va, (f_va > 0).astype(int), f_va),
                            "support_vectors": n_sv, "fit_s": fit_s, "predict_s": pred_s})
    kernel_table = pd.DataFrame(kernel_rows).set_index("model")
    block(kernel_table[["accuracy", "f1", "roc_auc", "support_vectors", "fit_s", "predict_s"]].round(4))
    note("   The RBF kernel can bend its boundary, but it is much slower and needs many support vectors.")

    # ---------- 5. Decision boundaries in 2D ----------
    note("\n5) Decision boundaries on a 2D projection (saved as day13_decision_boundaries.png)")
    svd2 = TruncatedSVD(n_components=2, random_state=42)
    Z2tr = svd2.fit_transform(Xtr_text)
    Z2va = svd2.transform(Xva_text)
    sub2 = rng.choice(len(Z2tr), size=4000, replace=False)
    x_lo, x_hi = np.percentile(Z2tr[:, 0], [0.5, 99.5])
    y_lo, y_hi = np.percentile(Z2tr[:, 1], [0.5, 99.5])
    xx, yy = np.meshgrid(np.linspace(x_lo, x_hi, 200), np.linspace(y_lo, y_hi, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    classifiers = {
        "Decision tree (depth 6)": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Logistic regression": LogisticRegression(C=10, max_iter=1000),
        "Linear SVM": LinearSVC(C=1, max_iter=5000),
        "RBF SVM": SVC(kernel="rbf", C=10, gamma="scale"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (name, clf) in zip(axes.ravel(), classifiers.items()):
        clf.fit(Z2tr[sub2], y_tr[sub2])
        acc = float((clf.predict(Z2va) == y_va).mean())
        zz = clf.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, zz, alpha=0.25, cmap="coolwarm")
        pts = sub2[:1200]
        ax.scatter(Z2tr[pts, 0], Z2tr[pts, 1], c=y_tr[pts], cmap="coolwarm", s=6, edgecolors="none")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(f"{name}\nvalidation accuracy in 2D: {acc:.3f}")
        ax.set_xlabel("SVD component 1")
        ax.set_ylabel("SVD component 2")
        note(f"    {name}: validation accuracy in 2D = {acc:.3f}")
    plt.suptitle("Decision boundaries (blue = ham, red = spam)")
    plt.tight_layout()
    plt.savefig(FIG / "day13_decision_boundaries.png", dpi=130)
    plt.close()
    note("   Two components keep only a small part of the information, so these accuracies are far below the "
         "full models. The picture shows the SHAPE of each boundary: the tree uses boxes, the linear models "
         "use a straight line, the RBF SVM bends.")

    # ---------- 6. Comparison table ----------
    best_row = tree_table.loc[best_label]
    results = [
        {"model": f"Decision tree ({best_label})",
         **{k: best_row[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "false_pos_rate"]},
         "fit_s": best_row["fit_s"], "predict_s": best_row["predict_s"]},
        {"model": f"LinearSVC C={best_C} (all features)",
         **{k: svm_table.loc[best_C, k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "false_pos_rate"]},
         "fit_s": svm_table.loc[best_C, "fit_s"], "predict_s": svm_table.loc[best_C, "predict_s"]},
    ]
    for name in ["LinearSVC C=1", "SVC RBF kernel C=10"]:
        row = kernel_table.loc[name]
        results.append({"model": f"{name} (100 SVD dims, 6000 emails)",
                        **{k: row[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "false_pos_rate"]},
                        "fit_s": row["fit_s"], "predict_s": row["predict_s"]})
    final = pd.DataFrame(results).set_index("model").sort_values("f1", ascending=False)
    note("\n6) Day 13 models compared on the validation set")
    block(final.round(4))
    final.round(4).to_csv(REPORTS / "day13_model_comparison.csv")
    note("\nThe test set was NOT used today.")

    (REPORTS / "day13_tree_svm.md").write_text("\n".join(log), encoding="utf-8")
    print("Saved reports/day13_tree_svm.md, day13_model_comparison.csv and 2 charts in reports/figures/")


if __name__ == "__main__":
    main()
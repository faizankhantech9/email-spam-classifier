"""Day 12: KNN and Naive Bayes for spam detection, compared on accuracy and speed."""
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import NearestNeighbors

from features import NUMERIC_COLS
from model_utils import FIG, MODELS, REPORTS, load_data, scores

sklearn.set_config(working_memory=256)  # keeps distance calculations small for a 4 GB laptop
K_VALUES = [1, 3, 5, 11, 21, 51]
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
    y_tr, y_va, n_text = d["y_train"], d["y_val"], d["n_text"]
    n_num = len(NUMERIC_COLS)

    Xtr_text = d["X_train"][:, :n_text].tocsr().astype(np.float64)
    Xva_text = d["X_val"][:, :n_text].tocsr().astype(np.float64)

    Xtr_num = d["X_train"][:, n_text:n_text + n_num].toarray()
    Xva_num = d["X_val"][:, n_text:n_text + n_num].toarray()

    note("Day 12 report: KNN and Naive Bayes for spam detection")
    note(f"Train: {Xtr_text.shape[0]} emails, validation: {Xva_text.shape[0]} emails")
    note(f"KNN and the text Naive Bayes models use the {n_text} TF-IDF word features only.")

    # ---------- 1. KNN: metric and K ----------
    note("\n1) K-Nearest Neighbors: choosing the distance metric and K")
    note("   Each validation email is compared with every training email (brute force on sparse vectors).")
    knn_rows, knn_labels, knn_time = [], {}, {}
    for metric in ["cosine", "euclidean"]:
        nn = NearestNeighbors(n_neighbors=max(K_VALUES), metric=metric, algorithm="brute")
        _, fit_s = timed(lambda: nn.fit(Xtr_text))
        (_, idx), query_s = timed(lambda: nn.kneighbors(Xva_text))
        knn_labels[metric] = y_tr[idx]
        knn_time[metric] = (fit_s, query_s)
        note(f"   {metric}: {query_s:.1f} s to classify the whole validation set")
        for k in K_VALUES:
            prob = knn_labels[metric][:, :k].mean(axis=1)
            knn_rows.append({"metric": metric, "k": k,
                             **scores(y_va, (prob >= 0.5).astype(int), prob)})
    knn_table = pd.DataFrame(knn_rows).set_index(["metric", "k"]).round(4)
    block(knn_table)
    knn_table.to_csv(REPORTS / "day12_knn_k_table.csv")
    best_metric, best_k = knn_table["f1"].idxmax()
    knn_prob = knn_labels[best_metric][:, :best_k].mean(axis=1)
    knn_pred = (knn_prob >= 0.5).astype(int)
    note(f"   Best by validation F1: {best_metric} distance with K = {best_k}")
    note("   Small K reacts to single odd neighbors (high variance); large K smooths too much (high bias).")
    note("   KNN has no real training step: the work happens at prediction time, which makes it slow.")

    # ---------- 2. Naive Bayes ----------
    note("\n2) Naive Bayes: tuning the smoothing parameter alpha (MultinomialNB on TF-IDF)")
    a_rows = []
    for a in [0.01, 0.03, 0.1, 0.3, 1.0]:
        m = MultinomialNB(alpha=a).fit(Xtr_text, y_tr)
        prob = m.predict_proba(Xva_text)[:, 1]
        a_rows.append({"alpha": a, **scores(y_va, (prob >= 0.5).astype(int), prob)})
    a_table = pd.DataFrame(a_rows).set_index("alpha").round(4)
    block(a_table)
    best_alpha = a_table["f1"].idxmax()
    note(f"   Best alpha by validation F1: {best_alpha}")
    note("   Alpha adds a small count to every word so an unseen word never makes a probability zero.")

    # ---------- 3. Final comparison with timing ----------
    note("\n3) Accuracy vs speed on the validation set")
    candidates = {
        f"MultinomialNB (alpha={best_alpha})": (MultinomialNB(alpha=best_alpha), "text"),
        "ComplementNB (alpha=0.3)": (ComplementNB(alpha=0.3), "text"),
        "BernoulliNB (alpha=0.1, word present or not)": (BernoulliNB(alpha=0.1, binarize=0.0), "text"),
        "GaussianNB (7 style features only)": (GaussianNB(), "num"),
    }
    results, probs, fitted = [], {}, {}
    for name, (model, kind) in candidates.items():
        Xa, Xb = (Xtr_text, Xva_text) if kind == "text" else (Xtr_num, Xva_num)
        _, fit_s = timed(lambda: model.fit(Xa, y_tr))
        prob, pred_s = timed(lambda: model.predict_proba(Xb)[:, 1])
        probs[name], fitted[name] = prob, model
        results.append({"model": name, **scores(y_va, (prob >= 0.5).astype(int), prob),
                        "fit_s": fit_s, "predict_s": pred_s})
    knn_name = f"KNN ({best_metric}, K={best_k})"
    results.append({"model": knn_name, **scores(y_va, knn_pred, knn_prob),
                    "fit_s": knn_time[best_metric][0], "predict_s": knn_time[best_metric][1]})
    logreg = joblib.load(MODELS / "logreg_baseline.joblib")
    lr_prob, lr_s = timed(lambda: logreg.predict_proba(d["X_val"])[:, 1])
    results.append({"model": "LogisticRegression C=100 (Day 11)",
                    **scores(y_va, (lr_prob >= 0.5).astype(int), lr_prob),
                    "fit_s": np.nan, "predict_s": lr_s})

    table = pd.DataFrame(results).set_index("model").sort_values("f1", ascending=False)
    block(table.round(4))
    table.round(4).to_csv(REPORTS / "day12_model_comparison.csv")

    nb_name = f"MultinomialNB (alpha={best_alpha})"
    nb_s = table.loc[nb_name, "predict_s"]
    knn_s = table.loc[knn_name, "predict_s"]
    note(f"\n   Multinomial Naive Bayes classifies the validation set {knn_s / max(nb_s, 1e-9):.0f}x "
         f"faster than KNN ({nb_s:.3f} s vs {knn_s:.1f} s).")
    note("   GaussianNB only sees 7 style features, so it is much weaker. Words carry most of the signal.")

    # ---------- 4. Probabilistic predictions ----------
    note("\n4) Probabilities for a few validation emails (probability of spam)")
    rng = np.random.default_rng(1)
    pick = np.concatenate([rng.choice(np.where(y_va == 1)[0], 3, replace=False),
                           rng.choice(np.where(y_va == 0)[0], 3, replace=False)])
    subjects = d["val_df"]["subject"].fillna("").astype(str).str.slice(0, 40).to_numpy()
    demo = pd.DataFrame({
        "subject": subjects[pick],
        "truth": d["le"].inverse_transform(y_va[pick]),
        "NaiveBayes": probs[nb_name][pick],
        "KNN": knn_prob[pick],
        "LogReg": lr_prob[pick],
    }).round(3)
    block(demo)
    note("   Naive Bayes tends to give extreme probabilities (close to 0 or 1) because it multiplies "
         "many word probabilities. KNN's probability is just the share of spam among the K neighbors.")

    # ---------- 5. What Naive Bayes learned ----------
    mnb = fitted[nb_name]
    ratio = mnb.feature_log_prob_[1] - mnb.feature_log_prob_[0]
    words = d["names"][:n_text]
    note("\n5) Words with the strongest spam evidence: " + ", ".join(words[np.argsort(ratio)[::-1][:15]]))
    note("   Words with the strongest not-spam evidence: " + ", ".join(words[np.argsort(ratio)[:15]]))

    # ---------- 6. Plots ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for metric in ["cosine", "euclidean"]:
        sub = knn_table.loc[metric]
        axes[0].plot(range(len(K_VALUES)), sub["f1"], marker="o", label=metric)
    axes[0].set_xticks(range(len(K_VALUES)))
    axes[0].set_xticklabels(K_VALUES)
    axes[0].set_xlabel("K (number of neighbors)")
    axes[0].set_ylabel("Validation F1")
    axes[0].set_title("KNN: effect of K and distance metric")
    axes[0].legend()
    axes[1].scatter(table["predict_s"], table["accuracy"], s=60)
    for model_name, row in table.iterrows():
        axes[1].annotate(model_name.split(" (")[0], (row["predict_s"], row["accuracy"]),
                         fontsize=8, xytext=(4, 4), textcoords="offset points")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Seconds to classify the validation set (log scale)")
    axes[1].set_ylabel("Validation accuracy")
    axes[1].set_title("Accuracy vs speed")
    plt.tight_layout()
    plt.savefig(FIG / "day12_knn_nb.png", dpi=150)
    plt.close()
    note("\nSaved reports/figures/day12_knn_nb.png")

    (REPORTS / "day12_knn_naive_bayes.md").write_text("\n".join(log), encoding="utf-8")
    print("Saved reports/day12_knn_naive_bayes.md and day12_model_comparison.csv")


if __name__ == "__main__":
    main()
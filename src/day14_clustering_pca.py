"""Day 14: K-Means, hierarchical clustering, PCA, a cross-dataset check and the Phase 2 report."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import Normalizer

from model_utils import FIG, REPORTS, load_data, scores

log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("\n".join("    " + line for line in obj.to_string().splitlines()))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = load_data()
    n_text = d["n_text"]
    words = d["names"][:n_text]
    y_tr, y_va = d["y_train"], d["y_val"]
    train_df, val_df = d["train_df"], d["val_df"]
    Xtr_text = d["X_train"][:, :n_text].tocsr()
    Xva_text = d["X_val"][:, :n_text].tocsr()
    src_tr = train_df["source"].to_numpy()
    src_va = val_df["source"].to_numpy()
    subjects = train_df["subject"].fillna("").astype(str).to_numpy()
    rng = np.random.default_rng(42)

    note("Day 14 report: unsupervised learning, PCA and a cross-dataset check")
    note(f"Clustering uses the {Xtr_text.shape[0]} training emails. Spam/ham labels are NOT used to cluster.")

    # ---------- 1. Compress the text features ----------
    svd = TruncatedSVD(n_components=100, random_state=42)
    Z = Normalizer(copy=False).fit_transform(svd.fit_transform(Xtr_text))
    cum = np.cumsum(svd.explained_variance_ratio_)
    note("\n1) Dimensionality reduction (TruncatedSVD, the sparse-friendly form of PCA)")
    note("   Variance kept by the first components: "
         + ", ".join(f"{n}: {cum[n - 1] * 100:.1f}%" for n in [2, 10, 50, 100]))

    # ---------- 2. Elbow and silhouette ----------
    note("\n2) Choosing the number of clusters (elbow method and silhouette score)")
    sil_idx = rng.choice(len(Z), 5000, replace=False)
    rows = []
    for k in range(2, 13):
        km = KMeans(n_clusters=k, n_init=3, random_state=42).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Z[sil_idx], km.labels_[sil_idx])})
    sc = pd.DataFrame(rows).set_index("k")
    block(sc.round(4))
    chosen_k = int(sc.loc[sc.index >= 4, "silhouette"].idxmax())
    note(f"   Chosen k = {chosen_k}: the best silhouette among k >= 4 (k = 2 would only split ham from spam).")
    note("   Silhouette scores near 0.05 mean the clusters overlap a lot, which is normal for text.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(sc.index, sc["inertia"], marker="o")
    axes[0].axvline(chosen_k, color="r", linestyle="--")
    axes[0].set_title("Elbow method")
    axes[0].set_xlabel("Number of clusters k")
    axes[0].set_ylabel("Inertia")
    axes[1].plot(sc.index, sc["silhouette"], marker="o", color="tab:green")
    axes[1].axvline(chosen_k, color="r", linestyle="--")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("Number of clusters k")
    axes[1].set_ylabel("Silhouette")
    plt.tight_layout()
    plt.savefig(FIG / "day14_elbow_silhouette.png", dpi=150)
    plt.close()

    # ---------- 3. Final K-Means and cluster profiles ----------
    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=42).fit(Z)
    clusters = km.labels_
    term_weights = km.cluster_centers_ @ svd.components_
    prof = []
    note(f"\n3) K-Means segments (k = {chosen_k})")
    for c in range(chosen_k):
        members = np.where(clusters == c)[0]
        dist = ((Z[members] - km.cluster_centers_[c]) ** 2).sum(axis=1)
        nearest = members[np.argsort(dist)[:2]]
        top = words[np.argsort(term_weights[c])[::-1][:8]]
        prof.append({"cluster": c, "emails": len(members),
                     "spam_pct": round(float(y_tr[members].mean()) * 100, 1),
                     "enron_pct": round(float((src_tr[members] == "enron_spam").mean()) * 100, 1)})
        note(f"   Cluster {c}: top words = {', '.join(top)}")
        note(f"      examples: {' | '.join(s[:35] for s in subjects[nearest])}")
    prof_table = pd.DataFrame(prof).set_index("cluster")
    block(prof_table)
    prof_table.to_csv(REPORTS / "day14_cluster_profiles.csv")

    nmi_label = normalized_mutual_info_score(y_tr, clusters)
    nmi_source = normalized_mutual_info_score(pd.factorize(src_tr)[0], clusters)
    note(f"\n   Agreement of the clusters with the spam/ham label (NMI, 0 to 1): {nmi_label:.3f}")
    note(f"   Agreement of the clusters with the dataset of origin (NMI, 0 to 1): {nmi_source:.3f}")
    note("   If the second number is larger, the clusters mostly separate datasets/eras, not email types.")

    # ---------- 4. Hierarchical clustering ----------
    hs = rng.choice(len(Z), 3000, replace=False)
    agg = AgglomerativeClustering(n_clusters=chosen_k, linkage="ward").fit(Z[hs])
    ari = adjusted_rand_score(clusters[hs], agg.labels_)
    note(f"\n4) Hierarchical (Ward) clustering on 3,000 emails vs K-Means: adjusted Rand index = {ari:.3f}")
    note("   1.0 means identical groupings, 0 means no agreement beyond chance.")
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(linkage(Z[hs], method="ward"), truncate_mode="lastp", p=20,
               show_leaf_counts=True, ax=ax)
    ax.set_title("Hierarchical clustering dendrogram (last 20 merges, 3,000 emails)")
    ax.set_xlabel("Cluster (number of emails)")
    ax.set_ylabel("Ward distance")
    plt.tight_layout()
    plt.savefig(FIG / "day14_dendrogram.png", dpi=150)
    plt.close()

    # ---------- 5. PCA for 2D visualization ----------
    pca = PCA(n_components=2, random_state=42).fit(Z)
    P = pca.transform(Z)
    note(f"\n5) PCA to 2D keeps {pca.explained_variance_ratio_.sum() * 100:.1f}% of the variance of the compressed data")
    pts = rng.choice(len(P), 5000, replace=False)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    s0 = axes[0].scatter(P[pts, 0], P[pts, 1], c=clusters[pts], cmap="tab10", s=5)
    axes[0].set_title("Colored by K-Means cluster")
    axes[0].legend(*s0.legend_elements(), title="cluster", fontsize=7, loc="best")
    axes[1].scatter(P[pts, 0], P[pts, 1], c=y_tr[pts], cmap="coolwarm", s=5)
    axes[1].set_title("Colored by label (blue = ham, red = spam)")
    axes[2].scatter(P[pts, 0], P[pts, 1], c=(src_tr[pts] == "enron_spam").astype(int), cmap="PuOr", s=5)
    axes[2].set_title("Colored by dataset (purple/orange)")
    for ax in axes:
        ax.set_xlabel("Principal component 1")
        ax.set_ylabel("Principal component 2")
    plt.tight_layout()
    plt.savefig(FIG / "day14_pca_projection.png", dpi=150)
    plt.close()
    note("   Saved reports/figures/day14_pca_projection.png")

    # ---------- 6. Cross-dataset check ----------
    note("\n6) Cross-dataset check: does a model trained on one dataset work on the other?")
    note("   Logistic regression on TF-IDF words only. Cross rows use every non-test email of the other dataset.")

    def run(train_src, test_src, same):
        tr = src_tr == train_src
        clf = LogisticRegression(C=10, solver="liblinear").fit(Xtr_text[tr], y_tr[tr])
        if same:
            m = src_va == test_src
            Xt, yt = Xva_text[m], y_va[m]
            label = f"{test_src} (validation)"
        else:
            Xt = sparse.vstack([Xtr_text[src_tr == test_src], Xva_text[src_va == test_src]]).tocsr()
            yt = np.concatenate([y_tr[src_tr == test_src], y_va[src_va == test_src]])
            label = f"{test_src} (all non-test)"
        prob = clf.predict_proba(Xt)[:, 1]
        return {"train_on": train_src, "test_on": label, "test_emails": len(yt),
                "spam_pct": round(float(yt.mean()) * 100, 1),
                **scores(yt, (prob >= 0.5).astype(int), prob)}

    cross = pd.DataFrame([run("enron_spam", "enron_spam", True),
                          run("enron_spam", "spamassassin", False),
                          run("spamassassin", "spamassassin", True),
                          run("spamassassin", "enron_spam", False)]).set_index(["train_on", "test_on"])
    block(cross.round(4))
    cross.round(4).to_csv(REPORTS / "day14_cross_dataset.csv")
    note("   A big drop from the same-dataset rows to the cross-dataset rows means the model leans on")
    note("   dataset-specific vocabulary (names, years, formats) and will generalize worse to new email.")

    # ---------- 7. Phase 2 leaderboard and report ----------
    parts = []
    for name in ["day12_model_comparison.csv", "day13_model_comparison.csv"]:
        path = REPORTS / name
        if path.exists():
            parts.append(pd.read_csv(path))
    if parts:
        board = pd.concat(parts).drop_duplicates("model").set_index("model").sort_values("f1", ascending=False)
        board_text = board.round(4).to_string()
    else:
        board_text = "(Run Day 12 and Day 13 first to fill this table.)"
    note("\n7) Phase 2 leaderboard (validation set)")
    note("\n".join("    " + line for line in board_text.splitlines()))

    fence = "`" * 3
    profile_text = prof_table.to_string()
    cross_text = cross.round(4).to_string()
    report = f"""# Phase 2 Report: Core Machine Learning Algorithms (Days 8-14)

Intern: Faizan | Teztecch 30-Day AI/ML Internship
Project: AI-Powered Intelligent Email Classification & Spam Detection System
Repository: https://github.com/faizankhantech9/email-spam-classifier

## 1. What was done
- Day 8: reusable preprocessing pipeline (TF-IDF, scaling, one-hot encoding) and a stratified 70/15/15 split
- Day 9: linear and polynomial regression with residual analysis (email length from subject features, R2 about 0.01)
- Day 10: Linear vs Ridge vs Lasso across alpha values (best Ridge alpha 1, validation R2 0.222)
- Day 11: logistic regression spam classifier with ROC, precision-recall and threshold analysis
- Day 12: KNN and Naive Bayes compared on accuracy and speed
- Day 13: decision trees and SVMs with tree splits and decision boundaries
- Day 14: K-Means, hierarchical clustering, PCA and a cross-dataset check

## 2. Spam classifier leaderboard (validation set)
{fence}
{board_text}
{fence}

## 3. Unsupervised learning
- K-Means with k = {chosen_k} (silhouette {sc.loc[chosen_k, 'silhouette']:.3f}); agreement with the spam label NMI = {nmi_label:.3f}, with the dataset of origin NMI = {nmi_source:.3f}
- Ward hierarchical clustering agrees with K-Means at an adjusted Rand index of {ari:.3f}
- PCA to 2D keeps {pca.explained_variance_ratio_.sum() * 100:.1f}% of the variance of the compressed data

{fence}
{profile_text}
{fence}

## 4. Cross-dataset generalization
{fence}
{cross_text}
{fence}

## 5. Findings and limitations
- Models score very high on validation data, but the top spam and non-spam words include dataset-specific terms (names, years), so real-world accuracy will be lower.
- The cross-dataset table above measures how much performance is lost when the training and test data come from different sources.
- Hardware limits (4 GB RAM) restrict dataset size and model complexity.
- The test set is still untouched and is reserved for the final evaluation.

## 6. Next phase (Days 15-21)
Random Forest, boosting, hyperparameter tuning and class imbalance, then neural networks (run on free Google Colab).
"""
    (REPORTS / "phase2_report.md").write_text(report, encoding="utf-8")
    (REPORTS / "day14_clustering_pca.md").write_text("\n".join(log), encoding="utf-8")
    print("\nSaved reports/day14_clustering_pca.md, reports/phase2_report.md and 3 charts in reports/figures/")


if __name__ == "__main__":
    main()
"""Day 7: statistics and probability on the cleaned email data, plus a Phase 1 report draft."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

IN_PATH = Path("data/processed/emails_clean.csv")
REPORTS = Path("reports")
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

FEATURES = ["text_words", "chars", "upper_ratio", "digit_ratio",
            "exclaim_count", "url_count", "subject_words"]
log = []


def note(text=""):
    print(text)
    log.append(text)


def block(obj):
    note("```\n" + obj.to_string() + "\n```")


def main():
    # ---------- Load and build numeric features ----------
    cols = ["source", "group", "label", "date", "subject", "text", "text_words"]
    df = pd.read_csv(IN_PATH, usecols=cols)
    df["text"] = df["text"].fillna("")
    df["subject"] = df["subject"].fillna("")
    df["chars"] = df["text"].str.len()
    df["upper_ratio"] = df["text"].str.count(r"[A-Z]") / df["chars"].clip(lower=1)
    df["digit_ratio"] = df["text"].str.count(r"[0-9]") / df["chars"].clip(lower=1)
    df["exclaim_count"] = df["text"].str.count("!")
    df["url_count"] = df["text"].str.count(r"\bURL\b")
    df["subject_words"] = df["subject"].str.split().str.len().fillna(0)
    df["is_spam"] = (df["label"] == "spam").astype(int)

    note("# Day 7 Statistics and Probability Report\n")
    note(f"Emails analysed: {len(df)}")
    per_source = pd.crosstab(df["source"], df["label"], margins=True)
    block(per_source)

    # ---------- 1. Statistical profile ----------
    note("\n## 1. Statistical profile by label")
    note("Mean, median, standard deviation, variance, skewness and quartiles for each feature.")
    rows = []
    for f in FEATURES:
        for lab, g in df.groupby("label")[f]:
            rows.append({
                "feature": f, "label": lab, "mean": g.mean(), "median": g.median(),
                "std": g.std(), "variance": g.var(), "skew": g.skew(),
                "q1": g.quantile(0.25), "q3": g.quantile(0.75),
            })
    profile = pd.DataFrame(rows).set_index(["feature", "label"]).round(3)
    block(profile)
    profile.to_csv(REPORTS / "day07_profile.csv")

    # ---------- 2. Distribution shape ----------
    note("\n## 2. Distribution shape of email length")
    words = df["text_words"]
    log_words = np.log1p(words)
    note(f"- Mean words: {words.mean():.1f} | median words: {words.median():.1f} "
         "(mean far above median means a long right tail)")
    note(f"- Skewness: {words.skew():.2f} raw vs {log_words.skew():.2f} after a log transform")
    sample = log_words.sample(min(5000, len(log_words)), random_state=42)
    _, p_norm = stats.normaltest(sample)
    verdict = ("consistent with a normal distribution" if p_norm >= 0.05
               else "not exactly normal, but far closer to a bell shape than the raw counts")
    note(f"- Normality test on log(words), sample of {len(sample)}: p = {p_norm:.2e} -> {verdict}")

    # ---------- 3. Do spam and ham really differ? ----------
    note("\n## 3. Do spam and ham differ in length?")
    spam_w = log_words[df["label"] == "spam"]
    ham_w = log_words[df["label"] == "ham"]
    _, p_t = stats.ttest_ind(spam_w, ham_w, equal_var=False)
    _, p_u = stats.mannwhitneyu(spam_w, ham_w, alternative="two-sided")
    pooled = np.sqrt((spam_w.var() + ham_w.var()) / 2)
    d = (spam_w.mean() - ham_w.mean()) / pooled
    note(f"- Welch t-test on log(words): p = {p_t:.2e}")
    note(f"- Mann-Whitney U test (no normality assumption): p = {p_u:.2e}")
    note(f"- Effect size (Cohen's d): {d:.2f} "
         "(about 0.2 small, 0.5 medium, 0.8 large; with this many emails even tiny "
         "differences get tiny p-values, so the effect size matters more)")

    # ---------- 4. Confidence intervals ----------
    note("\n## 4. Spam share with 95% confidence intervals")
    for src, g in df.groupby("source"):
        p = g["is_spam"].mean()
        n = len(g)
        se = np.sqrt(p * (1 - p) / n)
        note(f"- {src}: {p * 100:.1f}% spam (95% CI {100 * (p - 1.96 * se):.1f}% "
             f"to {100 * (p + 1.96 * se):.1f}%, n = {n})")
    overall_spam = df["is_spam"].mean()
    note(f"- Overall: {overall_spam * 100:.1f}% spam")

    # ---------- 5. Correlations ----------
    note("\n## 5. Correlation matrices")
    corr_cols = FEATURES + ["is_spam"]
    pear = df[corr_cols].corr()
    spear = df[corr_cols].corr(method="spearman")
    pear.round(3).to_csv(REPORTS / "day07_correlations_pearson.csv")
    spear.round(3).to_csv(REPORTS / "day07_correlations_spearman.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(pear, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
    axes[0].set_title("Pearson correlation (linear)")
    sns.heatmap(spear, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1])
    axes[1].set_title("Spearman correlation (rank based)")
    plt.tight_layout()
    plt.savefig(FIG / "day07_correlations.png", dpi=150)
    plt.close()

    spear_spam = spear["is_spam"].drop("is_spam").sort_values(key=abs, ascending=False)
    pear_spam = pear["is_spam"].drop("is_spam").sort_values(key=abs, ascending=False)
    note("Correlation of each feature with is_spam (Pearson with a 0/1 label is the "
         "point-biserial correlation):")
    block(pd.DataFrame({"pearson": pear_spam, "spearman": spear_spam}).round(3))
    pairs = [(a, b, pear.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]
             if abs(pear.loc[a, b]) > 0.8]
    if pairs:
        note("Strongly correlated feature pairs (|r| > 0.8, so they carry similar information):")
        for a, b, r in pairs:
            note(f"- {a} and {b}: r = {r:.2f}")
    else:
        note("No feature pairs with |r| > 0.8.")
    note("Saved chart: reports/figures/day07_correlations.png")

    # ---------- 6. Probability and Bayes' theorem ----------
    note("\n## 6. Probability and Bayes' theorem on words")
    p_spam = overall_spam
    p_ham = 1 - p_spam
    note(f"- Prior probabilities: P(spam) = {p_spam:.3f}, P(ham) = {p_ham:.3f}")
    note("- Bayes: P(spam | word) = P(word | spam) x P(spam) / P(word)")
    lower = df["text"].str.lower()
    is_spam = df["is_spam"].astype(bool)
    out = []
    for w in ["free", "click", "money", "offer", "please", "thanks", "meeting", "attached", "url"]:
        has = lower.str.contains(rf"\b{w}\b", regex=True)
        p_w_spam = has[is_spam].mean()
        p_w_ham = has[~is_spam].mean()
        p_w = p_w_spam * p_spam + p_w_ham * p_ham
        out.append({
            "word": w,
            "P(word|spam)": p_w_spam,
            "P(word|ham)": p_w_ham,
            "P(spam|word) Bayes": p_w_spam * p_spam / p_w if p_w > 0 else np.nan,
            "P(spam|word) direct": is_spam[has].mean() if has.any() else np.nan,
        })
    bayes = pd.DataFrame(out).set_index("word").round(4)
    block(bayes)
    bayes.to_csv(REPORTS / "day07_bayes_words.csv")
    note("- The two P(spam|word) columns match, which confirms Bayes' theorem on real data.")
    note("- Naive Bayes (Day 12) multiplies these word probabilities across all words in an email.")

    (REPORTS / "day07_statistics.md").write_text("\n".join(log), encoding="utf-8")

        # ---------- 7. Draft the Phase 1 report ----------
    fence = "`" * 3
    log_path = REPORTS / "day05_cleaning_log.md"
    cleaning = log_path.read_text(encoding="utf-8") if log_path.exists() else "(Day 5 log not found)"
    med = df.groupby("label")["text_words"].median()
    top_feature = spear_spam.index[0]
    report = f"""# Phase 1 Report: Python, Math Foundations and Data Handling (Days 1-7)

Intern: Faizan | Teztecch 30-Day AI/ML Internship
Project: AI-Powered Intelligent Email Classification & Spam Detection System
Repository: https://github.com/faizankhantech9/email-spam-classifier

## 1. What was done
- Day 1: environment setup (Python virtual environment, VS Code, Git, GitHub)
- Day 2: modular Python script for CSV parsing and summary metrics
- Day 3: NumPy matrix operations, Euclidean distance and cosine similarity on email vectors
- Day 4: loaded and merged two real datasets (Enron-Spam and SpamAssassin) with pandas
- Day 5: cleaned the data (HTML removal, duplicates, conflicting labels, outliers) with a documented log
- Day 6: exploratory data analysis with 8 labeled charts
- Day 7: statistical profiles, hypothesis tests, correlations and Bayes' theorem

## 2. Final dataset
Emails after cleaning: {len(df)}; spam share: {overall_spam * 100:.1f}%.

{fence}
{per_source.to_string()}
{fence}

## 3. Key statistical findings
- Median email length: {med.get('spam', float('nan')):.0f} words for spam vs {med.get('ham', float('nan')):.0f} for ham.
- Email length is right-skewed (skewness {words.skew():.2f}); a log transform reduces it to {log_words.skew():.2f}.
- The length difference between spam and ham is statistically significant (Mann-Whitney p = {p_u:.2e}) with an effect size of d = {d:.2f}.
- The numeric feature most correlated with spam (Spearman) is {top_feature} (rho = {spear_spam.iloc[0]:.2f}).
- Bayes' theorem on words confirms that some words are far stronger spam signals than others (see reports/day07_bayes_words.csv).

## 4. Data cleaning decisions (from Day 5)
{cleaning}

## 5. Limitations
- Much of the legitimate email comes from the early 2000s, so results may not match modern email.
- No standard labeled dataset exists for the email categories (Work, Personal, Promotions, Important).
- Hardware limits (4 GB RAM) restrict dataset size and model complexity.

## 6. Next phase (Days 8-14)
Reusable preprocessing and TF-IDF pipeline, then comparison of Logistic Regression, Naive Bayes, KNN, SVM and decision trees for spam detection.
"""
    (REPORTS / "phase1_report.md").write_text(report, encoding="utf-8")
    print("\nSaved reports/day07_statistics.md, reports/phase1_report.md and the CSV and chart files.")


if __name__ == "__main__":
    main()
"""Day 6: builds notebooks/day06_eda.ipynb (so you don't have to type cells by hand)."""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


md("""
# Day 06: Exploratory Data Analysis (EDA)
**Project:** AI-Powered Intelligent Email Classification & Spam Detection System

Data: cleaned Enron-Spam + SpamAssassin emails from Day 5. Every chart is labeled and followed by a written insight.
""")

code(r'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer

sns.set_theme(style="whitegrid")
ROOT = Path.cwd()
if not (ROOT / "data").exists():
    ROOT = ROOT.parent
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

cols = ["source", "group", "label", "date", "subject", "text", "text_words",
        "missing_subject", "missing_body", "is_long_outlier", "is_very_short"]
df = pd.read_csv(ROOT / "data" / "processed" / "emails_clean.csv", usecols=cols, parse_dates=["date"])
df["text"] = df["text"].fillna("")
df["subject"] = df["subject"].fillna("")
print("Shape:", df.shape)
df.head()
''')

md("## Feature columns used for the charts")
code(r'''
df["chars"] = df["text"].str.len()
df["upper_ratio"] = df["text"].str.count(r"[A-Z]") / df["chars"].clip(lower=1)
df["digit_ratio"] = df["text"].str.count(r"[0-9]") / df["chars"].clip(lower=1)
df["exclaim_count"] = df["text"].str.count("!")
df["url_count"] = df["text"].str.count(r"\bURL\b")
df["subject_words"] = df["subject"].str.split().str.len().fillna(0)
df["is_spam"] = (df["label"] == "spam").astype(int)
df[["chars", "upper_ratio", "digit_ratio", "exclaim_count", "url_count"]].describe().round(3)
''')

md("## Chart 1: Class balance per dataset")
code(r'''
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.countplot(data=df, x="source", hue="label", ax=ax)
ax.set_title("Chart 1: Emails per dataset and label")
ax.set_xlabel("Dataset")
ax.set_ylabel("Number of emails")
for c in ax.containers:
    ax.bar_label(c)
plt.tight_layout()
plt.savefig(FIG / "01_class_balance.png", dpi=150)
plt.show()
spam_pct = (df.groupby("source")["is_spam"].mean() * 100).round(1)
print("Insight 1: spam share per dataset (%):", spam_pct.to_dict(),
      "| overall:", round(df["is_spam"].mean() * 100, 1), "%")
''')

md("## Chart 2: Email length distribution")
code(r'''
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.histplot(data=df, x="text_words", hue="label", bins=60, log_scale=True,
             element="step", stat="density", common_norm=False, ax=ax)
ax.set_title("Chart 2: Email length (words, log scale) by label")
ax.set_xlabel("Words per email (log scale)")
ax.set_ylabel("Density")
plt.tight_layout()
plt.savefig(FIG / "02_length_distribution.png", dpi=150)
plt.show()
print("Insight 2: median words per email ->", df.groupby("label")["text_words"].median().to_dict())
''')

md("## Chart 3: Length boxplot by dataset and label")
code(r'''
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.boxplot(data=df, x="source", y="text_words", hue="label", ax=ax)
ax.set_yscale("log")
ax.set_title("Chart 3: Email length by dataset and label")
ax.set_xlabel("Dataset")
ax.set_ylabel("Words per email (log scale)")
plt.tight_layout()
plt.savefig(FIG / "03_length_boxplot.png", dpi=150)
plt.show()
print("Insight 3: median words by dataset and label:")
print(df.groupby(["source", "label"])["text_words"].median())
''')

md("## Chart 4: Most common words in spam vs. ham")
code(r'''
def top_words(texts, n=15):
    vec = CountVectorizer(stop_words="english", max_features=3000, min_df=5,
                          token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    X = vec.fit_transform(texts)
    counts = np.asarray(X.sum(axis=0)).ravel()
    order = counts.argsort()[::-1][:n]
    return pd.Series(counts[order], index=np.array(vec.get_feature_names_out())[order])

sample = pd.concat([
    df[df["label"] == lab].sample(min((df["label"] == lab).sum(), 4000), random_state=42)
    for lab in ["spam", "ham"]
])
spam_words = top_words(sample[sample["label"] == "spam"]["text"])
ham_words = top_words(sample[sample["label"] == "ham"]["text"])

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
spam_words[::-1].plot(kind="barh", ax=axes[0], color="tab:red")
axes[0].set_title("Top words in SPAM")
axes[0].set_xlabel("Count (sample of 4,000 emails)")
ham_words[::-1].plot(kind="barh", ax=axes[1], color="tab:green")
axes[1].set_title("Top words in HAM")
axes[1].set_xlabel("Count (sample of 4,000 emails)")
fig.suptitle("Chart 4: Most frequent words by label")
plt.tight_layout()
plt.savefig(FIG / "04_top_words.png", dpi=150)
plt.show()
print("Insight 4: top spam words:", list(spam_words.index[:8]))
print("           top ham words :", list(ham_words.index[:8]))
''')

md("## Chart 5: Writing style of spam vs. ham")
code(r'''
rates = df.groupby("label").agg(
    emails_with_exclamation_pct=("exclaim_count", lambda s: (s > 0).mean() * 100),
    emails_with_link_pct=("url_count", lambda s: (s > 0).mean() * 100),
    uppercase_letters_pct=("upper_ratio", lambda s: s.mean() * 100),
    digits_pct=("digit_ratio", lambda s: s.mean() * 100),
).round(1)

ax = rates.T.plot(kind="bar", figsize=(9, 4.5))
ax.set_title("Chart 5: Writing style features by label")
ax.set_xlabel("Feature")
ax.set_ylabel("Percent")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(FIG / "05_style_features.png", dpi=150)
plt.show()
print("Insight 5:")
print(rates)
''')

md("## Chart 6: Correlation heatmap")
code(r'''
features = ["text_words", "chars", "upper_ratio", "digit_ratio",
            "exclaim_count", "url_count", "subject_words", "is_spam"]
corr = df[features].corr()
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Chart 6: Correlation between numeric features and spam")
plt.tight_layout()
plt.savefig(FIG / "06_correlation_heatmap.png", dpi=150)
plt.show()
spam_corr = corr["is_spam"].drop("is_spam").sort_values(key=abs, ascending=False)
print("Insight 6: correlation with spam (strongest first):")
print(spam_corr.round(2))
''')

md("## Chart 7: Enron-Spam emails per year")
code(r'''
dated = df[(df["source"] == "enron_spam") & df["date"].notna()].copy()
dated["year"] = dated["date"].dt.year
yearly = dated.groupby(["year", "label"]).size().unstack(fill_value=0)
ax = yearly.plot(kind="bar", stacked=True, figsize=(9, 4.5), color={"ham": "tab:green", "spam": "tab:red"})
ax.set_title("Chart 7: Enron-Spam emails per year")
ax.set_xlabel("Year")
ax.set_ylabel("Number of emails")
plt.tight_layout()
plt.savefig(FIG / "07_emails_per_year.png", dpi=150)
plt.show()
yearly["spam_pct"] = (yearly["spam"] / (yearly["spam"] + yearly["ham"]) * 100).round(1)
print("Insight 7:")
print(yearly)
''')

md("## Chart 8: Median length per group")
code(r'''
group_med = df.groupby("group")["text_words"].median().sort_values()
ax = group_med.plot(kind="barh", figsize=(8, 4.5), color="tab:blue")
ax.set_title("Chart 8: Median email length by group")
ax.set_xlabel("Median words")
ax.set_ylabel("Group")
plt.tight_layout()
plt.savefig(FIG / "08_group_length.png", dpi=150)
plt.show()
print("Insight 8: median words per group:")
print(group_med)
''')

md("## Summary of key numbers")
code(r'''
print("Total emails:", len(df))
print("Spam share:", round(df["is_spam"].mean() * 100, 1), "%")
print("Very short emails flagged:", int(df["is_very_short"].sum()))
print("Long-email outliers flagged:", int(df["is_long_outlier"].sum()))
print("Emails with missing subject:", int(df["missing_subject"].sum()))
print("Emails with missing body:", int(df["missing_body"].sum()))
''')

md("""
## Written insights
*(Add 4 to 5 sentences here in your own words after reading the outputs above. Cover: class balance, how spam differs from ham in length and style, which words stand out, and anything surprising or any risk for the model.)*
""")

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
Path("notebooks").mkdir(exist_ok=True)
nbformat.write(nb, "notebooks/day06_eda.ipynb")
print("Created notebooks/day06_eda.ipynb")
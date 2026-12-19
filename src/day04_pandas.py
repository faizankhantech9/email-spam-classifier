"""Day 4: load, merge and summarize the real email datasets with pandas."""
import pandas as pd

from load_data import load_enron, load_spamassassin

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def main():
    # ---------- Load two tables ----------
    enron = load_enron()
    sa = load_spamassassin()
    print(f"\nTable 1 (Enron-Spam): {enron.shape[0]} rows")
    print(f"Table 2 (SpamAssassin): {sa.shape[0]} rows")

    # ---------- Stack them into one table ----------
    emails = pd.concat([enron, sa], ignore_index=True)

    # ---------- Merge with two small lookup tables ----------
    sources = pd.DataFrame({
        "source": ["enron_spam", "spamassassin"],
        "access": ["Hugging Face CSV (SetFit/enron_spam)", "Apache public corpus archives"],
    })
    group_info = pd.DataFrame({
        "group": ["enron_ham", "enron_spam", "easy_ham", "easy_ham_2", "hard_ham", "spam", "spam_2"],
        "group_description": [
            "Enron-Spam non-spam", "Enron-Spam spam",
            "Non-spam, easy to separate", "Non-spam, easy (newer set)",
            "Non-spam that looks like spam (HTML, colours)", "Spam", "Spam (newer set)",
        ],
    })
    emails = emails.merge(sources, on="source", how="left")
    emails = emails.merge(group_info, on="group", how="left")
    print(f"\nRows without a group description after merge: {emails['group_description'].isna().sum()}")

    # ---------- Add useful columns ----------
    emails["body_words"] = emails["body"].str.split().str.len()
    emails["subject_words"] = emails["subject"].str.split().str.len()
    emails["has_exclamation"] = emails["body"].str.contains("!", regex=False)

    print("\n--- Combined table ---")
    print(emails[["source", "group", "subject", "label", "body_words"]].head())
    print(f"Shape: {emails.shape}")

    # ---------- Grouped summaries ----------
    counts = pd.crosstab(emails["source"], emails["label"], margins=True)
    print("\n1) Emails per source and label")
    print(counts)

    spam_rate = emails.groupby("source")["label"].apply(lambda s: (s == "spam").mean() * 100).round(1)
    print("\n2) Spam percentage per source")
    print(spam_rate)

    length_stats = emails.groupby(["source", "label"])["body_words"].agg(
        ["count", "mean", "median", "max"]).round(1)
    print("\n3) Body length in words, by source and label")
    print(length_stats)

    group_stats = emails.groupby("group").agg(
        emails=("doc_id", "count"),
        avg_words=("body_words", "mean"),
        exclamation_pct=("has_exclamation", lambda s: s.mean() * 100),
    ).round(1)
    print("\n4) Per group")
    print(group_stats)

    empty = emails.assign(
        empty_subject=emails["subject"].str.strip().eq(""),
        empty_body=emails["body"].str.strip().eq(""),
    ).groupby("source")[["empty_subject", "empty_body"]].sum()
    print("\n5) Missing or empty fields")
    print(empty)

    dated = emails[(emails["source"] == "enron_spam")].dropna(subset=["date"]).copy()
    dated["year"] = dated["date"].dt.year
    yearly = dated.pivot_table(index="year", columns="label", values="doc_id",
                               aggfunc="count", fill_value=0)
    yearly["spam_pct"] = (yearly["spam"] / (yearly["spam"] + yearly["ham"]) * 100).round(1)
    print("\n6) Enron-Spam emails per year (pivot table)")
    print(yearly)

    # ---------- Save results ----------
    counts.to_csv("reports/day04_counts_by_source_label.csv")
    length_stats.to_csv("reports/day04_length_stats.csv")
    group_stats.to_csv("reports/day04_group_stats.csv")
    yearly.to_csv("reports/day04_enron_yearly.csv")
    emails.to_csv("data/processed/emails_combined.csv", index=False)
    print("\nSaved summaries to reports/ and the combined table to data/processed/")


if __name__ == "__main__":
    main()
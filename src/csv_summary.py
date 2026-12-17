"""Day 2: modular CSV parser and summary metrics for the email dataset."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

STOPWORDS = {"the", "a", "an", "is", "are", "to", "and", "of", "in", "on", "for",
             "you", "your", "i", "me", "it", "this", "that", "be", "we", "can",
             "if", "or", "at", "has", "have", "with", "all", "please", "let"}


class EmailDataset:
    """Loads a CSV of emails and exposes simple analysis helpers."""

    def __init__(self, path):
        self.path = Path(path)
        self.rows = []

    def load(self):
        with open(self.path, newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        return self

    def __len__(self):
        return len(self.rows)


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def word_count(text):
    return len(tokenize(text))


def label_distribution(rows):
    return dict(Counter(r["label"] for r in rows))


def category_distribution(rows):
    return dict(Counter(r["category"] for r in rows))


def average_word_count(rows):
    counts = [word_count(r["body"]) for r in rows]
    return round(sum(counts) / len(counts), 2) if counts else 0


def average_word_count_by_label(rows):
    labels = {r["label"] for r in rows}
    return {
        label: average_word_count([r for r in rows if r["label"] == label])
        for label in labels
    }


def longest_email(rows):
    return max(rows, key=lambda r: word_count(r["body"]))


def top_words(rows, n=5):
    words = [w for r in rows for w in tokenize(r["body"]) if w not in STOPWORDS]
    return Counter(words).most_common(n)


def exclamation_rate(rows):
    flagged = [r for r in rows if "!" in r["body"]]
    return round(len(flagged) / len(rows) * 100, 1) if rows else 0


def build_summary(rows):
    spam_rows = [r for r in rows if r["label"] == "spam"]
    return {
        "total_emails": len(rows),
        "label_distribution": label_distribution(rows),
        "spam_percentage": round(len(spam_rows) / len(rows) * 100, 1),
        "category_distribution": category_distribution(rows),
        "avg_word_count": average_word_count(rows),
        "avg_word_count_by_label": average_word_count_by_label(rows),
        "longest_email_subject": longest_email(rows)["subject"],
        "top_words_overall": top_words(rows),
        "top_words_spam": top_words(spam_rows),
        "emails_with_exclamation_pct": exclamation_rate(rows),
    }


def save_summary(summary, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/emails_sample.csv"
    dataset = EmailDataset(csv_path).load()
    summary = build_summary(dataset.rows)

    print(f"Loaded {len(dataset)} emails from {csv_path}\n")
    for key, value in summary.items():
        print(f"{key}: {value}")

    save_summary(summary, "data/summary.json")
    print("\nSummary saved to data/summary.json")


if __name__ == "__main__":
    main()
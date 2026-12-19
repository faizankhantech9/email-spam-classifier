"""Day 5: clean the combined email table and document every decision."""
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

IN_PATH = Path("data/processed/emails_combined.csv")
OUT_PATH = Path("data/processed/emails_clean.csv")
LOG_PATH = Path("reports/day05_cleaning_log.md")
MAX_CHARS = 5000   # keeps memory use low on a 4 GB laptop
SHORT_LIMIT = 3    # emails with fewer words than this are flagged

STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.I | re.S)
TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://|www\.)\S+", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
SPACE_RE = re.compile(r"\s+")

log = []


def note(text=""):
    print(text)
    log.append(text)


def clean_text(text):
    """Remove HTML, replace URLs and email addresses with tokens, tidy spaces."""
    text = STYLE_RE.sub(" ", text)
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = URL_RE.sub(" URL ", text)
    text = EMAIL_RE.sub(" EMAILADDR ", text)
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def main():
    df = pd.read_csv(IN_PATH)
    start_rows = len(df)
    before = pd.crosstab(df["source"], df["label"])

    note("# Day 5 Cleaning Log\n")
    note("## 1. Starting point")
    note(f"- Rows loaded: {start_rows}")
    note(f"- Rows per source and label:\n```\n{before.to_string()}\n```\n")

    # ---------- 2. Data types ----------
    note("## 2. Data type conversion")
    df["subject"] = df["subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    missing_dates = df["date"].isna().sum()
    note("- subject and body: missing values filled with empty text, forced to string type")
    note("- date: converted to datetime; unparseable dates left as missing")
    note(f"- Missing dates: {missing_dates} ({missing_dates / len(df) * 100:.1f}%). "
         "Decision: NOT imputed, because date is not used as a model feature.\n")

    # ---------- 3. Text cleaning ----------
    note("## 3. Text cleaning")
    df["subject_clean"] = df["subject"].map(clean_text)
    df["body_clean"] = df["body"].map(clean_text)
    note("- Removed HTML tags, scripts and styles; decoded HTML entities")
    note("- Replaced web links with the token URL and email addresses with EMAILADDR "
         "(links are a spam signal, so the token is kept instead of deleting them)")
    note("- Collapsed repeated whitespace\n")

    # ---------- 4. Missing / empty values ----------
    note("## 4. Missing and empty values")
    df["missing_subject"] = df["subject_clean"].eq("")
    df["missing_body"] = df["body_clean"].eq("")
    no_content = df["missing_subject"] & df["missing_body"]
    note(f"- Empty subject after cleaning: {df['missing_subject'].sum()}")
    note(f"- Empty body after cleaning: {df['missing_body'].sum()}")
    note(f"- Both empty: {no_content.sum()}")
    note("- Decision: rows with BOTH empty are dropped (no content to learn from).")
    note("- Decision: rows with only one empty field are kept and flagged "
         "(missing_subject / missing_body); the other field still carries information.")
    df = df[~no_content].copy()

    df["text"] = (df["subject_clean"] + " " + df["body_clean"]).str.strip()
    too_long = (df["text"].str.len() > MAX_CHARS).sum()
    df["text"] = df["text"].str.slice(0, MAX_CHARS)
    note(f"- Combined subject + body into one text column; truncated {too_long} texts "
         f"to {MAX_CHARS} characters to keep memory use low\n")

    # ---------- 5. Duplicates ----------
    note("## 5. Duplicates")
    df["text_key"] = pd.util.hash_pandas_object(df["text"].str.lower(), index=False)
    cross_source = (df.groupby("text_key")["source"].nunique() > 1).sum()
    note(f"- Texts that appear in BOTH datasets: {cross_source}")

    label_counts = df.groupby("text_key")["label"].nunique()
    conflict_keys = label_counts[label_counts > 1].index
    conflict_rows = df["text_key"].isin(conflict_keys).sum()
    df = df[~df["text_key"].isin(conflict_keys)]
    note(f"- Same text with conflicting labels (spam and ham): {conflict_rows} rows removed "
         "(label noise would confuse the model)")

    dup_mask = df.duplicated(subset="text_key", keep="first")
    note(f"- Exact duplicate texts removed (first copy kept): {dup_mask.sum()} "
         f"{df[dup_mask]['label'].value_counts().to_dict()}")
    note("- Why: duplicates make results look better than they are, because the same "
         "email can land in both the training and test sets.\n")
    df = df[~dup_mask].copy()

    # ---------- 6. Outliers ----------
    note("## 6. Outlier detection on email length (words)")
    df["text_words"] = df["text"].str.split().str.len()
    q1, q3 = df["text_words"].quantile([0.25, 0.75])
    upper = q3 + 1.5 * (q3 - q1)
    iqr_out = df["text_words"] > upper
    log_words = np.log1p(df["text_words"])
    z = (log_words - log_words.mean()) / log_words.std()
    z_out = z.abs() > 3
    short = df["text_words"] < SHORT_LIMIT

    note(f"- Q1 = {q1:.0f} words, Q3 = {q3:.0f} words, IQR upper fence = {upper:.0f} words")
    note(f"- Long emails flagged by IQR: {iqr_out.sum()} {df.loc[iqr_out, 'label'].value_counts().to_dict()}")
    note(f"- Emails flagged by Z-score (|z| > 3 on log of word count): {z_out.sum()}")
    note(f"- Very short emails (under {SHORT_LIMIT} words): {short.sum()}")
    if iqr_out.sum() > 0:
        spam_pct = (df.loc[iqr_out, "label"] == "spam").mean() * 100
        note(f"- Spam share among IQR-long emails: {spam_pct:.1f}%")
    note("- Decision: outliers are NOT deleted. Long newsletters and very short messages "
         "are real emails, and length itself may help the model.")
    note("- Decision: added words_capped (word count capped at the IQR fence) for any "
         "numeric use, plus flags is_long_outlier and is_very_short.")
    note("- Decision: texts were already truncated to the character limit above, "
         "which limits the effect of extremely long emails.\n")
    df["words_capped"] = df["text_words"].clip(upper=upper)
    df["is_long_outlier"] = iqr_out
    df["is_very_short"] = short

    # ---------- 7. Save ----------
    keep = ["source", "doc_id", "group", "label", "date", "subject_clean", "body_clean",
            "text", "text_words", "words_capped", "missing_subject", "missing_body",
            "is_long_outlier", "is_very_short"]
    out = df[keep].rename(columns={"subject_clean": "subject", "body_clean": "body"})
    out.to_csv(OUT_PATH, index=False)

    after = pd.crosstab(out["source"], out["label"])
    note("## 7. Result")
    note(f"- Rows: {start_rows} before, {len(out)} after ({start_rows - len(out)} removed)")
    note(f"- Rows per source and label after cleaning:\n```\n{after.to_string()}\n```")
    note(f"- Spam share after cleaning: {(out['label'] == 'spam').mean() * 100:.1f}%")

    pd.concat({"before": before, "after": after}, axis=1).to_csv("reports/day05_before_after.csv")
    LOG_PATH.write_text("\n".join(log), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}, {LOG_PATH} and reports/day05_before_after.csv")


if __name__ == "__main__":
    main()
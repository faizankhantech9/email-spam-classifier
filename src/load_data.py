"""Day 4: turn the two raw datasets into clean pandas tables with the same columns."""
import email
import email.policy
import tarfile
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
COLUMNS = ["source", "doc_id", "group", "subject", "body", "label", "date"]


def load_enron(path=RAW_DIR / "enron_spam_data.csv"):
    """Table 1: Enron-Spam, already a CSV."""
    df = pd.read_csv(path)
    df = df.rename(columns={
        "Message ID": "doc_id", "Subject": "subject", "Message": "body",
        "Spam/Ham": "label", "Date": "date",
    })
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["doc_id"] = df["doc_id"].astype(str)
    df["source"] = "enron_spam"
    df["group"] = "enron_" + df["label"]
    return df[COLUMNS]


def _extract_body(msg):
    try:
        part = msg.get_body(preferencelist=("plain", "html"))
        if part is not None:
            return part.get_content()
    except Exception:
        pass
    try:
        payload = msg.get_payload(decode=True)
        if payload:
            return payload.decode("utf-8", errors="ignore")
    except Exception:
        pass
    return ""


def load_spamassassin(raw_dir=RAW_DIR):
    """Table 2: SpamAssassin, read from .tar.bz2 files of raw emails."""
    rows, skipped = [], 0
    for archive in sorted(Path(raw_dir).glob("*.tar.bz2")):
        with tarfile.open(archive, "r:bz2") as tar:
            for member in tar:
                if not member.isfile() or member.name.endswith("cmds"):
                    continue
                raw = tar.extractfile(member).read()
                group = member.name.split("/")[0]
                try:
                    msg = email.message_from_bytes(raw, policy=email.policy.default)
                    rows.append({
                        "source": "spamassassin",
                        "doc_id": f"{archive.name}:{member.name}",
                        "group": group,
                        "subject": str(msg["subject"] or ""),
                        "body": str(_extract_body(msg)),
                        "label": "ham" if "ham" in group else "spam",
                        "date": str(msg["date"] or ""),
                    })
                except Exception:
                    skipped += 1
    print(f"SpamAssassin: parsed {len(rows)} emails, skipped {skipped} unreadable ones")
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True, format="mixed")
    df["date"] = df["date"].dt.tz_localize(None)
    return df
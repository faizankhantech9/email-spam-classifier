"""Day 4: download the real email datasets into data/raw/ (free, no account needed)."""
import urllib.request
from pathlib import Path

RAW_DIR = Path("data/raw")

ENRON_URL = "https://huggingface.co/datasets/SetFit/enron_spam/resolve/main/enron_spam_data.csv"
SA_BASE = "https://spamassassin.apache.org/old/publiccorpus/"
SA_FILES = [
    "20021010_easy_ham.tar.bz2",
    "20021010_hard_ham.tar.bz2",
    "20021010_spam.tar.bz2",
    "20030228_easy_ham.tar.bz2",
    "20030228_easy_ham_2.tar.bz2",
    "20030228_hard_ham.tar.bz2",
    "20030228_spam.tar.bz2",
    "20030228_spam_2.tar.bz2",
    "20050311_spam_2.tar.bz2",
]


def download(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already have {dest.name}, skipping")
        return
    print(f"Downloading {dest.name} ...")
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as response, open(part, "wb") as f:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    part.rename(dest)
    print(f"  saved {dest.stat().st_size / 1_000_000:.1f} MB")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download(ENRON_URL, RAW_DIR / "enron_spam_data.csv")
    for name in SA_FILES:
        download(SA_BASE + name, RAW_DIR / name)
    print("\nAll downloads finished.")


if __name__ == "__main__":
    main()
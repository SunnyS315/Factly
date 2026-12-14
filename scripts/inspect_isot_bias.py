
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw" / "isot"
OUT = ROOT / "reports" / "isot"

fake = pd.read_csv(RAW / "Fake.csv")
real = pd.read_csv(RAW / "True.csv")

def normalize(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()

print("========== DATE FORMAT DIAGNOSTIC ==========")

for name, df in [("FAKE", fake), ("REAL", real)]:
    dates = df["date"].dropna().astype(str).str.strip()
    parsed = pd.to_datetime(dates, errors="coerce")

    print(f"\n{name}")
    print("Total date values:", len(dates))
    print("Successfully parsed:", parsed.notna().sum())
    print("Unparsed:", parsed.isna().sum())
    print("Sample original dates:")
    print(dates.head(12).to_list())

print("\n========== CROSS-SPLIT TITLE OVERLAPS ==========")

splits = {}

for name in ["train", "validation", "test"]:
    df = pd.read_csv(ROOT / "datasets" / "processed" / "isot" / f"{name}.csv")
    df["title_key"] = df["input_text"].str.split("\n").str[0].map(normalize)
    splits[name] = df

pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]

for a, b in pairs:
    left = splits[a].drop_duplicates("title_key").set_index("title_key")
    right = splits[b].drop_duplicates("title_key").set_index("title_key")

    common = left.index.intersection(right.index)

    print(f"\n{a} vs {b}: {len(common)} overlapping titles")

    for title in list(common)[:15]:
        row_a = left.loc[title]
        row_b = right.loc[title]

        print({
            "title": title[:160],
            "label_in_" + a: int(row_a["label"]),
            "label_in_" + b: int(row_b["label"])
        })

print("\nDiagnostic completed.")

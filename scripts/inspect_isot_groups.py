
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw" / "isot"
PROCESSED = ROOT / "datasets" / "processed" / "isot"
OUT = ROOT / "reports" / "isot"

def normalize(value):
    return re.sub(r"\s+", " ", str(value).lower()).strip()

# 1. Inspect unparsed Fake dates
fake = pd.read_csv(RAW / "Fake.csv")
real = pd.read_csv(RAW / "True.csv")

fake_dates = fake["date"].dropna().astype(str).str.strip()
parsed = pd.to_datetime(fake_dates, errors="coerce")

print("========== UNPARSED FAKE DATE EXAMPLES ==========")
print(parsed.isna().sum(), "unparsed dates")

print(fake_dates[parsed.isna()].head(30).to_string(index=False))

# 2. Load all processed splits
frames = []

for split in ["train", "validation", "test"]:
    df = pd.read_csv(PROCESSED / f"{split}.csv").fillna("")
    df["split"] = split
    df["title"] = df["input_text"].astype(str).str.split("\n").str[0]
    df["title_key"] = df["title"].map(normalize)
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# Avoid grouping empty titles together
data.loc[data["title_key"] == "", "title_key"] = [
    f"empty_title_{i}" for i in data.index[data["title_key"] == ""]
]

# 3. Count title groups and conflicting labels
groups = data.groupby("title_key").agg(
    records=("label", "size"),
    unique_labels=("label", "nunique"),
    splits=("split", lambda x: ",".join(sorted(set(x))))
)

repeated = groups[groups["records"] > 1]
conflicts = groups[groups["unique_labels"] > 1]

print("\n========== TITLE GROUP AUDIT ==========")
print("Total records:", len(data))
print("Unique title groups:", len(groups))
print("Repeated title groups:", len(repeated))
print("Records in repeated groups:", repeated["records"].sum())
print("Groups with conflicting labels:", len(conflicts))

print("\nRepeated title groups across splits:")
print(repeated["splits"].value_counts().to_string())

print("\nConflicting title examples:")
print(conflicts.head(20).to_string())

repeated.to_csv(OUT / "repeated_title_groups.csv")
conflicts.to_csv(OUT / "conflicting_title_groups.csv")

print("\nReports saved to:", OUT)

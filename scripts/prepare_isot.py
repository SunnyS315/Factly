
from pathlib import Path
import re
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw" / "isot"
OUT = ROOT / "datasets" / "processed" / "isot"
OUT.mkdir(parents=True, exist_ok=True)

# Load original files; never modify them
fake = pd.read_csv(RAW / "Fake.csv")
real = pd.read_csv(RAW / "True.csv")

fake["label"] = 0
real["label"] = 1

df = pd.concat([fake, real], ignore_index=True)
df = df.fillna({"title": "", "text": "", "subject": "", "date": ""})

# Remove records without usable article text
df["title"] = df["title"].astype(str).str.strip()
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"].str.len() > 0].copy()

# Normalize text for duplicate detection
def normalize(value):
    value = value.lower()
    return re.sub(r"\s+", " ", value).strip()

df["dedup_key"] = (
    df["title"].map(normalize) + " " + df["text"].map(normalize)
)

# Remove records whose identical content has conflicting labels
conflict_keys = (
    df.groupby("dedup_key")["label"].nunique()
    .loc[lambda x: x > 1].index
)
df = df[~df["dedup_key"].isin(conflict_keys)].copy()

# Remove duplicate articles
df = df.drop_duplicates(subset="dedup_key", keep="first")

# Model input: title + article body. Exclude subject/date from model input.
df["input_text"] = (
    df["title"] + "\n" + df["text"]
).str.strip()

# Stratified 80/10/10 split
train, temp = train_test_split(
    df, test_size=0.20, random_state=42, stratify=df["label"]
)
val, test = train_test_split(
    temp, test_size=0.50, random_state=42, stratify=temp["label"]
)

columns = ["input_text", "label"]

train[columns].to_csv(OUT / "train.csv", index=False)
val[columns].to_csv(OUT / "validation.csv", index=False)
test[columns].to_csv(OUT / "test.csv", index=False)

print("ISOT preparation complete")
print("Conflicting-content records removed:", len(conflict_keys))
print("Final unique articles:", len(df))
print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))
print("\nTraining label distribution:")
print(train["label"].value_counts().sort_index())
print("\nSaved to:", OUT)


from pathlib import Path
import pandas as pd
import re
import unicodedata
import json

BASE = Path("datasets/raw/x_fact")
OUT = Path("datasets/processed/x_fact")
REPORT = Path("reports/xfact")

OUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "dev", "test", "ood", "zeroshot"]

def normalize_claim(value):
    text = unicodedata.normalize("NFKC", str(value))
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Load original splits without modifying them
data = {}

for split in SPLITS:
    path = BASE / f"{split}.parquet"
    df = pd.read_parquet(path)
    df["normalized_claim"] = df["claim"].apply(normalize_claim)
    data[split] = df
    print(f"Loaded {split}: {len(df)} records")

# Collect every claim in evaluation splits
evaluation_claims = set()

for split in ["dev", "test", "ood", "zeroshot"]:
    evaluation_claims.update(data[split]["normalized_claim"])

# Identify training records overlapping evaluation data
train = data["train"].copy()

leakage_mask = train["normalized_claim"].isin(evaluation_claims)

excluded = train[leakage_mask].copy()
clean_train = train[~leakage_mask].copy()

# Remove duplicate claims within remaining training data
internal_duplicates = clean_train[
    clean_train.duplicated("normalized_claim", keep="first")
].copy()

clean_train = clean_train.drop_duplicates(
    subset="normalized_claim",
    keep="first"
)

# Save processed training data
clean_train = clean_train.drop(columns=["normalized_claim"])
clean_train.to_parquet(
    OUT / "train_leakage_controlled.parquet",
    index=False
)

# Save excluded records for reproducibility
excluded.to_csv(
    REPORT / "excluded_training_overlaps.csv",
    index=False
)

internal_duplicates.to_csv(
    REPORT / "training_internal_duplicates.csv",
    index=False
)

# Preserve all official evaluation splits unchanged
for split in ["dev", "test", "ood", "zeroshot"]:
    data[split].drop(columns=["normalized_claim"]).to_parquet(
        OUT / f"{split}_original.parquet",
        index=False
    )

# Generate summary
summary = {
    "original_train_records": len(train),
    "excluded_training_overlaps": len(excluded),
    "removed_internal_training_duplicates": len(internal_duplicates),
    "final_training_records": len(clean_train),
    "evaluation_records_preserved": {
        split: len(data[split])
        for split in ["dev", "test", "ood", "zeroshot"]
    },
    "original_labels_preserved": True,
    "original_files_modified": False
}

with open(REPORT / "preparation_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 60)
print("X-FACT PREPARATION COMPLETED")
print("=" * 60)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nProcessed files:", OUT)
print("Audit reports:", REPORT)

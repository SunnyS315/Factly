
from pathlib import Path
import pandas as pd
import re
import unicodedata
from itertools import combinations

folder = Path("datasets/raw/x_fact")

splits = {}

def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text

for file in folder.glob("*.parquet"):
    df = pd.read_parquet(file)

    df["normalized_claim"] = df["claim"].apply(normalize)
    splits[file.stem] = set(df["normalized_claim"])

print("\n" + "=" * 65)
print("X-FACT CROSS-SPLIT LEAKAGE AUDIT")
print("=" * 65)

for split_a, split_b in combinations(splits, 2):
    overlap = splits[split_a] & splits[split_b]

    print(
        f"{split_a.upper():10} vs "
        f"{split_b.upper():10}: "
        f"{len(overlap)} overlapping claims"
    )

print("\nAudit completed.")


from pathlib import Path
import pandas as pd
import re
import unicodedata
from itertools import combinations

DATA_DIR = Path("datasets/raw/x_fact")

SPLITS = ["train", "dev", "test", "ood", "zeroshot"]

def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

data = {}

for split in SPLITS:
    df = pd.read_parquet(DATA_DIR / f"{split}.parquet")
    df["normalized_claim"] = df["claim"].apply(normalize)
    data[split] = df

print("\n" + "=" * 70)
print("X-FACT CROSS-SPLIT DUPLICATE DETAILS")
print("=" * 70)

output_dir = Path("reports/xfact")
output_dir.mkdir(parents=True, exist_ok=True)

all_overlaps = []

for a, b in combinations(SPLITS, 2):
    left = data[a]
    right = data[b]

    overlap = set(left["normalized_claim"]) & set(
        right["normalized_claim"]
    )

    if not overlap:
        continue

    print(f"\n{a.upper()} vs {b.upper()}: {len(overlap)} overlaps")

    for claim in sorted(overlap):
        row_a = left[left["normalized_claim"] == claim].iloc[0]
        row_b = right[right["normalized_claim"] == claim].iloc[0]

        print("-" * 60)
        print("Claim:", claim[:400])
        print(f"{a}: language={row_a['language']}, label={row_a['label']}")
        print(f"{b}: language={row_b['language']}, label={row_b['label']}")

        all_overlaps.append({
            "split_1": a,
            "split_2": b,
            "claim": claim,
            "language_1": row_a["language"],
            "language_2": row_b["language"],
            "label_1": row_a["label"],
            "label_2": row_b["label"]
        })

report = pd.DataFrame(all_overlaps)
report.to_csv(output_dir / "cross_split_duplicates.csv", index=False)

print("\n" + "=" * 70)
print("Saved: reports/xfact/cross_split_duplicates.csv")
print("Total pairwise overlap records:", len(report))

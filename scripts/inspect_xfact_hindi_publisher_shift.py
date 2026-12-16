
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "processed" / "x_fact"

FILES = {
    "train": "train_leakage_controlled.parquet",
    "validation": "dev_original.parquet",
    "test": "test_original.parquet",
    "ood": "ood_original.parquet",
}

frames = []

for split, filename in FILES.items():
    df = pd.read_parquet(DATA / filename)

    hindi = df[df["language"].astype(str) == "hi"].copy()
    hindi["split"] = split
    frames.append(hindi)

all_hindi = pd.concat(frames, ignore_index=True)

print("\n========== HINDI PUBLISHER DISTRIBUTION ==========")

if "site" in all_hindi.columns:
    for split in FILES:
        subset = all_hindi[all_hindi["split"] == split]
        print(f"\n--- {split.upper()} ---")
        print(subset["site"].fillna("MISSING").value_counts().head(20).to_string())

    print("\n========== PUBLISHER OVERLAP ==========")
    publisher_sets = {
        split: set(
            all_hindi.loc[all_hindi["split"] == split, "site"]
            .dropna().astype(str).str.lower().str.strip()
        )
        for split in FILES
    }

    for split in ["validation", "test", "ood"]:
        overlap = publisher_sets["train"] & publisher_sets[split]
        unseen = publisher_sets[split] - publisher_sets["train"]

        print(f"\n{split.upper()}")
        print("Publishers shared with training:", sorted(overlap))
        print("Publishers absent from training:", sorted(unseen))

    print("\n========== HINDI LABELS BY PUBLISHER ==========")
    print(pd.crosstab(
        [all_hindi["split"], all_hindi["site"]],
        all_hindi["label"],
        dropna=False
    ).to_string())
else:
    print("No site column available.")

print("\n========== DATE COVERAGE ==========")

for col in ["claimDate", "reviewDate"]:
    if col in all_hindi.columns:
        print(f"\n{col}")
        dates = pd.to_datetime(all_hindi[col], errors="coerce")
        print("Earliest:", dates.min())
        print("Latest:", dates.max())

print("\nPublisher shift inspection completed.")

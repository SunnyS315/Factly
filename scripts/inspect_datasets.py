
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

# -------------------------
# ISOT DATASET
# -------------------------

print("\n========== ISOT DATASET ==========")

fake = pd.read_csv(BASE / "datasets/raw/isot/Fake.csv")
real = pd.read_csv(BASE / "datasets/raw/isot/True.csv")

print("\nFake news shape:", fake.shape)
print("Real news shape:", real.shape)

print("\nColumns:", fake.columns.tolist())
print("\nFake sample:")
print(fake.head(2).to_string())

print("\nReal sample:")
print(real.head(2).to_string())

print("\nFake missing values:")
print(fake.isnull().sum())

print("\nReal missing values:")
print(real.isnull().sum())

print("\nDuplicate fake articles:", fake.duplicated().sum())
print("Duplicate real articles:", real.duplicated().sum())


# -------------------------
# LIAR DATASET
# -------------------------

print("\n========== LIAR DATASET ==========")

liar_dir = BASE / "datasets/raw/liar"

for split in ["train", "valid", "test"]:
    df = pd.read_csv(
        liar_dir / f"{split}.tsv",
        sep="\t",
        header=None
    )

    print(f"\n{split.upper()} shape:", df.shape)

    print("First two rows:")
    print(df.head(2).to_string(index=False))

    print("\nLabel distribution:")
    print(df.iloc[:, 1].value_counts(dropna=False))

print("\nDataset inspection completed.")

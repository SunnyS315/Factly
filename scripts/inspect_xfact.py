
from pathlib import Path
import pandas as pd

folder = Path("datasets/raw/x_fact")

for file in sorted(folder.glob("*.parquet")):
    df = pd.read_parquet(file)

    print("\n" + "=" * 65)
    print(f"SPLIT: {file.stem.upper()}")
    print("=" * 65)

    print("Total records:", len(df))
    print("Columns:", len(df.columns))

    print("\nLanguage distribution:")
    print(df["language"].value_counts(dropna=False).to_string())

    print("\nLabel distribution:")
    print(df["label"].value_counts(dropna=False).to_string())

    print("\nMissing values:")
    print(df[["claim", "language", "label"]].isna().sum().to_string())

    print("\nDuplicate claims:", df["claim"].duplicated().sum())

    print("\nSample claims:")
    for claim in df["claim"].dropna().head(2):
        print("-", str(claim)[:200])

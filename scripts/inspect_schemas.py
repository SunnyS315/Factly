
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def inspect_csv(folder, pattern):
    for path in folder.glob(pattern):
        try:
            df = pd.read_csv(path, nrows=2)
            print(f"\nFILE: {path.relative_to(ROOT)}")
            print("Columns:", list(df.columns))
            print(df.head(1).to_string(index=False))
        except Exception as e:
            print(f"Could not read {path.name}: {e}")

def inspect_tsv(folder):
    for name in ["train.tsv", "valid.tsv", "test.tsv"]:
        path = folder / name
        if path.exists():
            df = pd.read_csv(path, sep="\t", header=None, nrows=2)
            print(f"\nFILE: {name}")
            print("Number of columns:", len(df.columns))
            print(df.head(1).to_string(index=False, header=False))

def inspect_parquet(folder):
    if not folder.exists():
        print("X-FACT folder not found:", folder)
        return

    for path in folder.rglob("*.parquet"):
        try:
            df = pd.read_parquet(path)
            print(f"\nFILE: {path.relative_to(ROOT)}")
            print("Shape:", df.shape)
            print("Columns:", list(df.columns))
            print(df.head(1).to_string(index=False))
        except Exception as e:
            print(f"Could not read {path.name}: {e}")

print("\n========== ISOT ==========")
inspect_csv(ROOT / "datasets/processed/isot", "*.csv")

print("\n========== LIAR ==========")
inspect_tsv(ROOT / "datasets/raw/liar")

print("\n========== X-FACT ==========")
inspect_parquet(ROOT / "datasets/processed/xfact")

print("\n========== INSPECTION COMPLETE ==========")

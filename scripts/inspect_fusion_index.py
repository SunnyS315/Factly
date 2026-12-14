
import pandas as pd
from pathlib import Path

path = Path("datasets/processed/fusion/fusion_index.csv")

df = pd.read_csv(path)

print("Columns:", df.columns.tolist())
print("\nTotal records:", len(df))
print("\nDataset counts:")
print(df["dataset"].value_counts())

print("\nSample GossipCop records:")
print(df[df["dataset"] == "gossipcop"].head(3).to_string(index=False))

print("\nSample PolitiFact records:")
print(df[df["dataset"] == "politifact"].head(3).to_string(index=False))

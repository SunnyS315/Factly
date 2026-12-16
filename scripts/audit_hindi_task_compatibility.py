
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

sifting_path = ROOT / "datasets/external/sifting_truth/DATASET.csv"
pred_path = ROOT / "results/xfact_hindi_audit/hindi_predictions.csv"

sifting = pd.read_csv(sifting_path)
xfact = pd.read_csv(pred_path)

def inspect_dataset(name, df):
    print(f"\n{'=' * 65}\n{name}")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    candidates = [
        c for c in df.columns
        if any(k in c.lower() for k in
               ["claim", "text", "article", "title", "description", "news"])
    ]

    for col in candidates:
        values = df[col].dropna().astype(str)
        lengths = values.str.len()

        if len(lengths):
            print(f"\n{col}:")
            print("  Non-empty:", len(values))
            print("  Length median:", round(lengths.median(), 1))
            print("  Length mean:", round(lengths.mean(), 1))
            print("  Length min/max:", lengths.min(), "/", lengths.max())

            for sample in values.head(2):
                print("  Sample:", sample[:350].replace("\n", " "))

inspect_dataset("SIFTING TRUTH", sifting)
inspect_dataset("X-FACT HINDI PREDICTIONS", xfact)

print("\nSifting Truth labels:")
print(sifting["Results"].value_counts(dropna=False))

print("\nSifting Truth publisher-label distribution:")
print(pd.crosstab(sifting["Article_url"].str.extract(
    r"https?://(?:www\.)?([^/]+)")[0], sifting["Results"]))

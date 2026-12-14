from datasets import load_dataset
from pathlib import Path

output = Path("datasets/raw/x_fact")
output.mkdir(parents=True, exist_ok=True)

print("Downloading X-FACT...")
data = load_dataset("utahnlp/x-fact", "all_languages")

for split, dataset in data.items():
    output_file = output / f"{split}.parquet"
    dataset.to_parquet(str(output_file))

    print(f"\n{split}: {len(dataset)} records")
    print("Columns:", dataset.column_names)
    print("Saved:", output_file)

print("\nX-FACT download completed successfully.")

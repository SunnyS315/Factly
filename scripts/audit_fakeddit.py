
from pathlib import Path
import pandas as pd

ROOT = Path("datasets/raw/fakeddit")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

TABULAR_EXTENSIONS = {
    ".tsv", ".csv", ".parquet"
}


def main():
    print("\n========== FAKEDDIT DATASET AUDIT ==========\n")

    if not ROOT.exists():
        print(f"Dataset directory not found: {ROOT.resolve()}")
        print("Check the dataset location before proceeding.")
        return

    files = [p for p in ROOT.rglob("*") if p.is_file()]

    image_files = [
        p for p in files
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    tabular_files = [
        p for p in files
        if p.suffix.lower() in TABULAR_EXTENSIONS
    ]

    print(f"Total files: {len(files)}")
    print(f"Image files: {len(image_files)}")
    print(f"Tabular files: {len(tabular_files)}")

    print("\n---------- TABULAR FILES ----------")

    for file in tabular_files:
        print(f"\nFile: {file}")
        print(f"Size: {file.stat().st_size / (1024 * 1024):.2f} MB")

        try:
            if file.suffix.lower() == ".tsv":
                df = pd.read_csv(file, sep="\t", nrows=5)
            elif file.suffix.lower() == ".csv":
                df = pd.read_csv(file, nrows=5)
            else:
                df = pd.read_parquet(file).head(5)

            print("Columns:")
            print(list(df.columns))

            print("\nSample records:")
            print(df.head(3).to_string(index=False))

        except Exception as exc:
            print(f"Could not inspect file: {exc}")

    print("\n---------- IMAGE FILES ----------")

    for file in image_files[:10]:
        print(file)

    if len(image_files) > 10:
        print(f"... and {len(image_files) - 10} more images")

    print("\n========== AUDIT COMPLETE ==========")


if __name__ == "__main__":
    main()

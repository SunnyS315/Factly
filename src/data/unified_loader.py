
import pandas as pd

from src.data.isot_loader import load_isot
from src.data.liar_loader import load_liar
from src.data.xfact_loader import load_xfact


def load_dataset(dataset, split="train"):
    dataset = dataset.lower().strip()

    if dataset == "isot":
        return load_isot(split)

    elif dataset == "liar":
        return load_liar(split)

    elif dataset in ("xfact", "x_fact"):
        return load_xfact(split)

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def load_all(dataset, splits):
    frames = [
        load_dataset(dataset, split)
        for split in splits
    ]

    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    for dataset, split in [
        ("isot", "train"),
        ("liar", "train"),
        ("xfact", "train")
    ]:
        df = load_dataset(dataset, split)

        print(f"\n{'=' * 40}")
        print(f"Dataset: {dataset.upper()}")
        print("Records:", len(df))
        print("Columns:", list(df.columns))
        print("Task:", df["task_type"].iloc[0])
        print("Languages:", df["language"].nunique())
        print("Labels:")
        print(df["label"].value_counts().to_string())

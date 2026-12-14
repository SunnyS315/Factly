
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "processed" / "x_fact"

FILES = {
    "train": "train_leakage_controlled.parquet",
    "validation": "dev_original.parquet",
    "test": "test_original.parquet",
    "ood": "ood_original.parquet",
    "zeroshot": "zeroshot_original.parquet"
}

def load_xfact(split="train"):
    if split not in FILES:
        raise ValueError(f"Unknown X-FACT split: {split}")

    df = pd.read_parquet(DATA_DIR / FILES[split])

    df["sample_id"] = [
        f"xfact_{split}_{i}" for i in range(len(df))
    ]

    df["original_label"] = df["label"]
    df["text"] = df["claim"]

    df["label"] = (
        df["label"].astype(str).str.lower().str.strip()
    )

    df["language"] = df["language"].fillna("unknown")
    df["dataset"] = "X-FACT"
    df["task_type"] = "claim_verification"

    evidence_columns = [
        f"evidence_{i}" for i in range(1, 6)
    ]
    link_columns = [
        f"link_{i}" for i in range(1, 6)
    ]

    metadata_columns = [
        "site", "claimant", "claimDate", "reviewDate"
    ] + evidence_columns + link_columns

    available = [c for c in metadata_columns if c in df.columns]

    df["metadata"] = df[available].to_dict(orient="records")

    return df[[
        "sample_id", "text", "label", "original_label",
        "dataset", "task_type", "language", "metadata"
    ]]


from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "processed" / "isot"

def load_isot(split="train"):
    path = DATA_DIR / f"{split}.csv"
    df = pd.read_csv(path)

    df["sample_id"] = [
        f"isot_{split}_{i}" for i in range(len(df))
    ]
    df["original_label"] = df["label"]
    df["label"] = df["label"].map({0: "fake", 1: "real"})

    if df["label"].isna().any():
        raise ValueError("Unexpected ISOT label found.")

    df["dataset"] = "ISOT"
    df["task_type"] = "article_classification"
    df["language"] = "en"

    return df[[
        "sample_id", "input_text", "label",
        "original_label", "dataset", "task_type", "language"
    ]].rename(columns={"input_text": "text"})

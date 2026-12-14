
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "raw" / "liar"

COLUMNS = [
    "sample_id", "label", "statement", "subject",
    "speaker", "speaker_job_title", "state_info",
    "party_affiliation", "barely_true_counts",
    "false_counts", "half_true_counts",
    "mostly_true_counts", "pants_on_fire_counts",
    "context"
]

def load_liar(split="train"):
    filename = "valid.tsv" if split == "validation" else f"{split}.tsv"
    path = DATA_DIR / filename

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=COLUMNS,
        keep_default_na=False
    )

    df["original_label"] = df["label"]
    df["label"] = df["label"].str.lower().str.strip()

    df["text"] = df["statement"]
    df["dataset"] = "LIAR"
    df["task_type"] = "claim_verification"
    df["language"] = "en"

    df["metadata"] = df[[
        "subject", "speaker", "speaker_job_title",
        "state_info", "party_affiliation", "context",
        "barely_true_counts", "false_counts",
        "half_true_counts", "mostly_true_counts",
        "pants_on_fire_counts"
    ]].to_dict(orient="records")

    return df[[
        "sample_id", "text", "label", "original_label",
        "dataset", "task_type", "language", "metadata"
    ]]

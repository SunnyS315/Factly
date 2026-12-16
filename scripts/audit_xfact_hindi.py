
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "processed" / "x_fact"
MODEL_DIR = ROOT / "checkpoints" / "xfact_distilbert" / "best_model"
OUT_DIR = ROOT / "results" / "xfact_hindi_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "train": "train_leakage_controlled.parquet",
    "validation": "dev_original.parquet",
    "test": "test_original.parquet",
    "ood": "ood_original.parquet",
}

LABELS = [
    "false",
    "partly true/misleading",
    "true",
    "mostly true",
    "mostly false",
    "complicated/hard to categorise",
    "other",
]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
MAX_LENGTH = 256

print("Device:", DEVICE)
print("Loading existing X-FACT checkpoint...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR), local_files_only=True
)
model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_DIR), local_files_only=True
).to(DEVICE)
model.eval()

summary = {}
prediction_frames = []

for split, filename in FILES.items():
    path = DATA_DIR / filename
    df = pd.read_parquet(path)

    df["language"] = df["language"].fillna("unknown").astype(str)
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df["claim"] = df["claim"].fillna("").astype(str).str.strip()

    hindi = df[
        (df["language"] == "hi") &
        (df["claim"] != "") &
        (df["label"].isin(LABEL_TO_ID))
    ].copy().reset_index(drop=True)

    print(f"\n{'=' * 55}")
    print(f"{split.upper()} — Hindi records: {len(hindi)}")

    distribution = hindi["label"].value_counts().to_dict()
    print("Label distribution:")
    print(distribution)

    summary[split] = {
        "records": len(hindi),
        "label_distribution": distribution,
    }

    # Training split is inspected only; it is not evaluated.
    if split == "train" or len(hindi) == 0:
        continue

    actual = hindi["label"].map(LABEL_TO_ID).tolist()
    predicted = []

    for start in range(0, len(hindi), BATCH_SIZE):
        texts = hindi["claim"].iloc[start:start + BATCH_SIZE].tolist()

        encoded = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

        with torch.inference_mode():
            logits = model(**encoded).logits
            batch_predictions = logits.argmax(dim=1).cpu().tolist()

        predicted.extend(batch_predictions)

    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(
        actual,
        predicted,
        labels=list(range(len(LABELS))),
        average="macro",
        zero_division=0,
    )

    summary[split].update({
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=list(range(len(LABELS)))
        ).tolist(),
    })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print("\nPer-class results:")
    for label in LABELS:
        values = report[label]
        print(
            f"{label:35s} "
            f"P={values['precision']:.3f} "
            f"R={values['recall']:.3f} "
            f"F1={values['f1-score']:.3f} "
            f"N={int(values['support'])}"
        )

    hindi["actual_label"] = hindi["label"]
    hindi["predicted_label"] = [LABELS[i] for i in predicted]
    hindi["correct"] = hindi["actual_label"] == hindi["predicted_label"]
    hindi["split"] = split

    prediction_frames.append(
        hindi[[
            "split", "language", "claim",
            "actual_label", "predicted_label", "correct"
        ]]
    )

with open(OUT_DIR / "hindi_metrics.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

if prediction_frames:
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        OUT_DIR / "hindi_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

print("\nHindi audit completed.")
print("Results:", OUT_DIR)

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from src.inference.text_predictor import TextPredictor

DATA_PATH = PROJECT_ROOT / "datasets" / "raw" / "liar" / "test.tsv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "liar_distilbert"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = {
    0: "pants-fire",
    1: "false",
    2: "barely-true",
    3: "half-true",
    4: "mostly-true",
    5: "true"
}

LABEL_TO_ID = {v: k for k, v in LABELS.items()}

# LIAR dataset has no header.
df = pd.read_csv(DATA_PATH, sep="\t", header=None)

print("Dataset shape:", df.shape)
print("Test samples:", len(df))

# Column 1 = label, column 2 = statement
df = df.dropna(subset=[1, 2]).copy()
df[1] = df[1].astype(str).str.strip()
df[2] = df[2].astype(str).str.strip()

df = df[df[1].isin(LABEL_TO_ID)]

print("\nActual label distribution:")
print(df[1].value_counts())

predictor = TextPredictor("liar")

actual = []
predicted = []

print("\nEvaluating LIAR test split...")

for i, (_, row) in enumerate(df.iterrows(), start=1):
    result = predictor.predict(row[2])

    actual.append(LABEL_TO_ID[row[1]])
    predicted.append(result["class_id"])

    if i % 250 == 0:
        print(f"Processed {i}/{len(df)}")

accuracy = accuracy_score(actual, predicted)
macro_f1 = f1_score(
    actual,
    predicted,
    labels=list(LABELS.keys()),
    average="macro",
    zero_division=0
)

print("\nAccuracy:", round(accuracy, 4))
print("Macro-F1:", round(macro_f1, 4))

print("\nClassification report:")
print(classification_report(
    actual,
    predicted,
    labels=list(LABELS.keys()),
    target_names=[LABELS[i] for i in LABELS],
    zero_division=0
))

results = {
    "samples": len(actual),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "classification_report": classification_report(
        actual,
        predicted,
        labels=list(LABELS.keys()),
        target_names=[LABELS[i] for i in LABELS],
        output_dict=True,
        zero_division=0
    )
}

output_file = OUTPUT_DIR / "inference_validation.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("\nLIAR inference validation completed.")
print("Results saved to:", output_file)

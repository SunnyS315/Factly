import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)
from src.inference.text_predictor import TextPredictor

DATA_DIR = PROJECT_ROOT / "datasets" / "processed" / "x_fact"
OUTPUT_DIR = PROJECT_ROOT / "results" / "xfact_distilbert"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = {
    0: "false",
    1: "partly true/misleading",
    2: "true",
    3: "mostly true",
    4: "mostly false",
    5: "complicated/hard to categorise",
    6: "other"
}

LABEL_TO_ID = {v: k for k, v in LABELS.items()}

SPLITS = {
    "test": "test_original.parquet",
    "ood": "ood_original.parquet",
    "zero_shot": "zeroshot_original.parquet"
}

predictor = TextPredictor("xfact")
all_results = {}

def evaluate(df, split_name):
    df = df.dropna(subset=["claim", "label"]).copy()

    actual = []
    predicted = []

    print(f"\nEvaluating {split_name}: {len(df)} claims")

    for i, (_, row) in enumerate(df.iterrows(), start=1):
        claim = str(row["claim"])
        result = predictor.predict(claim)

        actual.append(LABEL_TO_ID[row["label"]])
        predicted.append(result["class_id"])

        if i % 500 == 0:
            print(f"Processed {i}/{len(df)}")

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(
        actual, predicted,
        labels=list(LABELS.keys()),
        average="macro",
        zero_division=0
    )

    report = classification_report(
        actual,
        predicted,
        labels=list(LABELS.keys()),
        target_names=[LABELS[i] for i in LABELS],
        output_dict=True,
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

    return {
        "samples": len(df),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "classification_report": report,
        "actual": actual,
        "predicted": predicted
    }

for split_name, filename in SPLITS.items():
    print("\n" + "=" * 65)
    print("SPLIT:", split_name.upper())

    df = pd.read_parquet(DATA_DIR / filename)
    result = evaluate(df, split_name)

    all_results[split_name] = {
        k: v for k, v in result.items()
        if k not in ("actual", "predicted")
    }

    if split_name == "zero_shot":
        bengali = df[df["language"] == "bn"].copy()

        print("\n" + "-" * 50)
        print("BENGALI ZERO-SHOT EVALUATION")

        if len(bengali):
            bn_result = evaluate(bengali, "Bengali zero-shot")

            all_results["bengali_zero_shot"] = {
                k: v for k, v in bn_result.items()
                if k not in ("actual", "predicted")
            }
        else:
            print("No Bengali records found.")

output_file = OUTPUT_DIR / "inference_validation.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 65)
print("X-FACT INFERENCE VALIDATION COMPLETED")
print("Results saved to:", output_file)

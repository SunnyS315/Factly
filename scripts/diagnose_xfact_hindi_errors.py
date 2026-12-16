
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "processed" / "x_fact"
PREDICTIONS = ROOT / "results" / "xfact_hindi_audit" / "hindi_predictions.csv"
OUT = ROOT / "results" / "xfact_hindi_audit"

pred = pd.read_csv(PREDICTIONS)

files = {
    "validation": "dev_original.parquet",
    "test": "test_original.parquet",
    "ood": "ood_original.parquet",
}

all_frames = []

for split, filename in files.items():
    df = pd.read_parquet(DATA / filename)
    df["language"] = df["language"].fillna("").astype(str)

    hindi = df[df["language"] == "hi"].copy().reset_index(drop=True)
    saved = pred[pred["split"] == split].reset_index(drop=True)

    if len(hindi) != len(saved):
        raise ValueError(
            f"{split}: dataset has {len(hindi)} Hindi rows, "
            f"but prediction file has {len(saved)}"
        )

    # Preserve the original evaluation order.
    hindi["predicted_label"] = saved["predicted_label"].values
    hindi["correct"] = saved["correct"].values
    hindi["split"] = split

    all_frames.append(hindi)

audit = pd.concat(all_frames, ignore_index=True)

print("\n========== LABEL vs PREDICTION ==========")
print(pd.crosstab(
    [audit["split"], audit["label"]],
    audit["predicted_label"],
    margins=False
).to_string())

print("\n========== SOURCE COLUMN AVAILABILITY ==========")
source_cols = [
    c for c in ["site", "claimant", "claimDate", "reviewDate"]
    if c in audit.columns
]
print(source_cols if source_cols else "No source metadata columns found")

for col in ["site", "claimant"]:
    if col in audit.columns:
        print(f"\n========== {col.upper()} ERROR ANALYSIS ==========")
        grouped = (
            audit.groupby(["split", col], dropna=False)
            .agg(
                records=("correct", "size"),
                accuracy=("correct", "mean"),
            )
            .reset_index()
            .sort_values(["split", "records"], ascending=[True, False])
        )
        print(grouped.groupby("split").head(15).to_string(index=False))

print("\n========== INCORRECT EXAMPLES ==========")
errors = audit[audit["correct"] == False].copy()

for split in files:
    print(f"\n--- {split.upper()} ---")
    cols = [
        c for c in [
            "label", "predicted_label", "site",
            "claimant", "claim"
        ] if c in errors.columns
    ]
    print(errors[errors["split"] == split][cols].head(8).to_string(index=False))

errors.to_csv(
    OUT / "hindi_error_cases.csv",
    index=False,
    encoding="utf-8-sig"
)

audit.to_csv(
    OUT / "hindi_source_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved error cases and source analysis in:", OUT)

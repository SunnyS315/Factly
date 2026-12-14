
from pathlib import Path
import json
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "datasets/raw"
REPORTS = BASE / "reports"

REPORTS.mkdir(exist_ok=True)

inventory = {}

# ISOT
for name, label in [("Fake.csv", 0), ("True.csv", 1)]:
    df = pd.read_csv(RAW / "isot" / name)
    inventory[f"ISOT/{name}"] = {
        "records": len(df),
        "columns": df.columns.tolist(),
        "class_label": label
    }

# LIAR
for split in ["train", "valid", "test"]:
    df = pd.read_csv(
        RAW / "liar" / f"{split}.tsv",
        sep="\t",
        header=None
    )
    inventory[f"LIAR/{split}"] = {
        "records": len(df),
        "columns": df.shape[1],
        "labels": df.iloc[:, 1].value_counts().to_dict()
    }

# X-FACT processed
for file in (BASE / "datasets/processed/x_fact").glob("*.parquet"):
    df = pd.read_parquet(file)
    inventory[f"X_FACT/{file.stem}"] = {
        "records": len(df),
        "columns": df.columns.tolist(),
        "labels": df["label"].value_counts().to_dict()
    }

# UPFD
for dataset in ["gossipcop", "politifact"]:
    folder = RAW / "upfd" / dataset
    labels = np.load(folder / "graph_labels.npy")
    nodes = np.load(folder / "node_graph_id.npy")

    inventory[f"UPFD/{dataset}"] = {
        "graphs": len(labels),
        "nodes": len(nodes),
        "labels": np.unique(labels, return_counts=True)[1].tolist()
    }

# FakeNewsNet
csv_dir = RAW / "fakenewsnet/repository/dataset"

for file in csv_dir.glob("*.csv"):
    df = pd.read_csv(file)
    inventory[f"FakeNewsNet/{file.name}"] = {
        "records": len(df),
        "columns": df.columns.tolist()
    }

output = REPORTS / "dataset_inventory.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(inventory, f, indent=4, default=str)

print(json.dumps(inventory, indent=2, default=str))
print("\nInventory saved:", output)


import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "datasets" / "raw"
PROCESSED = ROOT / "datasets" / "processed" / "fusion"
METADATA = RAW / "upfd_metadata_source" / "data"
CSV_DIR = RAW / "fakenewsnet" / "repository" / "dataset"

PROCESSED.mkdir(parents=True, exist_ok=True)


def build_dataset(dataset, prefix):

    print(f"\nBuilding {dataset.upper()}...")

    graph_dir = RAW / "upfd" / dataset

    # Load official UPFD metadata.
    labels = np.load(graph_dir / "graph_labels.npy")
    node_graph_id = np.load(graph_dir / "node_graph_id.npy")

    with open(
        METADATA / f"{prefix}_id_twitter_mapping.pkl", "rb"
    ) as f:
        node_mapping = pickle.load(f)

    with open(
        METADATA / f"{prefix}_news_list.txt",
        encoding="utf-8"
    ) as f:
        news_list = [line.strip() for line in f if line.strip()]

    # Load official graph splits.
    splits = {
        "train": np.load(graph_dir / "train_idx.npy"),
        "validation": np.load(graph_dir / "val_idx.npy"),
        "test": np.load(graph_dir / "test_idx.npy"),
    }

    split_lookup = {}

    for split_name, graph_ids in splits.items():
        for graph_id in graph_ids:
            split_lookup[int(graph_id)] = split_name

    # Load FakeNewsNet metadata.
    fake = pd.read_csv(CSV_DIR / f"{dataset}_fake.csv")
    real = pd.read_csv(CSV_DIR / f"{dataset}_real.csv")

    fake_ids = set(fake["id"].dropna().astype(str))
    real_ids = set(real["id"].dropna().astype(str))

    # Keep all original CSV rows to detect ambiguous IDs.
    csv_records = {}

    for _, row in pd.concat(
        [fake.assign(csv_label="fake"),
         real.assign(csv_label="real")],
        ignore_index=True
    ).iterrows():

        news_id = str(row["id"])

        csv_records.setdefault(news_id, []).append({
            "title": row["title"],
            "news_url": row["news_url"],
            "csv_label": row["csv_label"]
        })

    records = []

    for graph_id, news_id in enumerate(news_list):

        news_id = str(news_id)

        if news_id not in csv_records:
            raise ValueError(
                f"News ID missing from CSV: {news_id}"
            )

        raw_label = int(labels[graph_id])

        if raw_label not in (0, 1):
            raise ValueError(
                f"Unexpected graph label {raw_label}"
            )

        # Empirically verified UPFD convention:
        # 0 = real, 1 = fake.
        target = "fake" if raw_label == 1 else "real"

        matches = csv_records[news_id]

        csv_labels = {
            item["csv_label"] for item in matches
        }

        # Verify CSV label consistency where unambiguous.
        if len(csv_labels) == 1:
            csv_label = next(iter(csv_labels))

            if csv_label != target:
                raise ValueError(
                    f"Label mismatch: {news_id}, "
                    f"UPFD={target}, CSV={csv_label}"
                )

        # Duplicate fake/real IDs remain flagged.
        title = str(matches[0]["title"])
        news_url = matches[0]["news_url"]

        # Verify duplicate records have the same title.
        if any(str(item["title"]) != title for item in matches):
            raise ValueError(
                f"Conflicting titles for {news_id}"
            )

        # Verify the first node's mapping.
        graph_nodes = np.flatnonzero(
            node_graph_id == graph_id
        )

        if len(graph_nodes) == 0:
            raise ValueError(
                f"No nodes for graph {graph_id}"
            )

        root_node = int(graph_nodes[0])

        if node_mapping.get(root_node) != news_id:
            raise ValueError(
                f"Root mapping mismatch: {news_id}"
            )

        records.append({
            "dataset": dataset,
            "graph_id": graph_id,
            "news_id": news_id,
            "title": title,
            "news_url": news_url,
            "label": target,
            "label_id": raw_label,
            "split": split_lookup[graph_id],
            "csv_label_conflict": len(csv_labels) > 1,
            "text": title,
        })

    result = pd.DataFrame(records)

    if len(result) != len(labels):
        raise ValueError("Graph count mismatch")

    if result["news_id"].duplicated().any():
        raise ValueError("Duplicate graph news IDs detected")

    print("Records:", len(result))
    print("Label distribution:")
    print(result["label"].value_counts().to_dict())
    print("Split distribution:")
    print(result["split"].value_counts().to_dict())
    print(
        "CSV label conflicts:",
        int(result["csv_label_conflict"].sum())
    )

    return result


gossipcop = build_dataset("gossipcop", "gos")
politifact = build_dataset("politifact", "pol")

combined = pd.concat(
    [gossipcop, politifact],
    ignore_index=True
)

output_csv = PROCESSED / "fusion_index.csv"
combined.to_csv(output_csv, index=False)

summary = {
    "total_records": len(combined),
    "datasets": {
        dataset: {
            "records": len(group),
            "labels": group["label"].value_counts().to_dict(),
            "splits": group["split"].value_counts().to_dict(),
            "csv_label_conflicts": int(
                group["csv_label_conflict"].sum()
            )
        }
        for dataset, group in combined.groupby("dataset")
    },
    "text_source": "article title",
    "full_article_bodies_available": False,
    "graph_mapping_verified": True,
    "label_convention": {
        "0": "real",
        "1": "fake"
    }
}

with open(
    PROCESSED / "fusion_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 60)
print("FUSION DATASET CREATED")
print("Total records:", len(combined))
print("Saved:", output_csv)
print("Saved:", PROCESSED / "fusion_summary.json")

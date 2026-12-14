
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

# -----------------------------
# UPFD GRAPH DATA INSPECTION
# -----------------------------

for dataset in ["gossipcop", "politifact"]:

    folder = BASE / "datasets" / "raw" / "upfd" / dataset

    print("\n" + "=" * 60)
    print("DATASET:", dataset.upper())
    print("=" * 60)

    # Inspect graph labels
    labels = np.load(folder / "graph_labels.npy")
    print("\nGraph labels:")
    print("Shape:", labels.shape)
    print("Data type:", labels.dtype)
    print("Distribution:", np.unique(labels, return_counts=True))

    # Inspect node-to-graph mapping
    node_graph = np.load(folder / "node_graph_id.npy")
    print("\nNode graph mapping:")
    print("Shape:", node_graph.shape)
    print("Data type:", node_graph.dtype)

    # Inspect split indices
    for split in ["train_idx", "val_idx", "test_idx"]:
        indices = np.load(folder / f"{split}.npy")
        print(f"\n{split}:")
        print("Shape:", indices.shape)
        print("Minimum:", indices.min() if len(indices) else None)
        print("Maximum:", indices.max() if len(indices) else None)

    # Inspect feature archives
    for filename in [
        "new_bert_feature.npz",
        "new_content_feature.npz",
        "new_profile_feature.npz",
        "new_spacy_feature.npz"
    ]:
        path = folder / filename
        print(f"\n{filename}:")

        with np.load(path, allow_pickle=False) as archive:
            print("Keys:", archive.files)

            for key in archive.files:
                arr = archive[key]
                print(
                    f"  {key}: shape={arr.shape}, "
                    f"dtype={arr.dtype}"
                )

    # Inspect adjacency file
    adjacency = folder / "A.txt"

    print("\nA.txt:")
    with open(adjacency, "r", encoding="utf-8") as file:
        for i in range(5):
            line = file.readline()
            if not line:
                break
            print(line.rstrip())

    with open(adjacency, "r", encoding="utf-8") as file:
        print("Total lines:", sum(1 for _ in file))


# -----------------------------
# FAKENEWSNET CSV INSPECTION
# -----------------------------

print("\n" + "=" * 60)
print("FAKENEWSNET CSV INSPECTION")
print("=" * 60)

csv_dir = (
    BASE / "datasets/raw/fakenewsnet/repository/dataset"
)

for path in csv_dir.glob("*.csv"):
    df = pd.read_csv(path)

    print(f"\n{path.name}")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head(2).to_string(index=False))

print("\nInspection completed.")

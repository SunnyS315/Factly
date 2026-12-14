
import numpy as np

from src.data.upfd_loader import UPFDLoader

loader = UPFDLoader("politifact", "profile")

print("\nPOLITIFACT LABEL DISTRIBUTION")
print("Total graphs:", len(loader.labels))

for split in ["train", "validation", "test"]:
    indices = loader.get_split(split)
    labels = loader.labels[indices]

    unique, counts = np.unique(labels, return_counts=True)

    print(f"\n{split.upper()}")
    for label, count in zip(unique, counts):
        print(f"Label {label}: {count}")

print("\nFIRST 20 GRAPH LABELS")
print(loader.labels[:20])

print("\nFEATURE MATRIX CHECK")

for feature in ["profile", "content", "bert", "spacy"]:
    data = UPFDLoader("politifact", feature).x

    print(
        feature,
        "| shape:", data.shape,
        "| non-zero:", data.nnz,
        "| density:",
        round(data.nnz / (data.shape[0] * data.shape[1]), 6)
    )

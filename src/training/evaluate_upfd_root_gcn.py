
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_root_gcn import UPFDRootGCN

DATASET = "politifact"
FEATURE = "spacy"

CHECKPOINT_PATH = Path(
    "checkpoints/upfd_root_gcn/politifact_spacy_best.pt"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset and official test split
loader = UPFDLoader(DATASET, FEATURE)
test_ids = loader.get_split("test")

# Load best validation checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False,
)

input_dim = loader.x.shape[1]

model = UPFDRootGCN(
    input_dim=input_dim,
    hidden_dim=128,
    num_classes=2,
    dropout=0.5,
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

targets = []
predictions = []

with torch.no_grad():
    for graph_id in test_ids:
        graph = loader.get_graph(int(graph_id))
        x, adjacency, target = prepare_graph(graph, device)

        logits = model(x, adjacency)
        prediction = logits.argmax(dim=0)

        targets.append(target.item())
        predictions.append(prediction.item())

# Metrics
accuracy = accuracy_score(targets, predictions)
precision = precision_score(
    targets, predictions, average="macro", zero_division=0
)
recall = recall_score(
    targets, predictions, average="macro", zero_division=0
)
macro_f1 = f1_score(
    targets, predictions, average="macro", zero_division=0
)

print("\n========== ROOT GCN TEST RESULTS ==========")
print("Dataset:", DATASET)
print("Feature:", FEATURE)
print("Test graphs:", len(test_ids))
print("Best validation epoch:", checkpoint["epoch"])

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro-F1:  {macro_f1:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(targets, predictions, labels=[0, 1]))

print("\nClassification Report:")
print(
    classification_report(
        targets,
        predictions,
        labels=[0, 1],
        target_names=["Raw label 0", "Raw label 1"],
        zero_division=0,
    )
)

print("\nActual label distribution:")
print(dict(zip(*np.unique(targets, return_counts=True))))

print("\nPredicted label distribution:")
print(dict(zip(*np.unique(predictions, return_counts=True))))

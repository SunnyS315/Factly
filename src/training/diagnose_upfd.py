
import torch
import numpy as np

from sklearn.metrics import confusion_matrix, classification_report

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_gcn import UPFDGCN

ROOT_DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dataset = "politifact"
feature = "profile"

loader = UPFDLoader(dataset=dataset, feature=feature)

checkpoint_path = (
    "checkpoints/upfd_gcn/"
    "politifact_profile_best.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=ROOT_DEVICE,
    weights_only=True
)

model = UPFDGCN(
    input_dim=loader.x.shape[1],
    hidden_dim=64,
    num_classes=2,
    dropout=0.5
).to(ROOT_DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

for split in ["train", "validation", "test"]:

    targets = []
    predictions = []

    with torch.no_grad():
        for graph_id in loader.get_split(split):

            graph = loader.get_graph(int(graph_id))

            x, adjacency, y = prepare_graph(
                graph, ROOT_DEVICE
            )

            logits = model(x, adjacency)

            predictions.append(logits.argmax(dim=0).item())
            targets.append(y.item())

    print("\n" + "=" * 45)
    print("SPLIT:", split.upper())
    print("=" * 45)

    print("Actual label counts:",
          np.unique(targets, return_counts=True))

    print("Predicted label counts:",
          np.unique(predictions, return_counts=True))

    print("Confusion matrix:")
    print(confusion_matrix(targets, predictions, labels=[0, 1]))

    print("Classification report:")
    print(classification_report(
        targets,
        predictions,
        labels=[0, 1],
        zero_division=0
    ))

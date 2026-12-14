
import numpy as np
import torch

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_gcn import UPFDGCN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for feature in ["profile", "content", "bert", "spacy"]:
    loader = UPFDLoader("politifact", feature)

    print("\n" + "=" * 55)
    print("FEATURE:", feature.upper())
    print("Feature matrix:", loader.x.shape)

    for graph_id in [0, 1, 2, 3, 4]:
        graph = loader.get_graph(graph_id)
        x = graph["x"]

        # Calculate statistics safely for sparse matrices
        dense_sample = x.toarray()
        print(
            f"Graph {graph_id}: "
            f"nodes={graph['num_nodes']}, "
            f"mean={dense_sample.mean():.6f}, "
            f"std={dense_sample.std():.6f}"
        )

    sample = loader.x[:100].toarray()
    print(
        "Unique feature rows in first 100 nodes:",
        len(np.unique(sample, axis=0))
    )

    checkpoint_path = (
        f"checkpoints/upfd_gcn/"
        f"politifact_{feature}_best.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model = UPFDGCN(
        input_dim=loader.x.shape[1],
        hidden_dim=64,
        num_classes=2,
        dropout=0.5
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    graph_id = int(loader.get_split("validation")[0])
    graph = loader.get_graph(graph_id)

    x, adjacency, y = prepare_graph(graph, device)

    with torch.no_grad():
        logits = model(x, adjacency)

    print("Sample validation graph:", graph_id)
    print("Target:", y.item())
    print("Logits:", logits.cpu().numpy())
    print(
        "Probabilities:",
        torch.softmax(logits, dim=0).cpu().numpy()
    )

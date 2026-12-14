import torch

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_root_gcn import UPFDRootGCN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for dataset in ["politifact", "gossipcop"]:
    loader = UPFDLoader(dataset, "profile")
    graph = loader.get_graph(0)

    x, adjacency, y = prepare_graph(graph, device)

    model = UPFDRootGCN(
        input_dim=x.shape[1],
        hidden_dim=128
    ).to(device)

    output = model(x, adjacency)

    print(f"\nDataset: {dataset}")
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Target:", y.item())
    print("Prediction:", output.argmax(dim=0).item())
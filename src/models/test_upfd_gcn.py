
import torch

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_gcn import UPFDGCN


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

loader = UPFDLoader(
    dataset="gossipcop",
    feature="profile"
)

graph_id = int(loader.get_split("train")[0])
graph = loader.get_graph(graph_id)

x, adjacency, y = prepare_graph(graph, device)

model = UPFDGCN(input_dim=x.shape[1]).to(device)

output = model(x, adjacency)

print("Device:", device)
print("Input shape:", x.shape)
print("Adjacency shape:", adjacency.shape)
print("Output shape:", output.shape)
print("Target label:", y.item())
print("Predicted class:", output.argmax(dim=0).item())
print("Architecture test successful!")

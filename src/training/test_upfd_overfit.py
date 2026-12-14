
import torch
import torch.nn as nn
import numpy as np

from src.data.upfd_loader import UPFDLoader
from src.data.graph_utils import prepare_graph
from src.models.upfd_gcn import UPFDGCN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

loader = UPFDLoader("politifact", "profile")
train_indices = loader.get_split("train")[:8]

model = UPFDGCN(
    input_dim=loader.x.shape[1],
    hidden_dim=16,
    num_classes=2,
    dropout=0.0
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
criterion = nn.CrossEntropyLoss()

graphs = []

for graph_id in train_indices:
    graph = loader.get_graph(int(graph_id))
    x, adjacency, y = prepare_graph(graph, device)
    graphs.append((x, adjacency, y))

print("Device:", device)
print("Training graphs:", len(graphs))
print("Targets:", [y.item() for _, _, y in graphs])

for step in range(1, 301):
    model.train()
    total_loss = 0

    for x, adjacency, y in graphs:
        optimizer.zero_grad()
        logits = model(x, adjacency)
        loss = criterion(logits.unsqueeze(0), y.unsqueeze(0))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if step % 25 == 0:
        model.eval()
        correct = 0

        with torch.no_grad():
            for x, adjacency, y in graphs:
                prediction = model(x, adjacency).argmax().item()
                correct += int(prediction == y.item())

        print(
            f"Step {step:03d} | "
            f"Loss: {total_loss / len(graphs):.4f} | "
            f"Accuracy: {correct}/{len(graphs)}"
        )

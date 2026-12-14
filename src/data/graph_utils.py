
import numpy as np
import torch


def prepare_graph(graph, device):
    # Convert sparse node features to a dense tensor
    # for this individual graph only.
    x = torch.tensor(
        graph["x"].toarray(),
        dtype=torch.float32,
        device=device
    )

    edge_index = graph["edge_index"]
    num_nodes = graph["num_nodes"]

    # Undirected adjacency matrix.
    adjacency = torch.zeros(
        (num_nodes, num_nodes),
        dtype=torch.float32,
        device=device
    )

    if edge_index.shape[1] > 0:
        src = torch.as_tensor(
            edge_index[0], dtype=torch.long, device=device
        )
        dst = torch.as_tensor(
            edge_index[1], dtype=torch.long, device=device
        )

        adjacency[src, dst] = 1.0
        adjacency[dst, src] = 1.0

    # Add self-loops.
    adjacency += torch.eye(
        num_nodes, dtype=torch.float32, device=device
    )

    # Symmetric normalization: D^-1/2 A D^-1/2.
    degree = adjacency.sum(dim=1).clamp(min=1)

    inv_sqrt_degree = degree.rsqrt()

    adjacency = (
        inv_sqrt_degree[:, None]
        * adjacency
        * inv_sqrt_degree[None, :]
    )

    y = torch.tensor(
        int(graph["y"]),
        dtype=torch.long,
        device=device
    )

    return x, adjacency, y


import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adjacency):
        return self.linear(adjacency @ x)


class UPFDRootGCN(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        num_classes=2,
        dropout=0.5
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.gcn = GraphConvolution(input_dim, hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def encode(self, x, adjacency):

        node_embeddings = F.relu(
            self.gcn(x, adjacency)
        )

        graph_embedding = torch.max(
            node_embeddings, dim=0
        ).values

        root_embedding = x[0]

        combined = torch.cat(
            [graph_embedding, root_embedding],
            dim=0
        )

        return combined

    def forward(self, x, adjacency):

        graph_embedding = self.encode(x, adjacency)

        return self.classifier(graph_embedding)

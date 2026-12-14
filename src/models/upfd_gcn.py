
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adjacency):
        # Aggregate neighbouring node representations.
        x = torch.matmul(adjacency, x)
        return self.linear(x)


class UPFDGCN(nn.Module):
    def __init__(
        self,
        input_dim=10,
        hidden_dim=64,
        num_classes=2,
        dropout=0.5
    ):
        super().__init__()

        self.gcn1 = GraphConvolution(input_dim, hidden_dim)
        self.gcn2 = GraphConvolution(hidden_dim, hidden_dim)

        self.dropout = dropout

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

    def forward(self, x, adjacency):
        x = F.relu(self.gcn1(x, adjacency))
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = F.relu(self.gcn2(x, adjacency))

        # Global mean pooling.
        graph_embedding = x.mean(dim=0)

        return self.classifier(graph_embedding)

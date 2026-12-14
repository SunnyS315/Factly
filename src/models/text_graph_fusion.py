
import torch
import torch.nn as nn


class TextGraphFusion(nn.Module):

    def __init__(
        self,
        text_dim=768,
        graph_dim=428,
        fusion_dim=256,
        num_classes=2,
        dropout=0.3
    ):
        super().__init__()

        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU()
        )

        self.graph_projection = nn.Sequential(
            nn.Linear(graph_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(fusion_dim // 2, num_classes)
        )

    def forward(self, text_embedding, graph_embedding):

        text_features = self.text_projection(text_embedding)
        graph_features = self.graph_projection(graph_embedding)

        combined = torch.cat(
            [text_features, graph_features],
            dim=-1
        )

        return self.fusion(combined)

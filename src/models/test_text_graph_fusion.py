
import torch

from src.models.upfd_root_gcn import UPFDRootGCN
from src.models.text_graph_fusion import TextGraphFusion

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

for input_dim in [300, 768]:

    print("\nTesting graph input dimension:", input_dim)

    graph_model = UPFDRootGCN(
        input_dim=input_dim,
        hidden_dim=128
    ).to(device)

    fusion_model = TextGraphFusion(
        text_dim=768,
        graph_dim=128 + input_dim
    ).to(device)

    # Simulated graph with 50 nodes.
    x = torch.randn(50, input_dim, device=device)

    adjacency = torch.eye(50, device=device)

    # Extract graph representation.
    graph_embedding = graph_model.encode(x, adjacency)

    # Simulated DistilBERT title embedding.
    text_embedding = torch.randn(768, device=device)

    logits = fusion_model(
        text_embedding,
        graph_embedding
    )

    print("Graph embedding:", graph_embedding.shape)
    print("Text embedding:", text_embedding.shape)
    print("Output logits:", logits.shape)

    assert graph_embedding.shape == (128 + input_dim,)
    assert logits.shape == (2,)

print("\nAll fusion architecture tests passed!")

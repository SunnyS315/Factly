
import numpy as np

from src.data.upfd_loader import UPFDLoader

for dataset in ["politifact", "gossipcop"]:
    loader = UPFDLoader(dataset, "profile")

    print(f"\n{'=' * 50}")
    print("DATASET:", dataset.upper())

    for graph_id in [0, 1, 2, 3, 4]:
        graph = loader.get_graph(graph_id)
        edge_index = graph["edge_index"]
        num_nodes = graph["num_nodes"]

        degrees = np.zeros(num_nodes, dtype=np.int64)

        if edge_index.shape[1] > 0:
            np.add.at(degrees, edge_index[0], 1)
            np.add.at(degrees, edge_index[1], 1)

        print(
            f"Graph {graph_id}: "
            f"nodes={num_nodes}, "
            f"first_node_degree={degrees[0]}, "
            f"max_degree={degrees.max()}, "
            f"highest_degree_node={degrees.argmax()}, "
            f"first_node_is_highest={degrees[0] == degrees.max()}"
        )

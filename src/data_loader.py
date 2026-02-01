import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import to_networkx

def load_proteins_dataset(root="data/"):
    """
    Downloads (if necessary) and loads the PROTEINS dataset.
    
    Returns:
        dataset: The PyG dataset object.
    """
    print(f"[INFO] Loading PROTEINS dataset from {root}...")
    dataset = TUDataset(root=root, name='PROTEINS')
    
    # Shuffle dataset with a fixed seed for consistency before splitting happens later
    dataset = dataset.shuffle()
    
    print(f"[INFO] Loaded {len(dataset)} proteins.")
    print(f"[INFO] Classes: {dataset.num_classes} (0: Non-Enzyme, 1: Enzyme)")
    return dataset

def convert_to_networkx(pyg_data):
    """
    Converts a PyG data object to a NetworkX graph.
    """
    return to_networkx(pyg_data, to_undirected=True)
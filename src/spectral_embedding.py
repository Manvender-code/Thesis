import networkx as nx
import numpy as np
from sklearn.manifold import SpectralEmbedding

def get_point_cloud(G, n_components=5):
    """
    Converts a NetworkX graph to a point cloud using Spectral Embedding.
    
    Math:
    1. L = D - A (Laplacian)
    2. Solve Lv = \lambda Dv (Generalized Eigenproblem)
    3. Use first k non-trivial eigenvectors as coordinates.
    """
    # Adjacency matrix
    adj = nx.to_numpy_array(G)
    
    # Handle small graphs (less nodes than n_components)
    if adj.shape[0] <= n_components:
        # Pad with zeros if graph is too small (rare in PROTEINS but possible)
        padded = np.zeros((n_components + 1, n_components))
        padded[:adj.shape[0], :adj.shape[0]] = np.eye(adj.shape[0])
        return padded
        
    embedding = SpectralEmbedding(n_components=n_components, affinity='precomputed')
    point_cloud = embedding.fit_transform(adj)
    
    return point_cloud
import networkx as nx
import numpy as np
from tqdm import tqdm
from torch_geometric.utils import to_networkx   # ⭐ ADD THIS

def extract_baseline_features(dataset):
    """
    Pipeline 1: Extracts traditional graph theoretic features.
    
    Features (Vector Size ~15):
    - Node Level (Mean & Std): Degree, Clustering Coeff, Betweenness, Closeness.
    - Graph Level: Node count, Edge count, Density, Diameter, Radius.
    """
    print("[INFO] Pipeline 1: Extracting Baseline Graph Features...")
    feature_matrix = []
    
    for data in tqdm(dataset, desc="Baseline Features"):
        # ⭐ FIXED LINE
        G = to_networkx(data, to_undirected=True)

        # Ensure graph isn't empty
        if G.number_of_nodes() == 0:
            feature_matrix.append([0]*14)
            continue
        
        # 1. Node Level Metrics (Aggregated)
        deg = list(dict(nx.degree(G)).values())
        clust = list(nx.clustering(G).values())
        betw = list(nx.betweenness_centrality(G).values())
        close = list(nx.closeness_centrality(G).values())
        
        # 2. Graph Level Metrics
        num_nodes = G.number_of_nodes()
        num_edges = G.number_of_edges()
        density = nx.density(G)
        
        # Handling disconnected graphs
        if nx.is_connected(G):
            avg_path = nx.average_shortest_path_length(G)
            diameter = nx.diameter(G)
        else:
            largest_cc = max(nx.connected_components(G), key=len)
            subG = G.subgraph(largest_cc)
            avg_path = nx.average_shortest_path_length(subG)
            diameter = nx.diameter(subG)

        # Spectral radius
        try:
            eigenvalues = nx.adjacency_spectrum(G)
            spectral_radius = np.max(np.abs(eigenvalues))
        except:
            spectral_radius = 0
            
        features = [
            np.mean(deg), np.std(deg),
            np.mean(clust), np.std(clust),
            np.mean(betw), np.std(betw),
            np.mean(close), np.std(close),
            num_nodes, num_edges, density,
            avg_path, diameter, spectral_radius
        ]
        
        feature_matrix.append(features)
        
    return np.array(feature_matrix)

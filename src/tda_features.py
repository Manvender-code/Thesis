import numpy as np
from gtda.homology import VietorisRipsPersistence
from gtda.diagrams import PersistenceImage
from tqdm import tqdm
from .spectral_embedding import get_point_cloud
import networkx as nx
from torch_geometric.utils import to_networkx   # ⭐ ADD THIS

def extract_tda_features(dataset, n_components=5, pixel_size=1.0, sigma=0.2):
    """
    Pipeline 2: TDA Features
    1. Graph -> Point Cloud (Spectral Embedding)
    2. Point Cloud -> Persistence Diagram (H0, H1, H2)
    3. Diagram -> Persistence Image (Vectorized)
    """
    print("[INFO] Pipeline 2: Extracting TDA Features (H0, H1, H2)...")
    
    point_clouds = []
    
    # Step 1: Convert all graphs to point clouds
    for data in tqdm(dataset, desc="Generating Point Clouds"):
        G = to_networkx(data, to_undirected=True)  # ⭐ FIXED HERE
        pc = get_point_cloud(G, n_components=n_components)
        point_clouds.append(pc)
    
    # Step 2: Persistent Homology
    vr = VietorisRipsPersistence(homology_dimensions=[0, 1, 2])
    pi = PersistenceImage(sigma=sigma, n_bins=10, weight_function=None)
    
    tda_vectors = []
    
    for pc in tqdm(point_clouds, desc="Computing Persistence"):
        pc_batch = pc[np.newaxis, :, :]
        
        diagrams = vr.fit_transform(pc_batch)
        images = pi.fit_transform(diagrams)
        
        vector = images.flatten()
        tda_vectors.append(vector)
        
    return np.array(tda_vectors)

def get_single_diagram(G, n_components=5):
    """Helper for visualization"""
    pc = get_point_cloud(G, n_components)
    vr = VietorisRipsPersistence(homology_dimensions=[0, 1, 2])
    diagram = vr.fit_transform(pc[np.newaxis, :, :])
    return diagram[0]

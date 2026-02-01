import random
import numpy as np
import torch
import os

def set_seed(seed=42):
    """
    Sets the random seed for reproducibility across all libraries.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"[INFO] Random seed set to {seed}")

def check_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
import os
import numpy as np
import torch
import pandas as pd
from src.utils import set_seed, check_dir
from src.data_loader import load_proteins_dataset
from src.graph_features import extract_baseline_features
from src.tda_features import extract_tda_features
from src.evaluation import train_and_evaluate
from src.visualization import (plot_comparison_bars, plot_roc_curves, 
                               plot_confusion_matrices, plot_feature_importance)

# 1. Setup
set_seed(42)
OUTPUT_DIR = "outputs/plots"
check_dir(OUTPUT_DIR)
check_dir("outputs/reports")

# 2. Load Data
dataset = load_proteins_dataset()
y = np.array([data.y.item() for data in dataset])

# 3. Pipeline 1: Baseline
if os.path.exists("data/baseline_features.npy"):
    X_baseline = np.load("data/baseline_features.npy")
    print("[INFO] Loaded cached Baseline features.")
else:
    X_baseline = extract_baseline_features(dataset)
    np.save("data/baseline_features.npy", X_baseline)

# 4. Pipeline 2: TDA
if os.path.exists("data/tda_features.npy"):
    X_tda = np.load("data/tda_features.npy")
    print("[INFO] Loaded cached TDA features.")
else:
    # Uses n_components=5 (Spectral Embedding dim)
    X_tda = extract_tda_features(dataset, n_components=5) 
    np.save("data/tda_features.npy", X_tda)

# Normalize features (StandardScaler)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_baseline = scaler.fit_transform(X_baseline)
X_tda = scaler.fit_transform(X_tda)

# 5. Evaluation
results_base, y_true, y_pred_base, y_prob_base, model_base = train_and_evaluate(X_baseline, y, "Baseline")
results_tda, _, y_pred_tda, y_prob_tda, model_tda = train_and_evaluate(X_tda, y, "TDA")

# 6. Comparison & Output
print("\n" + "="*30)
print("FINAL COMPARISON")
print("="*30)
df = pd.DataFrame([results_base, results_tda], index=['Baseline', 'TDA'])
print(df)
df.to_csv("outputs/reports/final_metrics.csv")

# 7. Visualization
print("[INFO] Generating Plots...")
plot_comparison_bars(results_base, results_tda, OUTPUT_DIR)
plot_roc_curves(y_true, y_prob_base, y_prob_tda, OUTPUT_DIR)
plot_confusion_matrices(y_true, y_pred_base, y_pred_tda, OUTPUT_DIR)
plot_feature_importance(model_tda, OUTPUT_DIR)

print("\n[CONCLUSION]")
if results_tda['F1'] > results_base['F1']:
    print(f"SUCCESS: TDA Model (F1={results_tda['F1']:.3f}) outperformed Baseline (F1={results_base['F1']:.3f}).")
    print("This supports the thesis hypothesis that topological features capture functional structure better.")
else:
    print("HYPOTHESIS NOT SUPPORTED: Baseline outperformed TDA. Check hyperparameters (sigma, n_bins) or embedding dimension.")

print(f"\nExperiment Complete. Check {OUTPUT_DIR} for visualizations.")
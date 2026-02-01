import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, roc_curve
from gtda.plotting import plot_diagram


def plot_comparison_bars(results_baseline, results_tda, save_path):
    """
    Bar chart comparing Accuracy, F1, and Recall
    """
    metrics = ['Accuracy', 'F1', 'Recall']
    baseline_scores = [results_baseline[m] for m in metrics]
    tda_scores = [results_tda[m] for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(x - width/2, baseline_scores, width,
           label='Baseline', color='gray')
    ax.bar(x + width/2, tda_scores, width,
           label='TDA (Ours)', color='royalblue')
    
    ax.set_ylabel('Score')
    ax.set_title('Baseline vs TDA Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0, 1.0)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/comparison_bars.png")
    plt.close()


def plot_roc_curves(y_true, y_proba_base, y_proba_tda, save_path):
    """
    ROC Curve comparison between Baseline and TDA models
    """
    fpr_b, tpr_b, _ = roc_curve(y_true, y_proba_base)
    fpr_t, tpr_t, _ = roc_curve(y_true, y_proba_tda)
    
    plt.figure(figsize=(8, 8))
    plt.plot(fpr_b, tpr_b, linestyle='--', label='Baseline')
    plt.plot(fpr_t, tpr_t, linewidth=2, label='TDA', color='royalblue')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/roc_comparison.png")
    plt.close()


def plot_confusion_matrices(y_true, y_pred_base, y_pred_tda, save_path):
    """
    Confusion matrix comparison
    """
    cm_base = confusion_matrix(y_true, y_pred_base)
    cm_tda = confusion_matrix(y_true, y_pred_tda)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sns.heatmap(cm_base, annot=True, fmt='d',
                cmap='Blues', ax=axes[0])
    axes[0].set_title('Baseline Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    sns.heatmap(cm_tda, annot=True, fmt='d',
                cmap='Greens', ax=axes[1])
    axes[1].set_title('TDA Confusion Matrix')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/confusion_matrices.png")
    plt.close()


def plot_feature_importance(model, save_path):
    """
    Feature importance visualization (Top 20 features)
    Assumes model has feature_importances_ attribute
    """
    importances = model.feature_importances_
    
    indices = np.argsort(importances)[::-1][:20]
    
    plt.figure(figsize=(10, 6))
    plt.title("Top 20 TDA Feature Importances (Persistence Image Pixels)")
    plt.bar(range(len(indices)), importances[indices], align="center")
    plt.xlabel("Feature Index")
    plt.ylabel("Importance")
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/tda_feature_importance.png")
    plt.close()

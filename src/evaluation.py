import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve

def train_and_evaluate(X, y, model_name="Model"):
    """
    Trains Random Forest using Stratified K-Fold Cross Validation.
    Returns metrics and trained model from last fold for analysis.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=None)
    
    metrics = {
        'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': [], 'ROC-AUC': []
    }
    
    print(f"--- Training {model_name} ---")
    
    # Store aggregated true/pred for confusion matrix
    all_y_true = []
    all_y_pred = []
    all_y_proba = []
    
    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)[:, 1]
        
        metrics['Accuracy'].append(accuracy_score(y_test, y_pred))
        metrics['Precision'].append(precision_score(y_test, y_pred, zero_division=0))
        metrics['Recall'].append(recall_score(y_test, y_pred))
        metrics['F1'].append(f1_score(y_test, y_pred))
        metrics['ROC-AUC'].append(roc_auc_score(y_test, y_proba))
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_y_proba.extend(y_proba)

    # Average metrics
    avg_metrics = {k: np.mean(v) for k, v in metrics.items()}
    std_metrics = {k: np.std(v) for k, v in metrics.items()}
    
    print(f"{model_name} Results:")
    for k, v in avg_metrics.items():
        print(f"  {k}: {v:.4f} (+/- {std_metrics[k]:.4f})")
        
    return avg_metrics, all_y_true, all_y_pred, all_y_proba, clf
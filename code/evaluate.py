# evaluate.py
# Contains functions for all evaluation metrics

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
import torch
import numpy as np

def _compute_ece(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """Calculate Expected Calibration Error (ECE).

    Uses equal-width binning to divide the [0,1] probability space into n_bins.
    The error for each bin is |avg_confidence - avg_accuracy|.
    The final ECE is the weighted average of these errors, weighted by the number of samples in each bin.
    """
    if y_proba is None:
        return float('nan')

    y_true = np.asarray(y_true).astype(np.float64)
    y_proba = np.asarray(y_proba).astype(np.float64)
    if y_proba.ndim != 1 or y_true.ndim != 1 or len(y_true) != len(y_proba):
        return float('nan')

    # 避免边界数值导致的索引越界
    y_proba = np.clip(y_proba, 1e-7, 1 - 1e-7)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_proba, bin_edges[1:-1], right=False)

    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        in_bin = bin_indices == b
        if not np.any(in_bin):
            continue
        bin_prob = y_proba[in_bin]
        bin_true = y_true[in_bin]
        avg_conf = np.mean(bin_prob)
        avg_acc = np.mean((bin_prob >= 0.5).astype(np.float64) == bin_true)
        ece += (np.sum(in_bin) / n) * abs(avg_conf - avg_acc)
    return float(ece)


def get_all_metrics(y_true, y_pred, y_proba):
    """Calculate and return all classification metrics."""
    # Ensure y_true and y_pred are 1D arrays
    y_true = np.ravel(y_true)
    y_pred = np.ravel(y_pred)

    # Check if y_true contains only one class
    if len(np.unique(y_true)) < 2:
        # AUC is not meaningful with only one class, return a default value
        auc_score = 0.0
    else:
        auc_score = roc_auc_score(y_true, y_proba) if y_proba is not None else 0.0
    # AUPRC is only valid when both classes are present and probabilities are available
    if len(np.unique(y_true)) < 2 or y_proba is None:
        auprc = 0.0
    else:
        try:
            auprc = average_precision_score(y_true, y_proba)
        except Exception:
            auprc = 0.0
    # Brier score and ECE require probabilities; returning NaN is more appropriate if they are unavailable
    if y_proba is None:
        brier = float('nan')
        ece = float('nan')
    else:
        try:
            brier = brier_score_loss(y_true, y_proba)
        except Exception:
            brier = float('nan')
        ece = _compute_ece(y_true, y_proba, n_bins=10)
        
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'auc': auc_score,
        'auprc': auprc,
        'brier': brier,
        'ece': ece,
    }
    return metrics

def evaluate_model(model, data_loader, device, model_type='pytorch'):
    """
    Evaluate model performance on a given dataset.
    - For PyTorch models, data_loader is a DataLoader object.
    - For Sklearn models, data_loader is an (X, y) tuple.
    """
    
    all_y_true = []
    all_y_pred = []
    all_y_proba = []

    if model_type == 'pytorch':
        model.eval()
        with torch.no_grad():
            for static_batch, seq_batch, y_batch in data_loader:
                static_batch, seq_batch, y_batch = static_batch.to(device), seq_batch.to(device), y_batch.to(device)
                
                outputs, _ = model(static_batch, seq_batch)
                probabilities = torch.sigmoid(outputs).squeeze()
                predictions = (probabilities > 0.5).long()

                all_y_true.extend(y_batch.cpu().numpy())
                all_y_pred.extend(predictions.cpu().numpy())
                all_y_proba.extend(probabilities.cpu().numpy())
    else: # sklearn
        X_test, y_test = data_loader
        predictions = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)[:, 1]
        else:
            # For models that do not support probability prediction (e.g., some SVM configs), return None
            probabilities = None

        all_y_true = y_test
        all_y_pred = predictions
        all_y_proba = probabilities

    return get_all_metrics(np.array(all_y_true), np.array(all_y_pred), np.array(all_y_proba))


import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score


def compute_per_class_metrics(y_true, y_pred, labels):
    """Per-class sensitivity, specificity, ppv and npv (NaN if undefined)."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tp = np.diag(cm)
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = cm.sum() - tp - fn - fp
    with np.errstate(divide='ignore', invalid='ignore'):
        return {
            'sensitivity': tp / (tp + fn),
            'specificity': tn / (tn + fp),
            'ppv': tp / (tp + fp),
            'npv': tn / (tn + fn),
        }


def compute_metrics(y_true, y_pred, labels, ordinal=False):
    """Macro and per-class metrics; undefined (0/0) classes count as 0 in macro, None per class.
    Ref: https://github.com/mahmoodlab/Patho-Bench/blob/main/patho_bench/experiments/utils/ClassificationMixin.py"""
    y, p = np.asarray(y_true), np.asarray(y_pred)
    per_class = compute_per_class_metrics(y, p, labels)
    macro = {name: float(np.nan_to_num(values).mean()) for name, values in per_class.items()}
    to_list = lambda values: [None if np.isnan(v) else float(v) for v in values]
    f1 = lambda average: f1_score(y, p, labels=labels, average=average, zero_division=0)
    bacc = np.mean([(p[y == c] == c).mean() for c in np.unique(y)])  # mean recall over the classes in y_true

    metrics = {
        'acc': float((y == p).mean()),
        'bacc': float(bacc),
        'macro_precision': macro['ppv'],
        'macro_recall': macro['sensitivity'],
        'macro_f1': float(f1('macro')),
        'macro_specificity': macro['specificity'],
        'macro_npv': macro['npv'],
    }
    if ordinal:
        metrics['weighted_kappa'] = float(cohen_kappa_score(y, p, labels=labels, weights='quadratic'))
    metrics['n'] = len(y)
    metrics['recall_per_class'] = to_list(per_class['sensitivity'])
    metrics['precision_per_class'] = to_list(per_class['ppv'])
    metrics['f1_per_class'] = [float(v) for v in f1(None)]
    metrics['specificity_per_class'] = to_list(per_class['specificity'])
    metrics['npv_per_class'] = to_list(per_class['npv'])
    return metrics

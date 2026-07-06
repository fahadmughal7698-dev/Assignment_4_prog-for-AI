"""
evaluation.py
-------------
Purpose: Provides functions to evaluate trained classification models
using Accuracy, Precision, Recall, F1-score, and Confusion Matrix, and
to visualize / tabulate the results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, ConfusionMatrixDisplay)


def evaluate_model(y_true, y_pred, pos_label='pos'):
    """Compute accuracy, precision, recall and F1-score for a model's
    predictions and return them as a dictionary."""
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, pos_label=pos_label),
        'Recall': recall_score(y_true, y_pred, pos_label=pos_label),
        'F1 Score': f1_score(y_true, y_pred, pos_label=pos_label),
    }


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path=None):
    """Plot (and optionally save) a confusion matrix heatmap for a
    given set of true/predicted labels."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return cm

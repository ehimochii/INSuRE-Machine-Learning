import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_curve, auc


def print_evaluation(model_name, y_true, y_pred):
    # Prints a confusion matrix: how many normal/anomaly rows were
    # predicted correctly vs incorrectly, plus the standard accuracy metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n{model_name} evaluation")
    print(f"{'':12}{'Pred Normal':>14}{'Pred Anomaly':>14}")
    print(f"{'True Normal':12}{tn:>14}{fp:>14}")
    print(f"{'True Anomaly':12}{fn:>14}{tp:>14}")
    print(f"Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}")


def plot_roc_curves(y_true, scores_by_model, save_path=None):
    # ROC curve plots true positive rate vs false positive rate at every
    # possible threshold, so it shows how good a model is without having
    # to pick one specific threshold. AUC closer to 1 = better overall.
    plt.figure(figsize=(7, 6))
    for model_name, scores in scores_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)
        fnr = 1 - tpr
        # EER (equal error rate) is where false positives and false
        # negatives are equally likely, a common single-number summary
        eer_idx = np.argmin(np.abs(fpr - fnr))
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
        print(f"{model_name}: AUC={roc_auc:.4f}  EER={eer:.4f}")
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()

    # save_path lets this run headlessly (e.g. from the Makefile) without
    # popping up a window and blocking; pass nothing to just show it instead
    if save_path:
        plt.savefig(save_path)
        print(f"Saved ROC figure to {save_path}")
    else:
        plt.show()

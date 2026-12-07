"""
evaluation.py
-------------
Model evaluation and comparison utilities.

Provides:
  - per-model metrics (accuracy, precision, recall, F1, AUC)
  - confusion matrix plots
  - ROC curves (multi-model overlay)
  - feature importance plots (RF)
  - comparison table
  - clinical interpretation of false-positive / false-negative trade-offs
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score,
)
import os

PLOT_DIR   = "../outputs/plots"
RESULT_DIR = "../outputs/results"
os.makedirs(PLOT_DIR,   exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Single-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model_name: str, y_true, y_pred,
                   y_prob=None, verbose: bool = True) -> dict:
    """
    Compute classification metrics and return as dict.

    Recall is emphasised because in medical diagnosis:
      - A missed stroke (False Negative) can be fatal.
      - A false alarm (False Positive) causes anxiety and further testing,
        but the patient survives.
    Therefore we prioritise recall (sensitivity) over precision.
    """
    metrics = {
        "Model":     model_name,
        "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1 Score":  round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_prob is not None:
        metrics["AUC-ROC"] = round(roc_auc_score(y_true, y_prob), 4)

    if verbose:
        print(f"\n{'='*50}")
        print(f"  {model_name}")
        print(f"{'='*50}")
        for k, v in metrics.items():
            if k != "Model":
                print(f"  {k:<12}: {v}")
        print()
        print(classification_report(y_true, y_pred,
                                    target_names=["No Stroke", "Stroke"]))
    return metrics


# ---------------------------------------------------------------------------
# 2. Confusion Matrix Plot
# ---------------------------------------------------------------------------

def plot_confusion_matrix(model_name: str, y_true, y_pred,
                          class_names=("No Stroke", "Stroke")):
    """Plot and save a styled confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"Confusion Matrix – {model_name}", fontsize=12)

    # Annotate FN / FP
    tn, fp, fn, tp = cm.ravel()
    ax.text(1.5, -0.35,
            f"TP={tp}  FP={fp}\nFN={fn}  TN={tn}",
            ha="center", fontsize=9, color="darkblue",
            transform=ax.transData)

    plt.tight_layout()
    safe_name = model_name.replace(" ", "_").lower()
    plt.savefig(f"{PLOT_DIR}/cm_{safe_name}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[eval] Confusion matrix saved for {model_name}.")


# ---------------------------------------------------------------------------
# 3. ROC Curve (multi-model overlay)
# ---------------------------------------------------------------------------

def plot_roc_curves(model_results: list):
    """
    Plot overlapping ROC curves for all models.

    Parameters
    ----------
    model_results : list of dicts, each containing:
        {'name': str, 'y_true': array, 'y_prob': array}
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    for res in model_results:
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        auc_val      = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2,
                label=f"{res['name']} (AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate (1 – Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title("ROC Curves – All Models", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[eval] ROC curves saved.")


# ---------------------------------------------------------------------------
# 4. Feature Importance (Random Forest)
# ---------------------------------------------------------------------------

def plot_feature_importance(rf_model, feature_names: list, top_n: int = 15):
    """Plot top-N feature importances from a fitted Random Forest."""
    importances = rf_model.feature_importances_
    df_imp = (
        pd.Series(importances, index=feature_names)
          .sort_values(ascending=False)
          .head(top_n)
    )
    df_imp.to_csv(f"{RESULT_DIR}/feature_importances.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(df_imp)))
    bars = ax.barh(df_imp.index[::-1], df_imp.values[::-1],
                   color=colors[::-1], edgecolor="black", alpha=0.85)
    ax.set_xlabel("Importance (Mean Decrease in Impurity)")
    ax.set_title(f"Random Forest – Top {top_n} Feature Importances")
    for bar, val in zip(bars, df_imp.values[::-1]):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/feature_importance_rf.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[eval] Feature importance plot saved.")
    return df_imp


# ---------------------------------------------------------------------------
# 5. Model comparison table
# ---------------------------------------------------------------------------

def build_comparison_table(metrics_list: list) -> pd.DataFrame:
    """
    Assemble all model metrics into one comparison table, sorted by Recall.

    Parameters
    ----------
    metrics_list : list of dicts returned by evaluate_model()

    Returns
    -------
    DataFrame saved to outputs/results/model_comparison.csv
    """
    df = pd.DataFrame(metrics_list).set_index("Model")
    df = df.sort_values("Recall", ascending=False)

    df.to_csv(f"{RESULT_DIR}/model_comparison.csv")

    print("\n" + "="*65)
    print("  MODEL COMPARISON TABLE  (sorted by Recall ↓)")
    print("="*65)
    print(df.to_string())
    print("="*65)

    # Highlight best model
    best = df["Recall"].idxmax()
    print(f"\n  ★  Best model by Recall: {best}  (Recall = {df.loc[best,'Recall']:.4f})")
    print(
        "\n  Clinical interpretation:"
        "\n  Recall (Sensitivity) measures the proportion of actual stroke patients"
        "\n  correctly identified.  A high recall means fewer missed diagnoses (False"
        "\n  Negatives), which is critical in a medical setting where an undetected"
        "\n  stroke can lead to irreversible brain damage or death."
        "\n"
        "\n  False Negatives (FN): Model predicts 'No Stroke' but patient has a stroke."
        "\n    → DANGEROUS: Patient receives no treatment."
        "\n  False Positives (FP): Model predicts 'Stroke' but patient is healthy."
        "\n    → Less harmful: Further tests are ordered, causing anxiety and cost."
        "\n"
        "\n  Therefore: Maximising Recall is the top priority for this system."
    )
    return df


# ---------------------------------------------------------------------------
# 6. PCA comparison (with vs. without PCA)
# ---------------------------------------------------------------------------

def compare_pca_performance(metrics_baseline: dict,
                             metrics_pca: dict,
                             model_name: str = "Logistic Regression"):
    """Compare model performance before and after PCA dimensionality reduction."""
    data = {
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "Without PCA": [
            metrics_baseline.get("Accuracy", 0),
            metrics_baseline.get("Precision", 0),
            metrics_baseline.get("Recall", 0),
            metrics_baseline.get("F1 Score", 0),
        ],
        "With PCA": [
            metrics_pca.get("Accuracy", 0),
            metrics_pca.get("Precision", 0),
            metrics_pca.get("Recall", 0),
            metrics_pca.get("F1 Score", 0),
        ],
    }
    df = pd.DataFrame(data).set_index("Metric")

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(df))
    w = 0.35
    ax.bar(x - w/2, df["Without PCA"], w, label="Without PCA",
           color="#4C72B0", edgecolor="black", alpha=0.85)
    ax.bar(x + w/2, df["With PCA"],    w, label="With PCA",
           color="#DD8452", edgecolor="black", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(df.index)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(f"{model_name} – Performance With vs. Without PCA")
    ax.legend()
    for xi, v1, v2 in zip(x, df["Without PCA"], df["With PCA"]):
        ax.text(xi - w/2, v1 + 0.02, f"{v1:.3f}", ha="center", fontsize=8)
        ax.text(xi + w/2, v2 + 0.02, f"{v2:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/pca_comparison_{model_name.replace(' ','_').lower()}.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    df.to_csv(f"{RESULT_DIR}/pca_comparison_{model_name.replace(' ','_').lower()}.csv")
    print(f"[eval] PCA comparison plot saved for {model_name}.")
    return df

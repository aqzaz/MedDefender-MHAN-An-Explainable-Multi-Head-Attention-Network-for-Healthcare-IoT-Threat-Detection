"""
utils.py
TrajectoryGuard: Utility Functions

Covers:
  - Random seed setting
  - Metric computation (accuracy, precision, recall, F1, AUC-ROC)
  - Confusion matrix plotting
  - ROC curve plotting
  - Privacy budget tracking (Moments Accountant)
  - Model parameter flattening/unflattening
  - Visualization helpers (training history, ablation, sensitivity)
  - Data augmentation pipeline for GPS trajectories
"""

import os
import math
import random
import pickle
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.preprocessing import label_binarize

import config


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Metrics  (Eqs. 15, 16 / Table 4)
# ============================================================

def compute_metrics(preds, labels):
    """Compute accuracy, precision, recall, F1 (macro average)."""
    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average="macro", zero_division=0)
    rec  = recall_score(labels, preds, average="macro", zero_division=0)
    f1   = f1_score(labels, preds, average="macro", zero_division=0)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def compute_auc_roc(labels, probs, num_classes=config.NUM_CLASSES):
    """One-vs-rest multi-class AUC-ROC."""
    try:
        y_bin = label_binarize(labels, classes=list(range(num_classes)))
        probs_arr = np.array(probs)
        auc = roc_auc_score(y_bin, probs_arr, average="macro", multi_class="ovr")
    except Exception:
        auc = float("nan")
    return auc


# ============================================================
# Parameter Flattening (for aggregation / personalization Eq. 20)
# ============================================================

def flatten_params(model: nn.Module) -> torch.Tensor:
    """Flatten all trainable parameters into a single 1-D tensor."""
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def unflatten_params(model: nn.Module, flat: torch.Tensor):
    """Load a flat parameter vector back into model."""
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat[offset:offset + numel].view_as(p))
        offset += numel


# ============================================================
# Privacy Budget Tracking  (Moments Accountant, Section 3.2)
# ============================================================

def moments_accountant_epsilon(
    sigma: float,
    num_rounds: int,
    sampling_rate: float = 0.75,   # average 60-90% participation
    delta: float = config.DP_DELTA
) -> float:
    """
    Tight RDP/Moments Accountant epsilon approximation (Section 3.2, [14]).
    Uses simple Gaussian mechanism composition for illustration.
    For production, use Opacus library (config REPRODUCIBILITY section).
    """
    # RDP order 1/2 * sigma^2 Gaussian bound: eps = q^2 * T / (2 * sigma^2)
    # where q = sampling_rate, T = num_rounds
    eps_rdp = (sampling_rate ** 2 * num_rounds) / (2 * sigma**2)
    # Convert RDP -> (eps, delta)-DP (add log(1/delta) correction)
    eps_dp = eps_rdp + math.log(1.0 / delta)
    return eps_dp


def track_privacy_budget(round_num: int, sigma_schedule: list) -> float:
    """
    Track cumulative privacy cost per round using adaptive sigma schedule (Eq. 9).
    Returns: total epsilon budget consumed.
    """
    total_eps = 0.0
    for t, sigma_t in enumerate(sigma_schedule[:round_num+1]):
        eps_t = moments_accountant_epsilon(sigma_t, 1)
        total_eps += eps_t
    return total_eps


# ============================================================
# Confusion Matrix Visualization
# ============================================================

def plot_confusion_matrix(labels, preds, num_classes, save_path, normalize=True):
    """Save confusion matrix as PNG (Section 4 / Figure 11 ablation)."""
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    if normalize:
        cm_plot = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    else:
        cm_plot = cm

    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(cm_plot, display_labels=list(range(num_classes)))
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format=".2f" if normalize else "d")
    ax.set_title("Confusion Matrix (TrajectoryGuard)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# ROC Curves
# ============================================================

def plot_roc_curves(labels, probs, num_classes, save_path):
    """Multi-class one-vs-rest ROC curves."""
    y_bin = label_binarize(labels, classes=list(range(num_classes)))
    probs_arr = np.array(probs)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.tab20(np.linspace(0, 1, num_classes))
    for i, color in zip(range(num_classes), colors):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs_arr[:, i])
        try:
            auc = roc_auc_score(y_bin[:, i], probs_arr[:, i])
        except Exception:
            auc = float("nan")
        ax.plot(fpr, tpr, color=color, linewidth=1.5, label=f"Class {i} (AUC={auc:.2f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest) - TrajectoryGuard")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Training History Visualization
# ============================================================

def plot_training_history(history: dict, save_dir: str):
    """Plot loss and accuracy curves over communication rounds."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    rounds = history["round"]
    ax1.plot(rounds, history["loss"], "b-", linewidth=1.5)
    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("Average Training Loss")
    ax1.set_title("Global Model Loss Convergence (Figure 8)")
    ax1.grid(True, alpha=0.3)

    if history.get("accuracy"):
        eval_rounds = rounds[::config.LOG_INTERVAL][:len(history["accuracy"])]
        ax2.plot(eval_rounds, [a*100 for a in history["accuracy"]], "g-o", linewidth=1.5)
        ax2.set_xlabel("Communication Round")
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("Model Accuracy Over Rounds")
        ax2.axhline(y=92.5, color="r", linestyle="--", label="Paper: 92.5% (GeoLife)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(save_dir, "training_history.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training history saved: {out}")


# ============================================================
# Privacy-Accuracy Trade-off Plot  (Figure 4)
# ============================================================

def plot_privacy_accuracy_tradeoff(save_path: str):
    """Reproduce Figure 4 from paper (Table 5 data)."""
    sigmas = [0.5, 1.0, 2.0]
    accs   = [91.8, 89.3, 85.6]
    epss   = [1.2,  0.9,  0.5]

    fig, ax1 = plt.subplots(figsize=(7, 5))
    bars = ax1.bar(range(len(sigmas)), accs,
                   color="#2196F3", alpha=0.8, width=0.4,
                   label="Accuracy (%)")
    ax1.set_xticks(range(len(sigmas)))
    ax1.set_xticklabels([f"sigma2={s}" for s in sigmas])
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(80, 95)
    ax1.set_xlabel("Noise Variance (sigma^2)")
    ax1.set_title("Privacy-Accuracy Trade-off (Figure 4 / Table 5)")

    ax2 = ax1.twinx()
    ax2.plot(range(len(sigmas)), epss, "o-",
             color="#FF5722", linewidth=2, markersize=8,
             label="Privacy Loss (epsilon)")
    ax2.set_ylabel("Privacy Loss (epsilon)")
    ax2.set_ylim(0, 2.0)

    lines1, lbs1 = ax1.get_legend_handles_labels()
    lines2, lbs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbs1 + lbs2, loc="lower left")
    ax1.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Ablation Study Plot  (Figure 11 / Table 10)
# ============================================================

def plot_ablation_study(save_path: str):
    """Reproduce Figure 11 from paper (Table 10 data)."""
    configs_ablate = [
        "Full TrajectoryGuard",
        "Without Gradient Compression",
        "Without DP (sigma=0)",
        "Without Personalization",
        "Without Secure Aggregation"
    ]
    geolife_acc = [92.5, 93.3, 94.6, 88.9, 92.4]
    tdrive_acc  = [90.8, 91.9, 92.7, 87.3, 90.6]
    overhead_mb = [35, 56, 35, 35, 32]

    x = np.arange(len(configs_ablate))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    width = 0.35
    ax1.bar(x - width/2, geolife_acc, width, label="GeoLife", color="#2196F3", alpha=0.85)
    ax1.bar(x + width/2, tdrive_acc,  width, label="T-Drive",  color="#4CAF50", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs_ablate, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Ablation: Accuracy Impact (Figure 11)")
    ax1.set_ylim(85, 97)
    ax1.legend()
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(x, overhead_mb, color="#FF5722", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(configs_ablate, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel("Communication Overhead per Round (MB)")
    ax2.set_title("(b) Ablation: Communication Overhead (Figure 11)")
    ax2.grid(True, axis="y", alpha=0.3)

    plt.suptitle("Ablation Study of TrajectoryGuard Components (Table 10)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Data Augmentation Pipeline  (Section 4 preprocessing)
# ============================================================

def augment_trajectory(feats: np.ndarray, noise_std: float = 0.001) -> np.ndarray:
    """
    Light augmentation for GPS trajectories:
      - Small Gaussian jitter on normalized lat/lon (simulates GPS noise)
      - Random temporal sub-sampling (drop up to 10% of points)
    Does NOT alter labels; intended for training-time augmentation.
    """
    aug = feats.copy()

    # GPS coordinate jitter (only on lat/lon cols 0 and 1)
    aug[:, 0] += np.random.normal(0, noise_std, aug.shape[0])
    aug[:, 1] += np.random.normal(0, noise_std, aug.shape[0])

    # Random drop of 0-10% of points (replace with zeros = padding)
    drop_rate = np.random.uniform(0, 0.10)
    n_drop = int(aug.shape[0] * drop_rate)
    if n_drop > 0:
        drop_idx = np.random.choice(aug.shape[0], n_drop, replace=False)
        aug[drop_idx] = 0.0

    return aug

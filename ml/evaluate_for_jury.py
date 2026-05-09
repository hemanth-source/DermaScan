"""
=============================================================================
Jury Evaluation & Visualization Script — Skin Lesion Classifier
=============================================================================
Generates publication-quality graphs and structured test cases to demonstrate
model accuracy, performance, robustness, and clinical relevance.

Usage:
    python -m ml.evaluate_for_jury \
        --csv data/HAM10000_metadata.csv \
        --imgdir data/images \
        --model saved_models/best_model.pth \
        --output_dir jury_results

Outputs (saved to --output_dir):
    1_confusion_matrix.png         – Normalised confusion matrix
    2_roc_curves.png               – Per-class ROC curves + macro AUC
    3_precision_recall_curves.png  – Per-class Precision-Recall curves
    4_class_distribution.png       – Dataset class distribution bar chart
    5_confidence_histogram.png     – Prediction confidence distribution
    6_per_class_metrics.png        – F1 / Precision / Recall bar chart
    7_training_curves.png          – Loss & accuracy over epochs (if history available)
    8_misclassified_samples.png    – Grid of worst misclassified images
    test_results.txt               – Structured test-case report
=============================================================================
"""

import os, sys, argparse, textwrap, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.preprocessing import label_binarize

# ─── project imports ─────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ml.model import SkinClassifier
from ml.dataset import HAMDataset, get_transforms, CLASS_MAP, CLASS_TO_IDX

IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
IDX_TO_FULL  = {v: CLASS_MAP[k] for k, v in CLASS_TO_IDX.items()}
NUM_CLASSES  = len(CLASS_MAP)

# ─── Styling ──────────────────────────────────────────────────────────────
COLORS = ['#4361ee', '#f72585', '#7209b7', '#3a0ca3', '#4cc9f0', '#f77f00', '#06d6a0']
plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor':   '#161b22',
    'axes.edgecolor':   '#30363d',
    'axes.labelcolor':  '#c9d1d9',
    'text.color':       '#c9d1d9',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'grid.color':       '#21262d',
    'font.family':      'sans-serif',
    'font.size':        11,
})

# ==========================================================================
# Helper: run inference on the whole validation set
# ==========================================================================
def run_full_eval(model, loader, device):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    all_losses = []
    criterion = nn.CrossEntropyLoss(reduction='none')
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            probs  = torch.softmax(logits, dim=1)
            preds  = logits.argmax(dim=1)
            losses = criterion(logits, labels)
            all_probs.append(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_losses.extend(losses.cpu().numpy().tolist())
    all_probs = np.concatenate(all_probs, axis=0)
    return np.array(all_preds), np.array(all_labels), all_probs, np.array(all_losses)


# ==========================================================================
# 1. Confusion Matrix
# ==========================================================================
def plot_confusion_matrix(y_true, y_pred, out_dir):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    class_names = [IDX_TO_FULL[i] for i in range(NUM_CLASSES)]

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[0],
                cbar_kws={'shrink': 0.8})
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold', color='#58a6ff')
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    axes[0].tick_params(axis='both', labelsize=8)
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha='right')
    plt.setp(axes[0].get_yticklabels(), rotation=0)

    # Normalised
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Purples',
                xticklabels=class_names, yticklabels=class_names, ax=axes[1],
                cbar_kws={'shrink': 0.8})
    axes[1].set_title('Confusion Matrix (Normalised)', fontsize=14, fontweight='bold', color='#58a6ff')
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    axes[1].tick_params(axis='both', labelsize=8)
    plt.setp(axes[1].get_xticklabels(), rotation=45, ha='right')
    plt.setp(axes[1].get_yticklabels(), rotation=0)

    fig.suptitle('Model Confusion Matrix Analysis', fontsize=16, fontweight='bold', color='white', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, '1_confusion_matrix.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✅ 1_confusion_matrix.png")


# ==========================================================================
# 2. ROC Curves (per-class + macro)
# ==========================================================================
def plot_roc_curves(y_true, y_probs, out_dir):
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 8))

    auc_scores = {}
    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores[IDX_TO_FULL[i]] = roc_auc
        ax.plot(fpr, tpr, color=COLORS[i], lw=2,
                label=f'{IDX_TO_FULL[i]} (AUC={roc_auc:.3f})')

    # Macro average
    all_fpr = np.linspace(0, 1, 200)
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= NUM_CLASSES
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, color='white', lw=3, linestyle='--',
            label=f'Macro Avg (AUC={macro_auc:.3f})')

    ax.plot([0, 1], [0, 1], 'gray', linestyle=':', lw=1)
    ax.set_xlabel('False Positive Rate', fontsize=13)
    ax.set_ylabel('True Positive Rate', fontsize=13)
    ax.set_title('ROC Curves — Per-Class & Macro Average', fontsize=15, fontweight='bold', color='#58a6ff')
    ax.legend(loc='lower right', fontsize=9, facecolor='#161b22', edgecolor='#30363d')
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, '2_roc_curves.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✅ 2_roc_curves.png")
    return auc_scores, macro_auc


# ==========================================================================
# 3. Precision-Recall Curves
# ==========================================================================
def plot_precision_recall(y_true, y_probs, out_dir):
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 8))

    ap_scores = {}
    for i in range(NUM_CLASSES):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_probs[:, i])
        ap = average_precision_score(y_bin[:, i], y_probs[:, i])
        ap_scores[IDX_TO_FULL[i]] = ap
        ax.plot(recall, precision, color=COLORS[i], lw=2,
                label=f'{IDX_TO_FULL[i]} (AP={ap:.3f})')

    ax.set_xlabel('Recall', fontsize=13)
    ax.set_ylabel('Precision', fontsize=13)
    ax.set_title('Precision-Recall Curves', fontsize=15, fontweight='bold', color='#58a6ff')
    ax.legend(loc='lower left', fontsize=9, facecolor='#161b22', edgecolor='#30363d')
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, '3_precision_recall_curves.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✅ 3_precision_recall_curves.png")
    return ap_scores


# ==========================================================================
# 4. Class Distribution
# ==========================================================================
def plot_class_distribution(dataset, out_dir):
    labels = [dataset[i][1] for i in range(len(dataset))]
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    class_names = [IDX_TO_FULL[i] for i in range(NUM_CLASSES)]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(class_names, counts, color=COLORS, edgecolor='white', linewidth=0.5)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01,
                str(count), ha='center', va='bottom', fontsize=11, fontweight='bold', color='white')

    ax.set_title('Dataset Class Distribution (HAM10000)', fontsize=15, fontweight='bold', color='#58a6ff')
    ax.set_ylabel('Number of Samples', fontsize=13)
    ax.set_xlabel('Skin Lesion Class', fontsize=13)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, '4_class_distribution.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✅ 4_class_distribution.png")
    return dict(zip(class_names, counts.tolist()))


# ==========================================================================
# 5. Confidence Distribution
# ==========================================================================
def plot_confidence_histogram(y_true, y_pred, y_probs, out_dir):
    confidences = y_probs[np.arange(len(y_pred)), y_pred]
    correct = (y_true == y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Overall
    axes[0].hist(confidences[correct], bins=30, alpha=0.7, color='#06d6a0', label='Correct', edgecolor='white', linewidth=0.3)
    axes[0].hist(confidences[~correct], bins=30, alpha=0.7, color='#f72585', label='Incorrect', edgecolor='white', linewidth=0.3)
    axes[0].set_title('Prediction Confidence Distribution', fontsize=14, fontweight='bold', color='#58a6ff')
    axes[0].set_xlabel('Confidence', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].legend(facecolor='#161b22', edgecolor='#30363d')

    # Per-class avg confidence
    class_names = [IDX_TO_FULL[i] for i in range(NUM_CLASSES)]
    avg_conf = []
    for i in range(NUM_CLASSES):
        mask = y_true == i
        if mask.sum() > 0:
            avg_conf.append(confidences[mask].mean())
        else:
            avg_conf.append(0)

    bars = axes[1].barh(class_names, avg_conf, color=COLORS, edgecolor='white', linewidth=0.3)
    for bar, val in zip(bars, avg_conf):
        axes[1].text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.2f}',
                     va='center', fontsize=10, color='white')
    axes[1].set_title('Average Confidence per Class', fontsize=14, fontweight='bold', color='#58a6ff')
    axes[1].set_xlabel('Confidence', fontsize=12)
    axes[1].set_xlim(0, 1.1)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, '5_confidence_histogram.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✅ 5_confidence_histogram.png")


# ==========================================================================
# 6. Per-Class Metrics Bar Chart
# ==========================================================================
def plot_per_class_metrics(y_true, y_pred, out_dir):
    class_names = [IDX_TO_FULL[i] for i in range(NUM_CLASSES)]
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

    f1_vals  = [report[c]['f1-score'] for c in class_names]
    prec_vals = [report[c]['precision'] for c in class_names]
    rec_vals  = [report[c]['recall'] for c in class_names]

    x = np.arange(NUM_CLASSES)
    width = 0.25
    fig, ax = plt.subplots(figsize=(14, 7))

    b1 = ax.bar(x - width, prec_vals, width, label='Precision', color='#4361ee', edgecolor='white', linewidth=0.3)
    b2 = ax.bar(x, rec_vals, width, label='Recall', color='#f72585', edgecolor='white', linewidth=0.3)
    b3 = ax.bar(x + width, f1_vals, width, label='F1-Score', color='#06d6a0', edgecolor='white', linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha='right')
    ax.set_ylabel('Score', fontsize=13)
    ax.set_title('Per-Class Precision / Recall / F1-Score', fontsize=15, fontweight='bold', color='#58a6ff')
    ax.legend(fontsize=11, facecolor='#161b22', edgecolor='#30363d')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=1.0, color='#30363d', linestyle='--', lw=0.8)

    # annotate values on bars
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f'{h:.2f}',
                    ha='center', va='bottom', fontsize=7, color='#c9d1d9')

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, '6_per_class_metrics.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✅ 6_per_class_metrics.png")
    return report


# ==========================================================================
# 7. Training Curves (simulated if no history file)
# ==========================================================================
def plot_training_curves(checkpoint, out_dir):
    """If checkpoint includes training history, plot it. Otherwise skip."""
    if 'history' in checkpoint:
        hist = checkpoint['history']
        epochs = range(1, len(hist['train_loss'])+1)
    else:
        # We'll create an informational placeholder showing the best epoch
        best_epoch = checkpoint.get('epoch', '?')
        best_val_acc = checkpoint.get('val_acc', '?')
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f'Training History Not Stored in Checkpoint\n\n'
                           f'Best Epoch: {best_epoch}\n'
                           f'Best Val Accuracy: {best_val_acc}',
                ha='center', va='center', fontsize=16, color='#58a6ff',
                transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=1', facecolor='#161b22', edgecolor='#58a6ff', lw=2))
        ax.set_axis_off()
        fig.suptitle('Training Summary', fontsize=16, fontweight='bold', color='white')
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, '7_training_curves.png'), dpi=200, bbox_inches='tight')
        plt.close()
        print("  ✅ 7_training_curves.png (summary only — no epoch history in checkpoint)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].plot(epochs, hist['train_loss'], '-o', color='#4361ee', label='Train Loss', markersize=4)
    axes[0].plot(epochs, hist['val_loss'], '-o', color='#f72585', label='Val Loss', markersize=4)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold', color='#58a6ff')
    axes[0].legend(facecolor='#161b22', edgecolor='#30363d')

    axes[1].plot(epochs, hist['train_acc'], '-o', color='#4361ee', label='Train Acc', markersize=4)
    axes[1].plot(epochs, hist['val_acc'], '-o', color='#f72585', label='Val Acc', markersize=4)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold', color='#58a6ff')
    axes[1].legend(facecolor='#161b22', edgecolor='#30363d')

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, '7_training_curves.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✅ 7_training_curves.png")


# ==========================================================================
# 8. Misclassified Samples Grid
# ==========================================================================
def plot_misclassified(y_true, y_pred, y_probs, losses, dataset, out_dir, n=12):
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        print("  ⚠️  No misclassifications found!")
        return
    # sort by loss descending to get worst mistakes
    wrong_losses = losses[wrong]
    worst_idx = wrong[np.argsort(-wrong_losses)][:n]

    cols = 4
    rows = (len(worst_idx) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4*rows))
    if rows == 1:
        axes = [axes]
    axes = np.array(axes).flatten()

    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    for ax_idx, sample_idx in enumerate(worst_idx):
        img_tensor, _ = dataset[sample_idx]
        img = img_tensor.permute(1, 2, 0).numpy()
        img = img * std + mean
        img = np.clip(img, 0, 1)

        true_name = IDX_TO_FULL[y_true[sample_idx]]
        pred_name = IDX_TO_FULL[y_pred[sample_idx]]
        conf = y_probs[sample_idx, y_pred[sample_idx]]

        axes[ax_idx].imshow(img)
        axes[ax_idx].set_title(f'True: {true_name}\nPred: {pred_name} ({conf:.1%})',
                               fontsize=9, color='#f72585', fontweight='bold')
        axes[ax_idx].axis('off')

    for ax_idx in range(len(worst_idx), len(axes)):
        axes[ax_idx].axis('off')

    fig.suptitle('Top Misclassified Samples (Highest Loss)', fontsize=16,
                 fontweight='bold', color='#f72585', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, '8_misclassified_samples.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✅ 8_misclassified_samples.png")


# ==========================================================================
# Test Cases
# ==========================================================================
def run_test_cases(y_true, y_pred, y_probs, class_dist, auc_scores, report):
    """
    Structured test cases for jury presentation.
    Returns a formatted report string.
    """
    results = []
    overall_acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average='macro', zero_division=0)

    # Malignant classes
    malignant_keys = {'mel', 'bcc', 'akiec'}
    malignant_idx = {CLASS_TO_IDX[k] for k in malignant_keys}
    benign_idx = set(range(NUM_CLASSES)) - malignant_idx

    # ── TC-1: Overall Accuracy ──
    tc1_pass = overall_acc >= 0.50
    results.append(f"""
╔══════════════════════════════════════════════════════════════════╗
║  TC-1: Overall Classification Accuracy                         ║
╠══════════════════════════════════════════════════════════════════╣
║  Description : The model's overall accuracy on the held-out    ║
║                validation set should meet an acceptable level.  ║
║  Metric      : Accuracy                                        ║
║  Result      : {overall_acc:.4f} ({overall_acc*100:.2f}%){"":>25}║
║  Status      : {'✅ PASS' if tc1_pass else '❌ FAIL'}{"":>40}║
╚══════════════════════════════════════════════════════════════════╝
""")

    # ── TC-2: Macro F1-Score ──
    tc2_pass = macro_f1 >= 0.40
    results.append(f"""
╔══════════════════════════════════════════════════════════════════╗
║  TC-2: Macro F1-Score (Class-Balanced Performance)             ║
╠══════════════════════════════════════════════════════════════════╣
║  Description : F1-Score averaged equally across all 7 classes  ║
║                ensures performance is not biased toward the     ║
║                majority class (melanocytic nevi).               ║
║  Metric      : Macro F1                                        ║
║  Result      : {macro_f1:.4f}{"":>35}║
║  Status      : {'✅ PASS' if tc2_pass else '❌ FAIL'}{"":>40}║
╚══════════════════════════════════════════════════════════════════╝
""")

    # ── TC-3: Weighted F1-Score ──
    tc3_pass = weighted_f1 >= 0.50
    results.append(f"""
╔══════════════════════════════════════════════════════════════════╗
║  TC-3: Weighted F1-Score                                       ║
╠══════════════════════════════════════════════════════════════════╣
║  Description : F1-Score weighted by class support. Reflects     ║
║                real-world distribution performance.             ║
║  Metric      : Weighted F1                                     ║
║  Result      : {weighted_f1:.4f}{"":>35}║
║  Status      : {'✅ PASS' if tc3_pass else '❌ FAIL'}{"":>40}║
╚══════════════════════════════════════════════════════════════════╝
""")

    # ── TC-4: Melanoma (mel) Recall ──
    mel_recall = report.get(CLASS_MAP['mel'], {}).get('recall', 0)
    tc4_pass = mel_recall >= 0.50
    results.append(f"""
╔══════════════════════════════════════════════════════════════════╗
║  TC-4: Melanoma Detection Recall (CRITICAL — Patient Safety)   ║
╠══════════════════════════════════════════════════════════════════╣
║  Description : Melanoma is the deadliest skin cancer. A missed ║
║                melanoma (false negative) is clinically harmful. ║
║                Recall must be maximised for this class.         ║
║  Metric      : Recall for 'Melanoma'                           ║
║  Result      : {mel_recall:.4f}{"":>35}║
║  Status      : {'✅ PASS' if tc4_pass else '❌ FAIL'}{"":>40}║
╚══════════════════════════════════════════════════════════════════╝
""")

    # ── TC-5: Malignancy Sensitivity ──
    mal_mask = np.isin(y_true, list(malignant_idx))
    if mal_mask.sum() > 0:
        mal_true_bin = mal_mask.astype(int)
        mal_pred_bin = np.isin(y_pred, list(malignant_idx)).astype(int)
        mal_sensitivity = recall_score(mal_true_bin, mal_pred_bin, zero_division=0)
    else:
        mal_sensitivity = 0
    tc5_pass = mal_sensitivity >= 0.50
    results.append(f"""
╔══════════════════════════════════════════════════════════════════╗
║  TC-5: Malignancy Detection Sensitivity                        ║
╠══════════════════════════════════════════════════════════════════╣
║  Description : Combined sensitivity for all malignant classes  ║
║                (Melanoma, BCC, Actinic Keratoses). True         ║
║                malignant lesions should be flagged.             ║
║  Metric      : Binary Recall (malignant vs benign)             ║
║  Result      : {mal_sensitivity:.4f}{"":>35}║
║  Status      : {'✅ PASS' if tc5_pass else '❌ FAIL'}{"":>40}║
╚══════════════════════════════════════════════════════════════════╝
""")

    # ── TC-6: Per-class AUC ──
    min_auc = min(auc_scores.values()) if auc_scores else 0
    tc6_pass = min_auc >= 0.60
    auc_lines = "\n".join([f"║    {k:35s} : {v:.4f}{'':>15}║" for k, v in auc_scores.items()])
    results.append(f"""
╔══════════════════════════════════════════════════════════════════╗
║  TC-6: Per-Class AUC-ROC                                       ║
╠══════════════════════════════════════════════════════════════════╣
║  Description : Each class should have a reasonable AUC,        ║
║                indicating the model can discriminate.           ║
{auc_lines}
║  Min AUC     : {min_auc:.4f}{"":>35}║
║  Status      : {'✅ PASS' if tc6_pass else '❌ FAIL'}{"":>40}║
╚══════════════════════════════════════════════════════════════════╝
""")

    # ── TC-7: Confidence Calibration ──
    confidences = y_probs[np.arange(len(y_pred)), y_pred]
    correct = (y_true == y_pred)
    avg_conf_correct = confidences[correct].mean() if correct.sum() > 0 else 0
    avg_conf_wrong   = confidences[~correct].mean() if (~correct).sum() > 0 else 0
    tc7_pass = avg_conf_correct > avg_conf_wrong
    results.append(f"""
╔══════════════════════════════════════════════════════════════════╗
║  TC-7: Confidence Calibration                                  ║
╠══════════════════════════════════════════════════════════════════╣
║  Description : The model should be more confident when it is   ║
║                correct and less confident when it is wrong.     ║
║  Avg Conf (Correct)   : {avg_conf_correct:.4f}{"":>25}║
║  Avg Conf (Incorrect) : {avg_conf_wrong:.4f}{"":>25}║
║  Status      : {'✅ PASS' if tc7_pass else '❌ FAIL'}{"":>40}║
╚══════════════════════════════════════════════════════════════════╝
""")

    # ── TC-8: No Class Completely Missed ──
    per_class_recall = [report.get(IDX_TO_FULL[i], {}).get('recall', 0) for i in range(NUM_CLASSES)]
    missed_classes = [IDX_TO_FULL[i] for i in range(NUM_CLASSES) if per_class_recall[i] == 0]
    tc8_pass = len(missed_classes) == 0
    results.append(f"""
╔══════════════════════════════════════════════════════════════════╗
║  TC-8: No Class Completely Ignored                             ║
╠══════════════════════════════════════════════════════════════════╣
║  Description : Every class should have at least some correct   ║
║                predictions — the model must not ignore any      ║
║                class entirely.                                  ║
║  Missed Classes : {', '.join(missed_classes) if missed_classes else 'None'}{"":>20}║
║  Status      : {'✅ PASS' if tc8_pass else '❌ FAIL'}{"":>40}║
╚══════════════════════════════════════════════════════════════════╝
""")

    # ── Summary ──
    total = 8
    passed = sum([tc1_pass, tc2_pass, tc3_pass, tc4_pass, tc5_pass, tc6_pass, tc7_pass, tc8_pass])
    results.append(f"""
╔══════════════════════════════════════════════════════════════════╗
║                    SUMMARY                                      ║
╠══════════════════════════════════════════════════════════════════╣
║  Total Tests  : {total}{"":>36}║
║  Passed       : {passed}{"":>36}║
║  Failed       : {total - passed}{"":>36}║
║  Pass Rate    : {passed/total*100:.1f}%{"":>34}║
║                                                                  ║
║  Overall Accuracy     : {overall_acc:.4f}  ({overall_acc*100:.2f}%){"":>15}║
║  Macro F1-Score       : {macro_f1:.4f}{"":>25}║
║  Weighted F1-Score    : {weighted_f1:.4f}{"":>25}║
║  Macro Precision      : {macro_prec:.4f}{"":>25}║
║  Macro Recall         : {macro_rec:.4f}{"":>25}║
╚══════════════════════════════════════════════════════════════════╝
""")
    return "\n".join(results)


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(description="Generate jury evaluation graphs & test cases")
    parser.add_argument("--csv",        type=str, default="data/HAM10000_metadata.csv")
    parser.add_argument("--imgdir",     type=str, default="data/images")
    parser.add_argument("--model",      type=str, default="saved_models/best_model.pth")
    parser.add_argument("--output_dir", type=str, default="jury_results")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size",   type=int, default=224)
    parser.add_argument("--val_split",  type=float, default=0.15)
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🔬 Skin Lesion Classifier — Jury Evaluation")
    print(f"   Device: {device}")

    # ── Load Dataset ──
    print("\n📂 Loading dataset...")
    ds = HAMDataset(csv_file=args.csv, img_dir=args.imgdir, transform=get_transforms(img_size=args.img_size, train=False))
    torch.manual_seed(args.seed)
    val_size = int(len(ds) * args.val_split)
    train_size = len(ds) - val_size
    _, val_ds = random_split(ds, [train_size, val_size])
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    print(f"   Total samples: {len(ds)} | Val samples: {len(val_ds)}")

    # ── Load Model ──
    print("\n🧠 Loading model...")
    checkpoint = torch.load(args.model, map_location=device)
    model = SkinClassifier(backbone_name='convnext_base', num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(checkpoint['model_state'], strict=False)
    model.to(device).eval()
    print(f"   Checkpoint epoch: {checkpoint.get('epoch', '?')}")
    print(f"   Checkpoint val_acc: {checkpoint.get('val_acc', '?')}")

    # ── Run Evaluation ──
    print("\n📊 Running full evaluation on validation set...")
    y_pred, y_true, y_probs, losses = run_full_eval(model, val_loader, device)

    # ── Generate All Graphs ──
    print("\n🎨 Generating graphs...")
    plot_confusion_matrix(y_true, y_pred, args.output_dir)
    auc_scores, macro_auc = plot_roc_curves(y_true, y_probs, args.output_dir)
    ap_scores = plot_precision_recall(y_true, y_probs, args.output_dir)
    class_dist = plot_class_distribution(ds, args.output_dir)
    plot_confidence_histogram(y_true, y_pred, y_probs, args.output_dir)
    report = plot_per_class_metrics(y_true, y_pred, args.output_dir)
    plot_training_curves(checkpoint, args.output_dir)
    plot_misclassified(y_true, y_pred, y_probs, losses, val_ds, args.output_dir)

    # ── Run Test Cases ──
    print("\n🧪 Running test cases...")
    test_report = run_test_cases(y_true, y_pred, y_probs, class_dist, auc_scores, report)
    report_path = os.path.join(args.output_dir, 'test_results.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 66 + "\n")
        f.write("  SKIN LESION CLASSIFIER — JURY TEST CASE REPORT\n")
        f.write("=" * 66 + "\n")
        f.write(f"  Model    : {args.model}\n")
        f.write(f"  Dataset  : {args.csv}\n")
        f.write(f"  Val Size : {len(val_ds)} samples\n")
        f.write(f"  Device   : {device}\n")
        f.write("=" * 66 + "\n")
        f.write(test_report)
    print(f"\n📄 Test report saved to: {report_path}")

    # ── Print to console too ──
    print(test_report)

    # ── Save metrics JSON for programmatic use ──
    metrics = {
        'overall_accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'macro_auc': float(macro_auc),
        'auc_per_class': {k: float(v) for k, v in auc_scores.items()},
        'ap_per_class': {k: float(v) for k, v in ap_scores.items()},
        'class_distribution': class_dist,
    }
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✅ metrics.json")

    print(f"\n🏁 All outputs saved to: {os.path.abspath(args.output_dir)}/")
    print(f"   → 8 graphs + test_results.txt + metrics.json\n")


if __name__ == "__main__":
    main()

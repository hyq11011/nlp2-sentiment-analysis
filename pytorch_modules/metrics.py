# -*- coding: utf-8 -*-
"""评估指标与混淆矩阵绘制。"""
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if os.name == "nt":
    for _font in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(_font):
            matplotlib.font_manager.fontManager.addfont(_font)
            matplotlib.rcParams["font.family"] = matplotlib.font_manager.FontProperties(fname=_font).get_name()
            break
matplotlib.rcParams["axes.unicode_minus"] = False


def run_eval(model, loader, device, criterion=None):
    """在给定 DataLoader 上推理，返回 (loss, labels, preds, probs)。"""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            X, y = batch[0].to(device), batch[1].to(device)
            logits = model(X)
            if criterion is not None:
                total_loss += criterion(logits, y).item() * X.size(0)
            probs = torch.softmax(logits, dim=1)
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    loss = total_loss / max(len(all_labels), 1)
    return loss, np.array(all_labels), np.array(all_preds), np.array(all_probs)


def compute_metrics(y_true, y_pred, class_names=("负面", "正面")):
    """返回 accuracy / macro-F1 / 混淆矩阵 / 分类报告。"""
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=list(class_names), digits=4, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "per_class": {
            name: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
            for name, (p, r, f, s) in zip(
                class_names, _per_class_scores(y_true, y_pred)
            )
        },
    }


def _per_class_scores(y_true, y_pred):
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return list(zip(p, r, f, s))


def save_confusion_matrix(cm, path, class_names=("负面", "正面"), title="混淆矩阵"):
    """绘制并保存混淆矩阵热力图。"""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    threshold = cm.max() / 2.0 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_training_curves(history, path, title="训练曲线"):
    """绘制 loss / accuracy / macro-F1 三联曲线。"""
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="train_loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="val_loss")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], marker="o", label="train_acc")
    axes[1].plot(epochs, history["val_acc"], marker="s", label="val_acc")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()

    axes[2].plot(epochs, history["val_macro_f1"], marker="^", color="#c0504d", label="val_macro_f1")
    if history.get("best_epoch"):
        axes[2].axvline(history["best_epoch"], linestyle="--", color="gray", alpha=0.7, label="best epoch")
    axes[2].set_title("Macro-F1"); axes[2].set_xlabel("Epoch"); axes[2].legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

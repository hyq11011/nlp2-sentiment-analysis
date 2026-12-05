# -*- coding: utf-8 -*-
"""训练主流程：一次调用产出全部训练产物。

产物清单（写入 out_dir）：
    best_model.pt            最佳轮次权重
    model_config.json        类别顺序、词表大小、序列长度、结构超参、最佳轮次
    training_history.json    每轮训练/验证指标与最佳轮次
    training_curves.png      loss / accuracy / macro-F1 曲线
    test_metrics.json        独立测试集指标、混淆矩阵、分类报告
    confusion_matrix.png     混淆矩阵热力图
    cpu_verification.json    CPU 重新加载权重后与训练设备预测的一致性检查
"""
import os
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data_loader import ReviewDataset, load_arrays, MAX_SEQ_LEN
from .metrics import run_eval, compute_metrics, save_confusion_matrix, save_training_curves
from .model import build_model, MODEL_TITLES

DEFAULT_CONFIG = {
    "model": "bilstm_attn",
    "mode": "full",
    "epochs": 8,
    "batch_size": 128,
    "lr": 1e-3,
    "device": "auto",
    "seed": 42,
    "embed_dim": 128,
    "hidden_dim": 128,
    "dropout": 0.5,
    "smoke_train": 2000,
    "smoke_val": 500,
    "smoke_test": 500,
}


def resolve_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return name


def _snapshot(arrays, mode, cfg):
    """smoke 模式只用一小部分样本，保证一分钟内完成整条链路。"""
    if mode != "smoke":
        return arrays
    out = dict(arrays)
    for split, key in (("train", "smoke_train"), ("val", "smoke_val"), ("test", "smoke_test")):
        n = cfg[key]
        out[f"X_{split}"] = arrays[f"X_{split}"][:n]
        out[f"y_{split}"] = arrays[f"y_{split}"][:n]
    return out


def run_training(data_dir, out_dir, config=None, on_progress=None, should_stop=None):
    """执行训练与评估，返回结果摘要字典。"""
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update({k: v for k, v in config.items() if v is not None})
    os.makedirs(out_dir, exist_ok=True)

    device = resolve_device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    arrays = _snapshot(load_arrays(data_dir), cfg["mode"], cfg)
    word2idx = arrays["word2idx"]
    vocab_size = len(word2idx)
    max_seq_len = int(arrays["meta"].get("max_seq_len", MAX_SEQ_LEN)) if arrays["meta"] else MAX_SEQ_LEN

    train_ds = ReviewDataset(arrays["X_train"], arrays["y_train"])
    val_ds = ReviewDataset(arrays["X_val"], arrays["y_val"])
    test_ds = ReviewDataset(arrays["X_test"], arrays["y_test"])
    bs = int(cfg["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs)
    test_loader = DataLoader(test_ds, batch_size=bs)

    model = build_model(cfg["model"], vocab_size, embed_dim=cfg["embed_dim"],
                        hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
               "val_macro_f1": [], "epoch_time_sec": []}
    best_val_f1, best_epoch = -1.0, 0
    best_path = os.path.join(out_dir, "best_model.pt")
    t_start = time.time()

    total_epochs = int(cfg["epochs"])
    for epoch in range(1, total_epochs + 1):
        if should_stop is not None and should_stop():
            break
        model.train()
        t0 = time.time()
        total_loss, correct, seen = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * X.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            seen += X.size(0)

        train_loss = total_loss / max(seen, 1)
        train_acc = correct / max(seen, 1)
        val_loss, y_val, p_val, _ = run_eval(model, val_loader, device, criterion)
        val_metrics = compute_metrics(y_val, p_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        history["epoch_time_sec"].append(round(time.time() - t0, 2))

        improved = val_metrics["macro_f1"] > best_val_f1
        if improved:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), best_path)

        if on_progress:
            on_progress({
                "epoch": epoch,
                "total_epochs": total_epochs,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_metrics["accuracy"], 4),
                "val_macro_f1": round(val_metrics["macro_f1"], 4),
                "best_epoch": best_epoch,
                "best_val_macro_f1": round(best_val_f1, 4),
                "epoch_time_sec": history["epoch_time_sec"][-1],
            })
        print(f"Epoch {epoch:02d}/{total_epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"| val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
              f"val_macroF1={val_metrics['macro_f1']:.4f} | {time.time() - t0:.1f}s"
              + (" *" if improved else ""))

    train_time = round(time.time() - t_start, 2)

    # ---------- 用最佳权重评估独立测试集 ----------
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    t_infer0 = time.time()
    test_loss, y_true, y_pred, y_prob = run_eval(model, test_loader, device, criterion)
    infer_time = round(time.time() - t_infer0, 3)
    test_metrics = compute_metrics(y_true, y_pred)

    save_confusion_matrix(np.array(test_metrics["confusion_matrix"]),
                          os.path.join(out_dir, "confusion_matrix.png"))
    save_training_curves(history, os.path.join(out_dir, "training_curves.png"),
                         title=f"{MODEL_TITLES.get(cfg['model'], cfg['model'])} 训练曲线")

    # ---------- CPU 一致性检查 ----------
    cpu_check = _cpu_verification(model, arrays["X_test"], device, best_path, cfg)

    # ---------- 写出配置与指标 ----------
    model_config = {
        "model": cfg["model"],
        "model_title": MODEL_TITLES.get(cfg["model"], cfg["model"]),
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "num_classes": 2,
        "class_names": arrays["meta"].get("class_names", ["负面", "正面"]),
        "embed_dim": cfg["embed_dim"],
        "hidden_dim": cfg["hidden_dim"],
        "dropout": cfg["dropout"],
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 6),
        "decision_rule": "取类别概率较高者 (argmax)",
        "pad_index": 0,
        "unk_index": 1,
        "trained_with": {"mode": cfg["mode"], "device": device, "batch_size": bs,
                         "lr": cfg["lr"], "epochs": total_epochs, "seed": cfg["seed"]},
    }
    with open(os.path.join(out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(model_config, f, ensure_ascii=False, indent=2)

    history_out = {
        "model": cfg["model"],
        "mode": cfg["mode"],
        "device": device,
        "epochs_run": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 6),
        "train_time_sec": train_time,
        "history": history,
    }
    with open(os.path.join(out_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history_out, f, ensure_ascii=False, indent=2)

    metrics_out = {
        "model": cfg["model"],
        "model_title": MODEL_TITLES.get(cfg["model"], cfg["model"]),
        "mode": cfg["mode"],
        "device": device,
        "best_epoch": best_epoch,
        "test_size": int(len(y_true)),
        "test_loss": round(float(test_loss), 6),
        "accuracy": round(test_metrics["accuracy"], 6),
        "macro_f1": round(test_metrics["macro_f1"], 6),
        "infer_time_sec": infer_time,
        "confusion_matrix": test_metrics["confusion_matrix"],
        "per_class": test_metrics["per_class"],
        "classification_report": test_metrics["classification_report"],
        "train_size": int(len(arrays["y_train"])),
        "val_size": int(len(arrays["y_val"])),
    }
    with open(os.path.join(out_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "cpu_verification.json"), "w", encoding="utf-8") as f:
        json.dump(cpu_check, f, ensure_ascii=False, indent=2)

    return {
        "out_dir": out_dir,
        "model": cfg["model"],
        "model_title": MODEL_TITLES.get(cfg["model"], cfg["model"]),
        "mode": cfg["mode"],
        "device": device,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 6),
        "test_accuracy": round(test_metrics["accuracy"], 6),
        "test_macro_f1": round(test_metrics["macro_f1"], 6),
        "infer_time_sec": infer_time,
        "train_time_sec": train_time,
        "confusion_matrix": test_metrics["confusion_matrix"],
        "cpu_verification": cpu_check,
    }


def _cpu_verification(model, X_test, train_device, best_path, cfg):
    """把权重加载到 CPU 后重新推理，确认与训练设备上结果一致。"""
    try:
        n = min(32, len(X_test))
        sample = torch.from_numpy(np.asarray(X_test[:n])).long()
        model.eval()
        with torch.no_grad():
            ref = torch.softmax(model.to(train_device)(sample.to(train_device)), dim=1).cpu()

        cpu_model = build_model(cfg["model"], model.vocab_size if hasattr(model, "vocab_size") else
                                model.embedding.num_embeddings,
                                embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"],
                                dropout=cfg["dropout"])
        state = torch.load(best_path, map_location="cpu", weights_only=True)
        cpu_model.load_state_dict(state)
        cpu_model.eval()
        with torch.no_grad():
            on_cpu = torch.softmax(cpu_model(sample), dim=1)

        max_diff = float((ref - on_cpu).abs().max().item())
        agreement = float((ref.argmax(dim=1) == on_cpu.argmax(dim=1)).float().mean().item())
        same_pred = agreement == 1.0
        tolerance = 1e-3
        return {
            "checked": True,
            "samples": n,
            "train_device": train_device,
            "max_abs_diff": round(max_diff, 8),
            "prediction_agreement": agreement,
            "same_predictions": same_pred,
            "tolerance": tolerance,
            "passed": same_pred and max_diff < tolerance,
            "note": "GPU 与 CPU 的浮点累加顺序不同，允许 1e-3 内的概率差异；预测类别必须完全一致。",
        }
    except Exception as exc:  # pragma: no cover - 仅记录失败原因
        return {"checked": False, "error": repr(exc), "passed": False}

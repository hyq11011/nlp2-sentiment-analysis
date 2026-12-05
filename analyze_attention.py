# -*- coding: utf-8 -*-
"""注意力可解释性分析：取测试集样本，画出模型关注词的权重热力图。

用 outputs/training/full 的权重（BiLSTM + Attention），对测试集逐条前向，
取 3 条正面 + 3 条负面（长度 6–25 个词）样本，输出：
    outputs/analysis/attention_heatmap.png    每个词一格，颜色深浅 = 注意力权重
    outputs/analysis/attention_samples.json   原句、真实标签、预测、Top-3 关注词

用法：
    python analyze_attention.py
    python analyze_attention.py --device cpu --samples 8
"""
import os
import json
import argparse

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from pytorch_modules.data_loader import load_arrays
from pytorch_modules.model import build_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
RUN_DIR = os.path.join(BASE_DIR, "outputs", "training", "full")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "analysis")
LABELS = ["负面", "正面"]


def setup_font():
    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
                 "/System/Library/Fonts/PingFang.ttc"):
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return
    plt.rcParams["axes.unicode_minus"] = False


def load_model(device):
    with open(os.path.join(RUN_DIR, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = build_model(cfg["model"], cfg["vocab_size"],
                        embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"],
                        dropout=cfg["dropout"])
    state = torch.load(os.path.join(RUN_DIR, "best_model.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model.to(device), cfg


def pick_samples(arrays, per_class=3, min_len=6, max_len=25):
    X, y = arrays["X_test"], arrays["y_test"]
    idx2word = {v: k for k, v in arrays["word2idx"].items()}
    picked = []
    for label in (1, 0):
        count = 0
        for row, gold in zip(X, y):
            tokens = [idx2word.get(int(i), "<unk>") for i in row if int(i) > 1]
            if int(gold) != label or not (min_len <= len(tokens) <= max_len):
                continue
            picked.append({"tokens": tokens, "gold": int(gold)})
            count += 1
            if count >= per_class:
                break
    return picked


def main():
    parser = argparse.ArgumentParser(description="注意力可解释性分析")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int, default=3, help="每类取几条")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    setup_font()
    arrays = load_arrays(DATA_DIR)
    model, cfg = load_model(args.device)
    samples = pick_samples(arrays, per_class=args.samples)

    rows = []
    for item in samples:
        ids = [arrays["word2idx"].get(t, 1) for t in item["tokens"]]
        ids = (ids + [0] * cfg["max_seq_len"])[: cfg["max_seq_len"]]
        x = torch.tensor([ids], dtype=torch.long, device=args.device)
        with torch.no_grad():
            logits, attn = model(x, return_attn=True)
            prob = torch.softmax(logits, dim=1)[0].cpu().numpy()
        weights = attn[0, : len(item["tokens"])].cpu().numpy()
        weights = weights / max(weights.sum(), 1e-9)
        pred = int(np.argmax(prob))
        order = np.argsort(-weights)[:3]
        rows.append({
            "tokens": item["tokens"],
            "gold": item["gold"],
            "gold_label": LABELS[item["gold"]],
            "pred": pred,
            "pred_label": LABELS[pred],
            "correct": pred == item["gold"],
            "prob": {"负面": round(float(prob[0]), 4), "正面": round(float(prob[1]), 4)},
            "attention": [round(float(w), 4) for w in weights],
            "top3": [item["tokens"][i] for i in order],
        })

    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(11, 1.05 * n + 0.9))
    if n == 1:
        axes = [axes]
    for ax, row in zip(axes, rows):
        w = np.array(row["attention"])[None, :]
        ax.imshow(w, cmap="Reds", aspect="auto", vmin=0, vmax=max(0.12, float(w.max())))
        ax.set_xticks(range(len(row["tokens"])))
        ax.set_xticklabels(row["tokens"], fontsize=11)
        ax.set_yticks([])
        mark = "对" if row["correct"] else "错"
        ax.set_ylabel(f"{row['gold_label']}→{row['pred_label']}\n{mark}", fontsize=10, rotation=0,
                      ha="right", va="center", labelpad=28)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("BiLSTM+Attention 关注词权重（颜色越深权重越大）", fontsize=14)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.96))
    heatmap_path = os.path.join(OUT_DIR, "attention_heatmap.png")
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)

    summary = {
        "run": "outputs/training/full",
        "model": cfg["model_title"],
        "samples": rows,
        "accuracy_on_samples": round(sum(r["correct"] for r in rows) / n, 4) if n else None,
        "note": "权重为 softmax 归一化后的注意力分布；Top-3 为权重最高的三个词。",
    }
    with open(os.path.join(OUT_DIR, "attention_samples.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    for row in rows:
        print(f"{row['gold_label']}→{row['pred_label']} {'对' if row['correct'] else '错'} "
              f"| {'/'.join(row['tokens'])} | Top3={'/'.join(row['top3'])}")
    print("产物：", heatmap_path)


if __name__ == "__main__":
    main()

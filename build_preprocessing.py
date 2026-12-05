# -*- coding: utf-8 -*-
"""生成预处理阶段的图表与说明文件：outputs/preprocessing/。

产物：
    preprocessing.json          数据来源、划分、词表、长度统计
    length_distribution.png     分词后评论长度分布
    category_distribution.png   各品类正负样本对比
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
RAW_CSV = os.path.join(BASE_DIR, "data", "online_shopping_10_cats.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "preprocessing")

if os.name == "nt":
    for _font in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(_font):
            matplotlib.font_manager.fontManager.addfont(_font)
            matplotlib.rcParams["font.family"] = matplotlib.font_manager.FontProperties(fname=_font).get_name()
            break
matplotlib.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta_path = os.path.join(DATA_DIR, "meta.json")
    if not os.path.exists(meta_path):
        raise SystemExit("未找到 data/processed/meta.json，请先运行：python train_sentiment.py --prepare")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    lengths = None
    tokens_path = os.path.join(DATA_DIR, "train_tokens.pkl")
    if os.path.exists(tokens_path):
        import pickle
        with open(tokens_path, "rb") as f:
            lengths = np.array([len(t) for t in pickle.load(f)])

    # ---------- 长度分布 ----------
    if lengths is not None:
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        clipped = np.clip(lengths, 0, 100)
        ax.hist(clipped, bins=40, color="#1f3a5f", alpha=0.85, edgecolor="white")
        ax.axvline(meta["max_seq_len"], color="#c0504d", linestyle="--", linewidth=1.6,
                   label=f"截断长度 {meta['max_seq_len']}")
        ax.set_xlabel("分词后词数")
        ax.set_ylabel("样本数")
        ax.set_title(f"训练集评论长度分布（中位数 {int(np.median(lengths))} 词，均值 {lengths.mean():.1f} 词）")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "length_distribution.png"), dpi=150)
        plt.close(fig)

    # ---------- 品类 × 标签 ----------
    df = pd.read_csv(RAW_CSV)
    df = df.dropna(subset=["review"]).drop_duplicates(subset=["review"])
    pivot = df.groupby(["cat", "label"]).size().unstack(fill_value=0).sort_values(0, ascending=False)

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    cats = list(pivot.index)
    x = np.arange(len(cats))
    neg = pivot.get(0, pd.Series([0] * len(cats), index=pivot.index)).values
    pos = pivot.get(1, pd.Series([0] * len(cats), index=pivot.index)).values
    ax.bar(x - 0.2, neg, width=0.38, label="负面", color="#c0504d")
    ax.bar(x + 0.2, pos, width=0.38, label="正面", color="#2e7d5b")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel("样本数")
    ax.set_title("各品类正负样本数量")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "category_distribution.png"), dpi=150)
    plt.close(fig)

    summary = {
        "dataset": "online_shopping_10_cats（SophonPlus/ChineseNlpCorpus）",
        "source_file": "data/online_shopping_10_cats.csv",
        "raw_rows": meta.get("raw_rows"),
        "valid_rows": meta.get("valid_rows"),
        "split": {
            "train": meta.get("train_size"),
            "val": meta.get("val_size"),
            "test": meta.get("test_size"),
            "strategy": "按标签分层 8:1:1，random_state=42",
        },
        "vocab": {
            "size": meta.get("vocab_size"),
            "min_word_freq": meta.get("min_word_freq"),
            "max_seq_len": meta.get("max_seq_len"),
            "pad_index": 0,
            "unk_index": 1,
        },
        "token_length": meta.get("token_length"),
        "exempted_stopwords": meta.get("exempted_stopwords"),
        "category_counts": meta.get("category_counts"),
        "figures": ["length_distribution.png", "category_distribution.png"],
    }
    with open(os.path.join(OUT_DIR, "preprocessing.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("已生成：", OUT_DIR)
    for name in os.listdir(OUT_DIR):
        print("  -", name)


if __name__ == "__main__":
    main()

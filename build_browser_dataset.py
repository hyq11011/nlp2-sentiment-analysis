# -*- coding: utf-8 -*-
"""导出浏览器训练用的小样本数据集。

浏览器内训练（TensorFlow.js）不能吃 50k 条 × 128 词的完整数据：下载体积和
CPU 训练时间都会失控。这里单独导出一份"小样本 + 短序列"版本，只用于网页
演示，和 PyTorch 主流程的口径分开记录，互不覆盖。

产物写到 demo_web/data/：
    vocab.json    词表（按词频排序，<pad>=0, <unk>=1）
    train_X.bin   训练集 token id（uint16 小端，4000 × 64）
    train_y.bin   训练集标签（uint8）
    val_X.bin / val_y.bin / test_X.bin / test_y.bin
    meta.json     样本数、序列长度、词表大小、切分方式、文件体积

用法：
    python build_browser_dataset.py
    python build_browser_dataset.py --train-size 6000 --seq-len 64
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from pytorch_modules.data_loader import clean_text, load_stopwords, tokenize  # noqa: E402

RAW_CSV = os.path.join(BASE_DIR, "data", "online_shopping_10_cats.csv")
STOPWORDS = os.path.join(BASE_DIR, "data", "hit_stopwords.txt")
OUT_DIR = os.path.join(BASE_DIR, "demo_web", "data")

SEED = 42
PAD, UNK = "<pad>", "<unk>"


def write_bin(path, array, dtype):
    """按固定字节序写二进制，浏览器端用 DataView 直接读。"""
    arr = np.ascontiguousarray(array.astype(dtype))
    # 显式转小端，保证在 x86/ARM 上生成的产物一致
    arr = arr.astype(arr.dtype.newbyteorder("<"))
    with open(path, "wb") as f:
        f.write(arr.tobytes())
    return os.path.getsize(path)


def main():
    parser = argparse.ArgumentParser(description="导出浏览器训练用小样本数据集")
    parser.add_argument("--train-size", type=int, default=8000)
    parser.add_argument("--val-size", type=int, default=1500)
    parser.add_argument("--test-size", type=int, default=1500)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=8000)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(RAW_CSV)
    df = df.dropna(subset=["review"]).drop_duplicates(subset=["review"]).reset_index(drop=True)
    stopwords, exempted = load_stopwords(STOPWORDS)
    df["review_clean"] = df["review"].apply(clean_text)
    df["tokens"] = df["review_clean"].apply(lambda t: tokenize(t, stopwords))
    df = df[df["tokens"].map(len) > 0].reset_index(drop=True)
    print(f"[1/5] 有效评论 {len(df)} 条")

    # 与主流程同一切分口径（8:1:1 分层，seed=42），保证两边测试集同源
    train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label"], random_state=SEED)

    def subsample(d, n):
        if n >= len(d):
            return d
        # 按标签分层抽取，避免小样本时正负失衡
        parts = []
        for _, group in d.groupby("label"):
            take = min(len(group), max(1, int(round(n * len(group) / len(d)))))
            parts.append(group.sample(n=take, random_state=SEED))
        return pd.concat(parts).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    train_df = subsample(train_df, args.train_size)
    val_df = subsample(val_df, args.val_size)
    test_df = subsample(test_df, args.test_size)
    print(f"[2/5] 小样本切分 train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    from collections import Counter
    counter = Counter()
    for tokens in train_df["tokens"]:
        counter.update(tokens)
    words = [w for w, c in counter.most_common(args.vocab_size) if c >= 2]
    word2idx = {PAD: 0, UNK: 1}
    for w in words:
        word2idx[w] = len(word2idx)
    vocab = [PAD, UNK] + words
    print(f"[3/5] 词表 {len(vocab)}（仅用这份小样本训练集统计）")

    def encode(tokens):
        ids = [word2idx.get(w, 1) for w in tokens][: args.seq_len]
        return ids + [0] * (args.seq_len - len(ids))

    def to_arrays(d):
        X = np.array([encode(t) for t in d["tokens"]], dtype=np.uint16)
        y = d["label"].values.astype(np.uint8)
        return X, y

    print("[4/5] 编码并写二进制…")
    sizes = {}
    for split, d in (("train", train_df), ("val", val_df), ("test", test_df)):
        X, y = to_arrays(d)
        sizes[f"{split}_X_bytes"] = write_bin(os.path.join(OUT_DIR, f"{split}_X.bin"), X, np.uint16)
        sizes[f"{split}_y_bytes"] = write_bin(os.path.join(OUT_DIR, f"{split}_y.bin"), y, np.uint8)

    with open(os.path.join(OUT_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    sizes["vocab_bytes"] = os.path.getsize(os.path.join(OUT_DIR, "vocab.json"))

    meta = {
        "purpose": "浏览器内训练（TensorFlow.js）专用小样本，与 PyTorch 主流程分开记录",
        "source_csv": os.path.basename(RAW_CSV),
        "split_seed": SEED,
        "split_policy": "与主流程相同的 8:1:1 分层切分后，再按标签分层抽样",
        "seq_len": args.seq_len,
        "vocab_size": len(vocab),
        "pad_index": 0,
        "unk_index": 1,
        "class_names": ["负面", "正面"],
        "counts": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "label_dist": {
            split: {str(k): int(v) for k, v in d["label"].value_counts().sort_index().items()}
            for split, d in (("train", train_df), ("val", val_df), ("test", test_df))
        },
        "max_word_len": max(len(w) for w in vocab),
        "exempted_stopwords": sorted(exempted),
        "bytes": sizes,
        "endianness": "little",
        "dtypes": {"X": "uint16", "y": "uint8"},
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    total = sum(v for k, v in sizes.items())
    print(f"[5/5] 已写出 {OUT_DIR}，合计 {total / 1024:.0f} KB")
    for k, v in sizes.items():
        print(f"      {k:16s} {v / 1024:8.1f} KB")


if __name__ == "__main__":
    main()

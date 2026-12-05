# -*- coding: utf-8 -*-
"""数据准备：原始 CSV -> 清洗 -> 分词去停用词 -> 分层划分 -> 词表 -> 定长序列。

产物目录（默认 data/processed/）：
    X_train.npy / y_train.npy / X_val.npy / y_val.npy / X_test.npy / y_test.npy
    word2idx.json      词表（<pad>=0, <unk>=1）
    train_tokens.pkl   训练集分词结果，供 Word2Vec 训练使用
    meta.json          序列长度、词表大小、各集合样本数、标签分布
"""
import os
import re
import json
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

from .sentiment_stopwords import load_sentiment_stopwords

PAD, UNK = "<pad>", "<unk>"
LABELS = ["负面", "正面"]
MAX_SEQ_LEN = 128
MIN_WORD_FREQ = 2
VOCAB_SIZE_LIMIT = 50000
SEED = 42


def clean_text(text):
    """去 HTML 标签、去超长无意义字母数字串（订单号等）、折叠空白。"""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[a-zA-Z0-9]{15,}", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_stopwords(stopwords_path):
    """加载哈工大停用词表，并豁免"一般""可以"等情感强度词。"""
    stopwords, removed = load_sentiment_stopwords(stopwords_path)
    return stopwords, removed


def tokenize(text, stopwords):
    """jieba 分词 + 去停用词。"""
    import jieba

    words = jieba.lcut(text)
    return [w for w in words if w.strip() and w not in stopwords]


def build_vocab(token_lists, min_freq=MIN_WORD_FREQ, max_size=VOCAB_SIZE_LIMIT):
    """仅用训练集词频构建词表，避免验证/测试集信息泄露。"""
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    most_common = [w for w, c in counter.most_common(max_size) if c >= min_freq]
    word2idx = {PAD: 0, UNK: 1}
    for word in most_common:
        word2idx[word] = len(word2idx)
    return word2idx


def encode(tokens, word2idx, max_len=MAX_SEQ_LEN):
    """定长编码：超出截断、不足补 0。"""
    ids = [word2idx.get(w, word2idx[UNK]) for w in tokens][:max_len]
    ids = ids + [word2idx[PAD]] * (max_len - len(ids))
    return ids


def prepare_dataset(raw_csv, out_dir, stopwords_path,
                    max_seq_len=MAX_SEQ_LEN, min_freq=MIN_WORD_FREQ,
                    max_size=VOCAB_SIZE_LIMIT, seed=SEED, verbose=True):
    """执行完整数据准备流程，返回 meta 字典。"""
    os.makedirs(out_dir, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)

    df = pd.read_csv(raw_csv)
    log(f"[1/5] 原始规模: {df.shape}")

    df = df.dropna(subset=["review"]).drop_duplicates(subset=["review"]).reset_index(drop=True)
    log(f"      清洗空值/重复后: {df.shape}")

    stopwords, removed = load_stopwords(stopwords_path)
    log(f"      停用词表 {len(stopwords) + len(removed)} 条，豁免情感词 {len(removed)} 个: {sorted(removed)}")

    df["review_clean"] = df["review"].apply(clean_text)
    df["tokens"] = df["review_clean"].apply(lambda t: tokenize(t, stopwords))
    df = df[df["tokens"].map(len) > 0].reset_index(drop=True)
    log(f"[2/5] 过滤空分词后: {df.shape}")

    train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label"], random_state=seed)
    log(f"[3/5] 划分 8:1:1 -> train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    word2idx = build_vocab(train_df["tokens"].tolist(), min_freq=min_freq, max_size=max_size)
    log(f"[4/5] 词表大小: {len(word2idx)}")

    def to_arrays(d):
        X = np.array([encode(t, word2idx, max_seq_len) for t in d["tokens"]], dtype=np.int64)
        y = d["label"].values.astype(np.int64)
        return X, y

    X_train, y_train = to_arrays(train_df)
    X_val, y_val = to_arrays(val_df)
    X_test, y_test = to_arrays(test_df)

    for name, arr in [
        ("X_train", X_train), ("y_train", y_train),
        ("X_val", X_val), ("y_val", y_val),
        ("X_test", X_test), ("y_test", y_test),
    ]:
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)

    with open(os.path.join(out_dir, "word2idx.json"), "w", encoding="utf-8") as f:
        json.dump(word2idx, f, ensure_ascii=False)
    with open(os.path.join(out_dir, "train_tokens.pkl"), "wb") as f:
        pickle.dump(train_df["tokens"].tolist(), f)

    token_lens = df["tokens"].map(len)
    meta = {
        "source_csv": os.path.basename(raw_csv),
        "raw_rows": int(len(pd.read_csv(raw_csv))),
        "valid_rows": int(len(df)),
        "max_seq_len": max_seq_len,
        "min_word_freq": min_freq,
        "vocab_size": len(word2idx),
        "num_classes": 2,
        "class_names": LABELS,
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "test_size": int(len(test_df)),
        "label_dist_train": {str(k): int(v) for k, v in train_df["label"].value_counts().sort_index().items()},
        "label_dist_val": {str(k): int(v) for k, v in val_df["label"].value_counts().sort_index().items()},
        "label_dist_test": {str(k): int(v) for k, v in test_df["label"].value_counts().sort_index().items()},
        "category_counts": {str(k): int(v) for k, v in df["cat"].value_counts().items()},
        "token_length": {
            "mean": round(float(token_lens.mean()), 2),
            "median": int(token_lens.median()),
            "p90": int(token_lens.quantile(0.90)),
            "p99": int(token_lens.quantile(0.99)),
            "max": int(token_lens.max()),
        },
        "exempted_stopwords": sorted(removed),
        "seed": seed,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    log("[5/5] 已写出特征与词表")
    return meta


class ReviewDataset(Dataset):
    """把 numpy 序列包装成 torch Dataset。"""

    def __init__(self, X, y):
        self.X = torch.from_numpy(X).long()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_arrays(data_dir):
    """读取已准备好的特征数组与词表。"""
    def load(name):
        return np.load(os.path.join(data_dir, f"{name}.npy"))

    word2idx_path = os.path.join(data_dir, "word2idx.json")
    with open(word2idx_path, "r", encoding="utf-8") as f:
        word2idx = json.load(f)

    meta_path = os.path.join(data_dir, "meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    return {
        "X_train": load("X_train"), "y_train": load("y_train"),
        "X_val": load("X_val"), "y_val": load("y_val"),
        "X_test": load("X_test"), "y_test": load("y_test"),
        "word2idx": word2idx,
        "meta": meta,
    }


def load_encoded_texts(texts, word2idx, max_seq_len=MAX_SEQ_LEN):
    """把一批中文文本编码成定长序列，返回 (ids, 有效 token 列表)。"""
    stopwords, _ = load_stopwords(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "hit_stopwords.txt"))
    token_lists = [tokenize(clean_text(t), stopwords) for t in texts]
    ids = np.array([encode(t, word2idx, max_seq_len) for t in token_lists], dtype=np.int64)
    return ids, token_lists

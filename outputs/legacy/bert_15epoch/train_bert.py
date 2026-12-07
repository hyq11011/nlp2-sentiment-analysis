# -*- coding: utf-8 -*-
"""
BERT (bert-base-chinese) 微调脚本：电商评论情感二分类。
对应课程方案第2周：模型架构对比实验之BERT微调。

说明：
- 预训练权重缓存目录指定在项目目录下 pretrained/hf_cache，首次运行会自动从
  HuggingFace下载 bert-base-chinese（约400MB），之后复用缓存。
- RTX 4060 8GB显存，用小batch(16)+梯度裁剪，3个epoch即可收敛（BERT微调通常不需要很多轮）。
"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_CACHE = os.path.join(BASE_DIR, "pretrained", "hf_cache")
os.makedirs(HF_CACHE, exist_ok=True)
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_HUB_CACHE"] = HF_CACHE
# huggingface.co官方源在国内网络不可达，改用国内镜像站
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from transformers import BertTokenizer, BertModel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
RAW_CSV = os.path.join(BASE_DIR, "ChineseNlpCorpus", "datasets", "online_shopping_10_cats", "online_shopping_10_cats.csv")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULT_DIR = os.path.join(BASE_DIR, "results")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "bert-base-chinese"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5


class BertReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx], truncation=True, max_length=self.max_len,
            padding="max_length", return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class BertClassifier(nn.Module):
    def __init__(self, model_name=MODEL_NAME, num_classes=2, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.pooler_output  # [CLS] 经过线性+tanh
        pooled = self.dropout(pooled)
        return self.fc(pooled)


def load_raw_text_split():
    """复用与prepare_data.py相同的清洗与切分逻辑，拿到原始文本(非分词)用于BERT自带分词器。"""
    import re
    df = pd.read_csv(RAW_CSV)
    df = df.dropna(subset=["review", "label"]).drop_duplicates(subset=["review"]).reset_index(drop=True)

    def clean_text(text):
        text = re.sub(r"<[^>]+>", "", str(text))
        text = re.sub(r"[A-Za-z0-9]{15,}", "", text)
        return text.strip()

    df["review"] = df["review"].apply(clean_text)
    df = df[df["review"].str.len() > 0].reset_index(drop=True)

    texts = df["review"].tolist()
    labels = df["label"].astype(int).tolist()

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            total_loss += loss.item() * input_ids.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, acc, macro_f1, all_labels, all_preds


def main():
    print("Device:", DEVICE)
    print("HF_HOME:", os.environ["HF_HOME"])

    print("加载并切分原始文本数据...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_raw_text_split()
    print(f"train={len(y_train)} val={len(y_val)} test={len(y_test)}")

    print(f"下载/加载分词器与预训练模型: {MODEL_NAME} ...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    train_ds = BertReviewDataset(X_train, y_train, tokenizer)
    val_ds = BertReviewDataset(X_val, y_val, tokenizer)
    test_ds = BertReviewDataset(X_test, y_test, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = BertClassifier().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_f1, best_path = -1.0, os.path.join(CKPT_DIR, "bert_best.pt")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        total_loss, all_preds, all_labels = 0.0, [], []
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * input_ids.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            if step % 200 == 0:
                print(f"  epoch{epoch} step{step}/{len(train_loader)} loss={loss.item():.4f}")

        train_loss = total_loss / len(all_labels)
        train_acc = accuracy_score(all_labels, all_preds)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch}/{EPOCHS} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macroF1={val_f1:.4f} "
              f"| time={time.time()-t0:.1f}s")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_path)

    print("=== 加载最优BERT模型，在测试集上评估 ===")
    model.load_state_dict(torch.load(best_path, weights_only=True))

    t0 = time.time()
    test_loss, test_acc, test_f1, y_true, y_pred = evaluate(model, test_loader, criterion)
    infer_time = time.time() - t0

    print(f"Test Loss={test_loss:.4f} Test Acc={test_acc:.4f} Test Macro-F1={test_f1:.4f} "
          f"Infer Time(all test)={infer_time:.2f}s")

    report = classification_report(y_true, y_pred, target_names=["负面", "正面"], digits=4)
    cm = confusion_matrix(y_true, y_pred)
    print(report)
    print("混淆矩阵:\n", cm)

    result = {
        "model": "bert-base-chinese",
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_macro_f1": test_f1,
        "infer_time_sec": infer_time,
        "test_size": len(y_test),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "history": history,
    }
    with open(os.path.join(RESULT_DIR, "bert_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="train_loss")
    axes[0].plot(history["val_loss"], label="val_loss")
    axes[0].set_title("BERT Loss Curve"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(history["train_acc"], label="train_acc")
    axes[1].plot(history["val_acc"], label="val_acc")
    axes[1].set_title("BERT Accuracy Curve"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "bert_curve.png"), dpi=150)
    print("训练曲线已保存:", os.path.join(RESULT_DIR, "bert_curve.png"))
    print("最优模型已保存:", best_path)


if __name__ == "__main__":
    main()

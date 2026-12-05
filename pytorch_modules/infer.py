# -*- coding: utf-8 -*-
"""加载训练产物并做推理。"""
import os
import json

import numpy as np
import torch

from .data_loader import clean_text, load_stopwords, tokenize, encode
from .model import build_model

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STOPWORDS_CACHE = None


def _stopwords():
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is None:
        path = os.path.join(_BASE_DIR, "data", "hit_stopwords.txt")
        _STOPWORDS_CACHE, _ = load_stopwords(path)
    return _STOPWORDS_CACHE


def load_model(out_dir, device="cpu"):
    """从训练产物目录加载模型（默认 CPU，便于部署与答辩现场）。"""
    cfg_path = os.path.join(out_dir, "model_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    data_dir = cfg.get("data_dir") or os.path.join(_BASE_DIR, "data", "processed")
    with open(os.path.join(data_dir, "word2idx.json"), "r", encoding="utf-8") as f:
        word2idx = json.load(f)

    model = build_model(cfg["model"], len(word2idx),
                        embed_dim=cfg.get("embed_dim", 128),
                        hidden_dim=cfg.get("hidden_dim", 128),
                        dropout=cfg.get("dropout", 0.5))
    state = torch.load(os.path.join(out_dir, "best_model.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, word2idx, cfg


def _tokenize_query(text):
    tokens = tokenize(clean_text(text), _stopwords())
    return tokens


def predict_text(text, model, word2idx, cfg, top_k=3):
    """单条评论推理，返回情感极性、置信度与逐词注意力权重。"""
    tokens = _tokenize_query(text)
    if not tokens:
        return {"ok": False, "reason": "分词后为空，请输入包含有效中文内容的评论", "tokens": []}

    max_len = int(cfg.get("max_seq_len", 128))
    ids = np.array([encode(tokens, word2idx, max_len)], dtype=np.int64)

    with torch.no_grad():
        if cfg.get("model") == "bilstm_attn":
            logits, weights = model(torch.from_numpy(ids).long(), return_attn=True)
            weight_vector = weights[0].cpu().numpy()[: len(tokens)]
        else:
            logits = model(torch.from_numpy(ids).long())
            weight_vector = np.ones(len(tokens), dtype=np.float32) / max(len(tokens), 1)

    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred = int(probs.argmax())
    class_names = cfg.get("class_names", ["负面", "正面"])

    token_items = [
        {"token": tok, "weight": round(float(w), 6)}
        for tok, w in zip(tokens, weight_vector)
    ]
    ranked = sorted(token_items, key=lambda d: d["weight"], reverse=True)[:top_k]

    return {
        "ok": True,
        "label": class_names[pred],
        "label_id": pred,
        "confidence": round(float(probs[pred]), 6),
        "scores": {name: round(float(p), 6) for name, p in zip(class_names, probs)},
        "tokens": token_items,
        "top_tokens": ranked,
        "model": cfg.get("model_title", cfg.get("model")),
    }


def predict_batch(texts, model, word2idx, cfg):
    return [predict_text(t, model, word2idx, cfg) for t in texts]

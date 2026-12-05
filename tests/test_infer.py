# -*- coding: utf-8 -*-
"""推理链路测试：训练产物回读、单条预测、空输入保护。"""
import os
import json

import torch

from pytorch_modules.infer import load_model, predict_text
from pytorch_modules.model import build_model

VOCAB = {"<pad>": 0, "<unk>": 1, "手机": 2, "不错": 3, "太差": 4, "质量": 5}


def _make_run(tmp_path):
    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)
    with open(data_dir / "word2idx.json", "w", encoding="utf-8") as f:
        json.dump(VOCAB, f, ensure_ascii=False)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model = build_model("bilstm_attn", len(VOCAB))
    torch.save(model.state_dict(), run_dir / "best_model.pt")
    cfg = {
        "model": "bilstm_attn",
        "model_title": "BiLSTM + Attention",
        "embed_dim": 128,
        "hidden_dim": 128,
        "dropout": 0.5,
        "max_seq_len": 32,
        "class_names": ["负面", "正面"],
        "data_dir": str(data_dir),
    }
    with open(run_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False)
    return str(run_dir)


def test_load_model_and_predict(tmp_path):
    run_dir = _make_run(tmp_path)
    model, word2idx, cfg = load_model(run_dir)
    assert word2idx == VOCAB

    result = predict_text("手机不错", model, word2idx, cfg)
    assert result["ok"] is True
    assert result["label"] in ("负面", "正面")
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["tokens"]) == 2
    assert {t["token"] for t in result["tokens"]} == {"手机", "不错"}
    assert len(result["top_tokens"]) <= 3


def test_empty_text_is_rejected(tmp_path):
    run_dir = _make_run(tmp_path)
    model, word2idx, cfg = load_model(run_dir)
    result = predict_text("。。。", model, word2idx, cfg)
    assert result["ok"] is False
    assert "分词后为空" in result["reason"]


def test_unknown_word_falls_back_to_unk(tmp_path):
    run_dir = _make_run(tmp_path)
    model, word2idx, cfg = load_model(run_dir)
    result = predict_text("完全没见过的词", model, word2idx, cfg)
    assert result["ok"] is True
    assert len(result["tokens"]) >= 1

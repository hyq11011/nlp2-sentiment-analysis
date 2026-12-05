# -*- coding: utf-8 -*-
"""模型结构测试：输出形状、注意力归一化、padding 位置权重。"""
import torch

from pytorch_modules.model import build_model, MODEL_CHOICES

VOCAB, BATCH, SEQ = 100, 4, 16


def _batch():
    x = torch.randint(3, VOCAB, (BATCH, SEQ))
    # 人为构造变长：第 3 行只保留前 5 个有效词
    x[3, 5:] = 0
    return x


def test_all_models_output_two_logits():
    for name in MODEL_CHOICES:
        model = build_model(name, VOCAB)
        out = model(_batch())
        assert out.shape == (BATCH, 2), f"{name} 输出形状错误: {out.shape}"


def test_attention_weights_normalized():
    model = build_model("bilstm_attn", VOCAB)
    logits, weights = model(_batch(), return_attn=True)
    assert logits.shape == (BATCH, 2)
    assert weights.shape == (BATCH, SEQ)
    sums = weights.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_attention_ignores_padding():
    model = build_model("bilstm_attn", VOCAB).eval()
    with torch.no_grad():
        _, weights = model(_batch(), return_attn=True)
    assert float(weights[3, 5:].sum()) < 1e-6


def test_embedding_padding_row_is_zero():
    for name in MODEL_CHOICES:
        model = build_model(name, VOCAB)
        assert torch.count_nonzero(model.embedding.weight[0]) == 0


def test_models_have_trainable_parameters():
    for name in MODEL_CHOICES:
        model = build_model(name, VOCAB)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) > 0

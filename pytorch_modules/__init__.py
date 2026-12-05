# -*- coding: utf-8 -*-
"""电商评论情感分析的可复用模块。

- data_loader: 数据读取、清洗、分词、词表构建、数据集准备
- model:       TextCNN / BiLSTM / BiLSTM+Attention 三种模型
- metrics:     评估指标、混淆矩阵
- train:       训练主流程与产物写出
- infer:       加载模型并做单条 / 批量推理
"""

from .model import TextCNN, BiLSTM, BiLSTMAttention, build_model, MODEL_CHOICES
from .infer import load_model, predict_text

__all__ = [
    "TextCNN",
    "BiLSTM",
    "BiLSTMAttention",
    "build_model",
    "MODEL_CHOICES",
    "load_model",
    "predict_text",
]

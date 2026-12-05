# -*- coding: utf-8 -*-
"""三种情感分类模型：TextCNN、BiLSTM、BiLSTM+Attention。

三者输入均为定长词 id 序列 (batch, seq_len)，输出 (batch, 2) 的类别 logits。
BiLSTMAttention 额外支持 return_attn=True 返回逐词注意力权重，用于可解释性分析。
"""
import torch
import torch.nn as nn

EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_FILTERS = 100
KERNEL_SIZES = (3, 4, 5)
DROPOUT = 0.5
NUM_CLASSES = 2

MODEL_CHOICES = ("textcnn", "bilstm", "bilstm_attn")
MODEL_TITLES = {
    "textcnn": "TextCNN",
    "bilstm": "BiLSTM",
    "bilstm_attn": "BiLSTM + Attention",
}


class TextCNN(nn.Module):
    """多尺度一维卷积 + 最大池化，捕捉不同长度的 n-gram 情感片段。"""

    def __init__(self, vocab_size, embed_dim=EMBED_DIM, num_classes=NUM_CLASSES,
                 kernel_sizes=KERNEL_SIZES, num_filters=NUM_FILTERS, dropout=DROPOUT):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        x = self.embedding(x).permute(0, 2, 1)  # (batch, embed, seq)
        pooled = [torch.relu(conv(x)).max(dim=2)[0] for conv in self.convs]
        out = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(out)


class BiLSTM(nn.Module):
    """双向 LSTM，取正反两个方向的末状态拼接后分类。"""

    def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                 num_classes=NUM_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        lengths = (x != 0).sum(dim=1).clamp(min=1)
        emb = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.fc(self.dropout(h))


class Attention(nn.Module):
    """加性注意力：对每个时间步打分，softmax 加权求和得到句子表示。"""

    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, outputs, mask):
        scores = self.attn(outputs).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), outputs).squeeze(1)
        return context, weights


class BiLSTMAttention(nn.Module):
    """BiLSTM + Attention：对全部时间步做注意力池化，而非只取最后一步。"""

    def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                 num_classes=NUM_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = Attention(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, return_attn=False):
        mask = (x != 0)
        lengths = mask.sum(dim=1).clamp(min=1)
        emb = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=x.size(1))
        context, weights = self.attention(outputs, mask)
        logits = self.fc(self.dropout(context))
        if return_attn:
            return logits, weights
        return logits


def build_model(name, vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                num_classes=NUM_CLASSES, dropout=DROPOUT):
    """按名称构建模型。"""
    if name == "textcnn":
        return TextCNN(vocab_size, embed_dim=embed_dim, num_classes=num_classes, dropout=dropout)
    if name == "bilstm":
        return BiLSTM(vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim,
                      num_classes=num_classes, dropout=dropout)
    if name == "bilstm_attn":
        return BiLSTMAttention(vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim,
                               num_classes=num_classes, dropout=dropout)
    raise ValueError(f"未知模型名称: {name}，可选 {MODEL_CHOICES}")

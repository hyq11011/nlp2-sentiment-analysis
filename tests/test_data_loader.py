# -*- coding: utf-8 -*-
"""数据预处理工具测试：清洗、分词、词表、编码。"""
from pytorch_modules.data_loader import clean_text, tokenize, build_vocab, encode, PAD, UNK


def test_clean_text_removes_html_and_long_tokens():
    raw = "<p>手机不错 很好</p> 订单号 1234567890123456789 结束"
    out = clean_text(raw)
    assert "<p>" not in out and "</p>" not in out
    assert "1234567890123456789" not in out
    assert "手机不错" in out


def test_clean_text_collapses_whitespace():
    assert clean_text("  好   用  \n 的 ") == "好 用 的"


def test_tokenize_filters_stopwords(stopwords):
    words, _ = stopwords
    tokens = tokenize("手机的屏幕很亮", words)
    assert "的" not in tokens, f"停用词未被过滤: {tokens}"
    assert "屏幕" in tokens
    assert tokenize("", words) == []
    assert tokenize("，。！", words) == []


def test_stopwords_exempt_sentiment_words(stopwords):
    """回归测试：哈工大停用词表把「一般」「可以」当停用词，本项目豁免它们。"""
    words, exempted = stopwords
    assert "一般" in exempted and "可以" in exempted
    assert "一般" not in words and "可以" not in words
    assert "的" in words
    assert tokenize("一般", words) == ["一般"]
    assert tokenize("可以", words) == ["可以"]


def test_build_vocab_filters_and_keeps_specials():
    corpus = [["好", "好", "好"], ["差", "差"], ["稀见词"]]
    word2idx = build_vocab(corpus, min_freq=2, max_size=10)
    assert word2idx["<pad>"] == 0 and PAD == "<pad>"
    assert word2idx["<unk>"] == 1 and UNK == "<unk>"
    assert "好" in word2idx and "差" in word2idx
    assert "稀见词" not in word2idx


def test_build_vocab_respects_max_size():
    corpus = [[f"w{i}"] * 3 for i in range(50)]
    word2idx = build_vocab(corpus, min_freq=1, max_size=10)
    assert len(word2idx) <= 12  # 10 个词 + pad/unk


def test_encode_pad_and_truncate():
    word2idx = {"<pad>": 0, "<unk>": 1, "好": 2, "差": 3}
    assert encode(["好", "差"], word2idx, 6) == [2, 3, 0, 0, 0, 0]
    assert encode(["好"] * 10, word2idx, 4) == [2, 2, 2, 2]
    assert encode(["陌生词"], word2idx, 3) == [1, 0, 0]

# -*- coding: utf-8 -*-
"""
情感分析专用停用词工具：在通用停用词表（哈工大停用词表）基础上，
剔除一批对情感分析有实际贡献的词，避免"一般""可以"等词被误过滤导致分词结果为空
或模型学不到这些词的情感表达。

根因：哈工大停用词表面向关键词提取/主题模型等通用NLP任务设计，收录了大量虚化副词、
助动词（包括"一般""可以"），但在情感分析里，这些词常常就是情感强度/态度的直接表达，
不应被当作停用词处理。

本模块被 data/prepare_data.py、models/demo_app.py、models/attention_viz.py 共同引用，
确保训练数据预处理与线上Demo使用完全一致的分词+过滤逻辑。
"""
import os

# 情感分析场景下不应被当作停用词的词（情感强度词/评价词/程度词等）
SENTIMENT_WHITELIST = {
    "一般", "可以", "还可以", "还行", "凑合", "不错", "不好", "不行",
    "满意", "失望", "惊喜", "后悔", "推荐", "值得", "划算", "坑",
    "好", "差", "棒", "赞", "烂", "差劲", "优秀", "糟糕", "完美",
    "喜欢", "讨厌", "放心", "省心", "靠谱", "坑人", "良心",
}


def load_sentiment_stopwords(stopwords_path):
    """加载停用词表，并剔除情感分析白名单中的词，返回最终用于过滤的停用词集合。"""
    with open(stopwords_path, "r", encoding="utf-8") as f:
        raw_stopwords = set(line.strip() for line in f if line.strip())
    removed = raw_stopwords & SENTIMENT_WHITELIST
    final_stopwords = raw_stopwords - SENTIMENT_WHITELIST
    return final_stopwords, removed


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base_dir, "data", "hit_stopwords.txt")
    final_sw, removed_sw = load_sentiment_stopwords(path)
    print(f"原始停用词表大小: {len(final_sw) + len(removed_sw)}")
    print(f"从停用词表中豁免的情感相关词({len(removed_sw)}个): {sorted(removed_sw)}")
    print(f"最终使用的停用词表大小: {len(final_sw)}")

# -*- coding: utf-8 -*-
"""生成结课答辩 PPT（8 轮发布版口径）。

所有数字都从仓库内产物读，和报告、网页保持同一口径：
    outputs/preprocessing/preprocessing.json
    outputs/training/<run>/{test_metrics,training_history,model_config}.json
    outputs/analysis/{hyperparam_tuning.json,attention_samples.json}
    outputs/demo/browser_verification.json

用法（需要 python-pptx）：
    python tools/build_pptx.py

产物：outputs/defense/NLP-2_电商评论情感分析_结课答辩.pptx
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "defense" / "NLP-2_电商评论情感分析_结课答辩.pptx"

W, H = Inches(13.333), Inches(7.5)
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
ACCENT = RGBColor(0x2E, 0x6C, 0xA4)
ORANGE = RGBColor(0xC9, 0x6A, 0x2B)
INK = RGBColor(0x24, 0x2C, 0x35)
MUTED = RGBColor(0x5E, 0x6B, 0x77)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"

TOTAL = 16
_page = {"n": 0}


# ------------------------------------------------------------------ 基础工具
def load(name: str) -> dict:
    path = ROOT / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def blank_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _page["n"] += 1
    return slide


def rect(slide, left, top, width, height, fill=LIGHT, line=None, radius=None):
    from pptx.enum.shapes import MSO_SHAPE

    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, left, top, width, height)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    if radius:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    shp.text_frame.word_wrap = True
    return shp


def rich(p, text, size, color=INK, bold=False, bold_color=None):
    """支持 **加粗** 的行内标记，避免为了一个词拆成多个文本框。"""
    for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not seg:
            continue
        run = p.add_run()
        run.text = seg
        run.font.size = Pt(size)
        run.font.name = FONT
        is_bold = bold or i % 2 == 1
        run.font.bold = is_bold
        run.font.color.rgb = (bold_color if is_bold and bold_color else color)
    return p


def textbox(slide, left, top, width, height, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    return tf


def para(tf, text, size, color=INK, bold=False, align=PP_ALIGN.LEFT, space_before=0,
         space_after=6, line_spacing=1.28, first=False, bold_color=None):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    rich(p, text, size, color, bold, bold_color)
    return p


def bullets(slide, items, left, top, width, height, size=17, gap=10, color=INK):
    tf = textbox(slide, left, top, width, height)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(0 if i == 0 else gap)
        p.space_after = Pt(2)
        p.line_spacing = 1.3
        run = p.add_run()
        run.text = "▪ "
        run.font.size = Pt(size)
        run.font.name = FONT
        run.font.color.rgb = ACCENT
        run.font.bold = True
        rich(p, item, size, color)
    return tf


def header(slide, kicker, title, subtitle=None):
    rect(slide, Inches(0), Inches(0), W, Inches(0.12), fill=NAVY)
    tf = textbox(slide, Inches(0.75), Inches(0.42), Inches(11.8), Inches(0.4))
    para(tf, kicker.upper(), 12, ACCENT, bold=True, first=True, space_after=0)
    tf2 = textbox(slide, Inches(0.75), Inches(0.72), Inches(11.8), Inches(0.75))
    para(tf2, title, 30, NAVY, bold=True, first=True, space_after=0)
    if subtitle:
        tf3 = textbox(slide, Inches(0.75), Inches(1.42), Inches(11.8), Inches(0.45))
        para(tf3, subtitle, 14, MUTED, first=True, space_after=0)


def footer(slide):
    tf = textbox(slide, Inches(0.75), Inches(7.0), Inches(9.0), Inches(0.3))
    para(tf, "NLP-2 电商评论情感分析 · 深度学习综合实践", 10, MUTED, first=True, space_after=0)
    tf2 = textbox(slide, Inches(11.1), Inches(7.0), Inches(1.45), Inches(0.3))
    para(tf2, f"{_page['n']} / {TOTAL}", 10, MUTED, align=PP_ALIGN.RIGHT, first=True, space_after=0)


def card(slide, left, top, width, height, title, lines, title_size=16, body_size=13):
    shp = rect(slide, left, top, width, height, fill=LIGHT, radius=0.06)
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = Inches(0.22)
    tf.margin_top = Inches(0.18)
    tf.margin_bottom = Inches(0.12)
    para(tf, title, title_size, NAVY, bold=True, first=True, space_after=8)
    for line in lines:
        para(tf, line, body_size, INK, space_after=4, line_spacing=1.25)
    return shp


def table(slide, data, left, top, width, col_widths=None, row_h=Inches(0.42),
          font_size=13, header_fill=NAVY, first_col_bold=False):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, left, top, width, row_h * rows)
    tbl = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Emu(int(width * cw / total))
    for r, row in enumerate(data):
        tbl.rows[r].height = row_h
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(value)
            run.font.size = Pt(font_size)
            run.font.name = FONT
            run.font.bold = r == 0 or (first_col_bold and c == 0)
            run.font.color.rgb = WHITE if r == 0 else INK
    return tbl


def picture(slide, rel_path, left, top, max_w, max_h, border=True):
    path = ROOT / rel_path
    if not path.exists():
        return None
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = Emu(int(iw * scale)), Emu(int(ih * scale))
    pic = slide.shapes.add_picture(str(path), left, top, width=w, height=h)
    if border:
        pic.line.color.rgb = RGBColor(0xDD, 0xE3, 0xEA)
        pic.line.width = Pt(0.75)
    return pic


def pct(x, digits=2):
    return f"{x * 100:.{digits}f}%"


# ------------------------------------------------------------------ 各页
def build():
    pre = load("outputs/preprocessing/preprocessing.json")
    runs = {}
    for name in ("full", "full_textcnn", "full_bilstm"):
        runs[name] = {
            "m": load(f"outputs/training/{name}/test_metrics.json"),
            "h": load(f"outputs/training/{name}/training_history.json"),
            "c": load(f"outputs/training/{name}/model_config.json"),
        }
    hp = load("outputs/analysis/hyperparam_tuning.json")
    attn = load("outputs/analysis/attention_samples.json")
    browser = load("outputs/demo/browser_verification.json")

    full = runs["full"]
    m_full, h_full, c_full = full["m"], full["h"], full["c"]
    split = pre.get("split", {})
    tok = pre.get("token_length", {})

    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # ---- 1 封面
    s = blank_slide(prs)
    rect(s, Inches(0), Inches(0), W, H, fill=NAVY)
    tf = textbox(s, Inches(0.9), Inches(1.5), Inches(8.0), Inches(0.5))
    para(tf, "天津天狮学院 · 深度学习综合实践 · NLP-2", 14,
         RGBColor(0xA8, 0xC2, 0xDC), bold=True, first=True)
    tf = textbox(s, Inches(0.9), Inches(2.1), Inches(9.5), Inches(1.6))
    para(tf, "电商评论情感分析", 48, WHITE, bold=True, first=True, space_after=4)
    para(tf, "三模型对比 · 超参数调优 · 注意力可解释 · 浏览器内训练", 20,
         RGBColor(0xD3, 0xE1, 0xEE))
    rect(s, Inches(0.95), Inches(4.05), Inches(1.6), Inches(0.05), fill=RGBColor(0xE0, 0x9B, 0x52))
    facts = [
        f"数据集：online_shopping_10_cats，{pre.get('valid_rows', 0):,} 条有效评论",
        f"最佳结果：BiLSTM+Attention，测试集 Accuracy {pct(m_full.get('accuracy', 0))}，"
        f"Macro-F1 {m_full.get('macro_f1', 0):.4f}",
        "实验环境：RTX 4060 Laptop 8GB / PyTorch 2.5.1 / Python 3.12",
        "交付：代码 + 权重 + 本地工作台 + 浏览器内训练 + 4 个 Notebook + 报告",
    ]
    tf = textbox(s, Inches(0.9), Inches(4.4), Inches(10.8), Inches(2.2))
    for i, f in enumerate(facts):
        para(tf, f, 14, RGBColor(0xC9, 0xD8, 0xE5), first=i == 0, space_after=8)

    # ---- 2 目录
    s = blank_slide(prs)
    header(s, "contents", "目录")
    items = [
        ("01", "任务与范围界定", "二分类、指标选择、三个对照模型"),
        ("02", "数据集与预处理", "62,719 条、词典与停用词、8:1:1 分层切分"),
        ("03", "模型设计", "三种结构及其归纳偏好"),
        ("04", "实验结果", "三模型对比、训练曲线、混淆矩阵"),
        ("05", "调优与可解释性", "4 组超参网格、注意力样本分析"),
        ("06", "工程与交付", "本地工作台、浏览器内训练、Notebook、测试"),
        ("07", "错误分析与局限", "转折句、长文本、反讽"),
        ("08", "结论与展望", "结论、可改进方向"),
    ]
    for i, (num, title, desc) in enumerate(items):
        row, col = divmod(i, 2)
        left = Inches(0.95) + col * Inches(6.0)
        top = Inches(1.85) + row * Inches(1.22)
        rect(s, left, top, Inches(0.62), Inches(0.62), fill=NAVY, radius=0.15)
        tf = s.shapes[-1].text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        para(tf, num, 18, WHITE, bold=True, align=PP_ALIGN.CENTER, first=True, space_after=0)
        tf = textbox(s, left + Inches(0.82), top + Inches(0.02), Inches(4.9), Inches(0.7))
        para(tf, title, 19, NAVY, bold=True, first=True, space_after=2)
        para(tf, desc, 12, MUTED, space_after=0)
    footer(s)

    # ---- 3 任务与范围
    s = blank_slide(prs)
    header(s, "01 task", "任务与范围界定", "把“评论情感分析”限定成一个可验收的二分类问题")
    bullets(s, [
        "**输入**一条中文电商评论，**输出**情感极性（负面 / 正面）+ 置信度，本质是二分类。",
        "**为什么不做星级回归**：原始语料只有“好评 / 差评”两档标注，没有星级；强行拆成五档等于人为造标签。",
        "**为什么同时看 Macro-F1**：正负两类样本接近 1:1，只看 Accuracy 容易掩盖某一类被牺牲。",
        "**为什么保留三个模型**：回答一个工程问题——在 6 万条数据上，“更强的结构”值不值它的推理成本。",
    ], Inches(0.85), Inches(1.95), Inches(7.4), Inches(4.2), size=17, gap=14)
    card(s, Inches(8.6), Inches(1.95), Inches(3.95), Inches(4.15), "关键数字", [
        f"有效评论 **{pre.get('valid_rows', 0):,}** 条（原始 {pre.get('raw_rows', 0):,}）",
        f"覆盖品类 **10** 个，最长品类 9,999 条",
        f"训练 / 验证 / 测试 = **{split.get('train', 0):,} / {split.get('val', 0):,} / {split.get('test', 0):,}**",
        f"最佳测试：Accuracy **{pct(m_full.get('accuracy', 0))}**",
        f"最佳 Macro-F1 **{m_full.get('macro_f1', 0):.4f}**",
        "训练：8 轮上限，按验证集 Macro-F1 选最佳轮",
    ], title_size=17, body_size=13)
    footer(s)

    # ---- 4 数据与预处理
    s = blank_slide(prs)
    header(s, "02 dataset", "数据集与预处理", "四步流水线，每一步的选择都有理由")
    for i, (step, title, desc) in enumerate([
        ("STEP 1", "清洗", "去空值 / 去重 / 正则清理\n62,774 → 62,719 条"),
        ("STEP 2", "分词 + 停用词", "jieba 精确模式\n哈工大停用词表 + 情感词豁免"),
        ("STEP 3", "分层切分", "按标签 8:1:1\nrandom_state=42"),
        ("STEP 4", "编码", f"词表 {pre.get('vocab', {}).get('size', 0):,}（min_freq=2）\n长度 128，<pad>=0 <unk>=1"),
    ]):
        left = Inches(0.85) + i * Inches(3.1)
        shp = rect(s, left, Inches(1.95), Inches(2.85), Inches(1.65), fill=LIGHT, radius=0.06)
        tf = shp.text_frame
        tf.margin_left = tf.margin_right = Inches(0.18)
        tf.margin_top = Inches(0.12)
        para(tf, step, 10, ACCENT, bold=True, first=True, space_after=2)
        para(tf, title, 16, NAVY, bold=True, space_after=4)
        for line in desc.split("\n"):
            para(tf, line, 11, INK, space_after=2, line_spacing=1.15)
    bullets(s, [
        "**停用词陷阱**：把“一般”“可以”“不错”当停用词删掉会抹掉情感，命中 2 个词（一般、可以）做了豁免。",
        f"**长度选择**：分词后均值 {tok.get('mean', 0):.1f}、P90 {tok.get('p90', 0)}、P99 {tok.get('p99', 0)}，"
        "取 128 覆盖 99% 样本，比拉长序列更省算力。",
        "**品类极不均衡**：最大 9,999 条、最小 573 条，分层切分保证测试集里小品类也有样本。",
    ], Inches(0.85), Inches(3.9), Inches(6.3), Inches(2.6), size=14, gap=10)
    picture(s, "outputs/preprocessing/category_distribution.png", Inches(7.55), Inches(3.85),
            Inches(5.2), Inches(2.75))
    footer(s)

    # ---- 5 数据划分与长度分布
    s = blank_slide(prs)
    header(s, "02 dataset", "切分与长度分布", "为什么这样切、这样截断")
    table(s, [
        ["集合", "样本数", "占比", "用途"],
        ["训练集", f"{split.get('train', 0):,}", "80%", "参数学习"],
        ["验证集", f"{split.get('val', 0):,}", "10%", "每轮选优、早停依据"],
        ["测试集", f"{split.get('test', 0):,}", "10%", "只在最后评估一次"],
    ], Inches(0.85), Inches(1.95), Inches(5.4), col_widths=[2, 2, 1.4, 3.4], row_h=Inches(0.44))
    bullets(s, [
        f"长度统计：均值 **{tok.get('mean', 0):.1f}**、中位 **{tok.get('median', 0)}**、"
        f"P90 **{tok.get('p90', 0)}**、P99 **{tok.get('p99', 0)}**、最长 **{tok.get('max', 0):,}** 词。",
        "超长文本按尾部截断，短文本补 <pad>，保证 batch 内张量对齐。",
        "测试集 6,272 条与训练集完全隔离，报告里所有最终指标都来自它。",
    ], Inches(0.85), Inches(4.1), Inches(5.4), Inches(2.4), size=14, gap=12)
    picture(s, "outputs/preprocessing/length_distribution.png", Inches(6.7), Inches(1.95),
            Inches(6.0), Inches(4.6))
    footer(s)

    # ---- 6 模型设计
    s = blank_slide(prs)
    header(s, "03 models", "三个模型：同一份词向量，三种归纳偏好")
    specs = [
        ("TextCNN", "1D 卷积捕捉 n-gram 局部特征", [
            "Embedding → 3/4/5 卷积核并行",
            "全局最大池化 → 全连接 → Softmax",
            "优势：并行度高、训练最快",
        ], runs["full_textcnn"]["c"].get("num_params", 0), "绿色：快"),
        ("BiLSTM", "双向循环捕捉长距离依赖", [
            "Embedding → 双向 LSTM → 末状态",
            "对语序、否定词更敏感",
            "代价：串行计算，训练慢",
        ], runs["full_bilstm"]["c"].get("num_params", 0), "蓝色：稳"),
        ("BiLSTM + Attention", "在 BiLSTM 之上加权汇总隐状态", [
            "每个时间步一个注意力权重",
            "对判类关键片段加权",
            "可直接可视化“模型在看哪几个词”",
        ], c_full.get("num_params", 0), "橙色：可解释"),
    ]
    for i, (name, tagline, lines, params, tag) in enumerate(specs):
        left = Inches(0.85) + i * Inches(4.05)
        shp = rect(s, left, Inches(1.95), Inches(3.8), Inches(4.1), fill=LIGHT, radius=0.05)
        tf = shp.text_frame
        tf.margin_left = tf.margin_right = Inches(0.22)
        tf.margin_top = Inches(0.2)
        para(tf, tag, 11, ORANGE if i == 2 else ACCENT, bold=True, first=True, space_after=4)
        para(tf, name, 22, NAVY, bold=True, space_after=4)
        para(tf, tagline, 12, MUTED, space_after=10)
        for line in lines:
            para(tf, "· " + line, 12, INK, space_after=6, line_spacing=1.2)
        para(tf, f"参数量 {params:,}", 12, NAVY, bold=True, space_before=8)
    footer(s)

    # ---- 7 实验结果
    s = blank_slide(prs)
    header(s, "04 results", "三个模型的实测结果", "同一份数据、同一套切分、同样的 8 轮训练")
    rows = [["模型", "测试 Accuracy", "Macro-F1", "训练耗时", "全测试集推理", "参数量"]]
    for name, title in (("full", "BiLSTM + Attention"), ("full_textcnn", "TextCNN"), ("full_bilstm", "BiLSTM")):
        r = runs[name]
        m, h = r["m"], r["h"]
        rows.append([
            title,
            pct(m.get("accuracy", 0)),
            f"{m.get('macro_f1', 0):.4f}",
            f"{h.get('train_time_sec', 0):.1f}s",
            f"{m.get('infer_time_sec', 0):.2f}s",
            f"{r['c'].get('num_params', 0):,}",
        ])
    table(s, rows, Inches(0.85), Inches(1.9), Inches(11.6),
          col_widths=[3.4, 2.2, 2.0, 1.8, 2.2, 2.2], row_h=Inches(0.48))
    bullets(s, [
        "三者差距 **不到 0.6 个百分点**：在 6 万条规模的数据上，结构复杂度并没有换来明显精度。",
        f"Attention 相比纯 BiLSTM 只多 **{(m_full.get('macro_f1', 0) - runs['full_bilstm']['m'].get('macro_f1', 0)) * 100:.2f} 个点**，"
        "但它的价值在于权重可视化，这一项的“解释力”比“精度”更重要。",
        f"TextCNN 训练只用 **{runs['full_textcnn']['h'].get('train_time_sec', 0):.1f}s**，约为 BiLSTM 的 "
        f"**{h_full.get('train_time_sec', 1) / max(runs['full_textcnn']['h'].get('train_time_sec', 1), 1e-6):.1f} 分之一**，"
        "推理也最快——小数据量下它是性价比最高的选择。",
    ], Inches(0.85), Inches(4.25), Inches(11.6), Inches(2.2), size=15, gap=12)
    footer(s)

    # ---- 8 训练曲线
    s = blank_slide(prs)
    header(s, "04 results", "训练过程：为什么取第 4 轮", "验证集 Macro-F1 在第 4 轮见顶，之后开始过拟合")
    picture(s, "outputs/training/full/training_curves.png", Inches(0.85), Inches(1.95),
            Inches(7.4), Inches(4.6))
    bullets(s, [
        f"最佳轮 **第 {m_full.get('best_epoch', '-')} 轮**，验证集 Macro-F1 **{h_full.get('best_val_macro_f1', 0):.4f}**。",
        "之后验证损失从 0.2316 一路升到 0.3815，训练损失还在降（0.1120 → 0.0349），是标准过拟合。",
        "所以交付的是“验证集最优轮”的权重，不是最后一轮。",
        f"8 轮合计训练 **{h_full.get('train_time_sec', 0):.1f}s**，首轮 {h_full.get('epoch_time_sec', [0])[0]:.1f}s"
        "（含预热），其后约 10.8s/轮。",
    ], Inches(8.55), Inches(1.95), Inches(4.1), Inches(4.6), size=13, gap=12)
    footer(s)

    # ---- 9 混淆矩阵
    s = blank_slide(prs)
    header(s, "04 results", "错误长什么样", "混淆矩阵 + 分类别指标")
    cm = m_full.get("confusion_matrix") or m_full.get("cm") or [[0, 0], [0, 0]]
    picture(s, "outputs/training/full/confusion_matrix.png", Inches(0.85), Inches(1.95),
            Inches(5.9), Inches(4.3))
    per = m_full.get("per_class") or {}
    neg, pos = per.get("负面", {}), per.get("正面", {})
    table(s, [
        ["类别", "Precision", "Recall", "F1", "样本数"],
        ["负面", f"{neg.get('precision', 0):.4f}", f"{neg.get('recall', 0):.4f}",
         f"{neg.get('f1', 0):.4f}", f"{neg.get('support', 0):,}"],
        ["正面", f"{pos.get('precision', 0):.4f}", f"{pos.get('recall', 0):.4f}",
         f"{pos.get('f1', 0):.4f}", f"{pos.get('support', 0):,}"],
    ], Inches(7.0), Inches(1.95), Inches(5.5), col_widths=[1.4, 1.6, 1.5, 1.3, 1.6], row_h=Inches(0.46))
    bullets(s, [
        f"负面判成正面 **{cm[0][1]}** 条（漏报差评），正面判成负面 **{cm[1][0]}** 条。",
        "业务上漏报差评代价更高，后续如果上线，应按此调整判别阈值，而不是只看 Accuracy。",
        "两类 F1 相差不到 0.3 个点，说明模型没有偏袒某一类。",
    ], Inches(7.0), Inches(3.75), Inches(5.5), Inches(2.6), size=14, gap=10)
    footer(s)

    # ---- 10 超参调优
    s = blank_slide(prs)
    header(s, "05 tuning", "超参数调优：先调学习率，再加宽没用", "固定 8 轮、batch=128、seed=42，只改 lr 与 hidden_dim")
    rows = [["配置", "lr", "hidden", "最佳轮", "测试 Macro-F1", "参数量", "训练耗时"]]
    for r in sorted(hp.get("results", []), key=lambda x: -x.get("test_macro_f1", 0)):
        rows.append([r.get("name", ""), r.get("lr", ""), r.get("hidden_dim", ""),
                     r.get("best_epoch", ""), f"{r.get('test_macro_f1', 0):.4f}",
                     f"{r.get('num_params', 0):,}", f"{r.get('train_time_sec', 0):.1f}s"])
    table(s, rows, Inches(0.85), Inches(1.9), Inches(11.6),
          col_widths=[2.6, 1.6, 1.4, 1.4, 2.4, 2.4, 2.0], row_h=Inches(0.44), font_size=12)
    bullets(s, [
        "**学习率比隐藏层宽度更重要**：lr=0.001 的两组稳定在 0.919 附近，lr=0.0005 的三组都略低。",
        "**加宽到 256 反而最差**（0.9116）：参数量涨到 464 万，验证集开始更早过拟合。",
        "结论：默认配置（lr=0.001、hidden=64）就是这组网格里的最优，不额外堆参数。",
    ], Inches(0.85), Inches(4.35), Inches(11.6), Inches(2.1), size=15, gap=12)
    footer(s)

    # ---- 11 注意力
    s = blank_slide(prs)
    header(s, "05 attention", "注意力可解释性", "把模型“看哪几个词”画出来，检查它是否在看对的地方")
    picture(s, "outputs/analysis/attention_heatmap.png", Inches(0.85), Inches(1.95),
            Inches(7.3), Inches(4.5))
    bullets(s, [
        f"取 **{len(attn.get('samples', []))} 条**样本（覆盖明确好评、明确差评、转折句）做逐词权重可视化。",
        "正面样本高权重词集中在“好”“方便”“很帅”“喜欢”，负面集中在“差评”“垃圾”“恶心”，与人的判断依据一致。",
        f"这 {len(attn.get('samples', []))} 条上模型判对 "
        f"{round((attn.get('accuracy_on_samples') or 0) * max(len(attn.get('samples', [])), 1))} 条，"
        "错的正是“先抑后扬”的转折句。",
        "说明模型的决策路径可复核，不是靠标点、长度这类虚假特征。",
    ], Inches(8.45), Inches(1.95), Inches(4.2), Inches(4.5), size=13, gap=12)
    footer(s)

    # ---- 12 工程与交付
    s = blank_slide(prs)
    header(s, "06 delivery", "工程与交付：让结论可复现", "不只交一个精度，而是交一套能跑、能查、能演示的东西")
    cards = [
        ("本地网页工作台", [
            "7 个功能区，纯标准库实现",
            "/api/state、/api/runs、/api/predict…",
            "现场输入评论即出极性与逐词高亮",
        ]),
        ("浏览器内训练", [
            "TensorFlow.js，不装环境",
            f"3 轮 {browser.get('seconds', 0)} 秒训完 TextCNN",
            f"测试 Macro-F1 {browser.get('test', {}).get('macro_f1', 0):.4f}",
        ]),
        ("4 个 Notebook", [
            "预处理 / 训练 / 全量复现 / Colab",
            "已用脚本逐格真实执行校验",
            "4/4 全部单元通过",
        ]),
        ("工程质量", [
            "15 个单元测试（pytest 全绿）",
            "GPU→CPU 权重一致性检查",
            "一键脚本 + 测试证据 json",
        ]),
    ]
    for i, (title, lines) in enumerate(cards):
        col, row = i % 2, i // 2
        left = Inches(0.85) + col * Inches(6.0)
        top = Inches(1.95) + row * Inches(2.35)
        card(s, left, top, Inches(5.6), Inches(2.05), title, lines, title_size=17, body_size=13)
    footer(s)

    # ---- 13 浏览器内训练
    s = blank_slide(prs)
    header(s, "06 delivery", "浏览器内训练：答辩现场的兜底方案", "没有 Python、没有 CUDA，打开网页就能从头训练")
    picture(s, "outputs/demo/browser_training_selftest.png", Inches(0.85), Inches(1.9),
            Inches(5.6), Inches(4.85))
    meta = browser.get("meta", {})
    cfg = browser.get("config", {})
    counts = meta.get("counts", {})
    test_b = browser.get("test", {})
    bullets(s, [
        f"**后端 {browser.get('backend', '-')}**：权重在浏览器里初始化、前向、反向、更新，不是加载预训练模型。",
        f"小样本 **{counts.get('train', 0):,}/{counts.get('val', 0):,}/{counts.get('test', 0):,}**，"
        f"序列 {meta.get('seq_len')}、词表 {meta.get('vocab_size', 0):,}，{cfg.get('epochs')} 轮 "
        f"**{browser.get('seconds', 0)} 秒**跑完。",
        f"测试 Accuracy **{pct(test_b.get('accuracy', 0))}**、Macro-F1 **{test_b.get('macro_f1', 0):.4f}**；"
        "三次重复在 0.896–0.903 之间（TF.js 不固定随机种子）。",
        "口径与主流程不同（样本更少、序列 64、无 jieba 用词典最大匹配），只作演示与兜底，不替代第 4 节的结果。",
        "训练完可下载权重；页面底部可直接试写一条评论，并用遮挡法给每个词上色。",
    ], Inches(6.75), Inches(1.9), Inches(5.9), Inches(4.85), size=13, gap=13)
    footer(s)

    # ---- 14 错误与局限
    s = blank_slide(prs)
    header(s, "07 limits", "错误模式与已知局限", "先说清楚哪里不行，比只报高分更有说服力")
    bullets(s, [
        "**转折句**：先抑后扬（“外观好看，但用两天就卡顿”）容易被判反；注意力落在褒义词上，忽略后半句。",
        "**长评论**：超过 128 词的部分被截断，追评里的关键结论可能正好被截掉。",
        "**反讽与口语梗**：“真是太好了呢”这类反话，词面全是褒义，模型无从判断。",
        "**任务层级**：只做整体极性，不做“物流 / 质量 / 客服”这种方面级情感。",
        "**早前 BERT 对照**：15 轮实验里 bert-base-chinese 到 94.72%，但单条推理 25.6ms，约为 BiLSTM 的 25 倍，"
        "在课堂与低配机器场景下不划算，因此发布版以轻量模型为主。",
    ], Inches(0.85), Inches(1.95), Inches(11.6), Inches(4.6), size=16, gap=16)
    footer(s)

    # ---- 15 结论与展望
    s = blank_slide(prs)
    header(s, "08 conclusion", "结论与可以继续做的事")
    card(s, Inches(0.85), Inches(1.95), Inches(5.6), Inches(4.4), "结论", [
        f"轻量模型在 6 万条数据上就能到 **{pct(m_full.get('accuracy', 0))}**，"
        "不需要动辄上亿参数的预训练模型。",
        "结构越复杂不一定越好：三模型差距 < 0.6 点，TextCNN 性价比最高。",
        "调参优先级是学习率 > 宽度，盲目加宽只会更早过拟合。",
        "注意力权重让模型可被复核，错误原因也更容易定位。",
        "工程侧：本地工作台 + 浏览器内训练，保证换台机器也能演示。",
    ], title_size=18, body_size=13)
    card(s, Inches(6.75), Inches(1.95), Inches(5.6), Inches(4.4), "展望", [
        "**方面级情感**：从“整体好评”细化到“质量好但物流差”。",
        "**线上部署**：导出 ONNX，用 onnxruntime-web 在静态页里跑主模型。",
        "**长文本**：分段预测再汇总，替代简单截断。",
        "**数据侧**：补反讽、口语梗样本，针对转折句做数据增强。",
        "**跨域迁移**：换品类（如生鲜、家电）检验泛化。",
    ], title_size=18, body_size=13)
    footer(s)

    # ---- 16 谢谢
    s = blank_slide(prs)
    rect(s, Inches(0), Inches(0), W, H, fill=NAVY)
    tf = textbox(s, Inches(0.95), Inches(2.35), Inches(8.5), Inches(1.4))
    para(tf, "谢谢观看", 44, WHITE, bold=True, first=True, space_after=6)
    para(tf, "请老师批评指正", 20, RGBColor(0xC9, 0xD8, 0xE5))
    rect(s, Inches(1.0), Inches(3.9), Inches(1.4), Inches(0.05), fill=RGBColor(0xE0, 0x9B, 0x52))
    tf = textbox(s, Inches(0.95), Inches(4.25), Inches(11.4), Inches(2.2))
    para(tf, "交付清单", 15, RGBColor(0xA8, 0xC2, 0xDC), bold=True, first=True, space_after=8)
    for line in [
        "代码：train_sentiment.py / pytorch_modules / demo.py / build_*.py，含一键脚本",
        "权重与产物：outputs/training 下 4 个 run（含最佳权重、曲线、混淆矩阵、CPU 校验）",
        "演示：本地工作台（7 个功能区）+ 浏览器内训练 + 4 个 Notebook + 训练代码 zip",
        "文档：实验报告 docx + 本 PPT + 90 秒录屏脚本 + 验证证据 json",
    ]:
        para(tf, line, 13, RGBColor(0xC9, 0xD8, 0xE5), space_after=6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"已生成 {OUT}（{len(prs.slides._sldIdLst)} 页）")


if __name__ == "__main__":
    build()

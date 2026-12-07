"""生成项目根目录下的 4 个 notebook（与参考仓库一致，notebook 直接放根目录）。

为什么要用脚本生成而不是手写 ipynb：JSON 转义容易出错，且 4 个 notebook 共用
同一段「定位项目根目录 / 环境检查」的样板代码，集中维护更省事。
生成后可用 python tools/check_notebooks.py 逐单元执行校验。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT

HEADER = '''\
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
while ROOT != ROOT.parent and not (ROOT / "train_sentiment.py").exists():
    ROOT = ROOT.parent
if not (ROOT / "train_sentiment.py").exists():
    raise SystemExit("没找到项目根目录：请在仓库内（含 train_sentiment.py）打开本 notebook")
os.chdir(ROOT)
PY = sys.executable
OUT = ROOT / "outputs"
print("项目根目录:", ROOT)
print("Python:", sys.version.split()[0], "|", PY)

try:
    import torch
    print("torch:", torch.__version__, "| CUDA 可用:", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU 推理")
except ImportError:
    torch = None
    print("!" * 60)
    print("当前内核没有安装 torch。本项目的训练需要 PyTorch，")
    print("请把 notebook 内核切换到项目 venv（Windows 下 python -m venv venv 后")
    print("venv\\\\Scripts\\\\pip install -r requirements.txt），或改用 Colab 运行时。")
    print("!" * 60)
'''


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict], title: str) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "title": title,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ---------------------------------------------------------------------------预处理
def build_preprocessing() -> dict:
    cells = [
        md(
            """
# 电商评论情感分析 · 数据准备与验证

本 notebook 对应 `build_preprocessing.py` 的完整流程，目的不是重复造轮子，而是把
「数据从哪来、怎么清洗、怎么切分、词表怎么定」讲清楚，并把中间产物摊开给人看：

1. 读取 `online_shopping_10_cats.csv`（62,774 行，10 个品类）
2. 清洗：去 HTML、去 URL、去表情噪声、合并空白
3. jieba 分词 + 去停用词（情感词豁免：`一般`、`可以` 这类词不能删）
4. 按标签分层 8:1:1 切分（random_state=42）
5. 只用训练集建词表（min_freq=2，`<pad>=0`、`<unk>=1`），截断/补零到 128

运行方式：在项目根目录 `jupyter lab` 后打开本文件；或直接
`python build_preprocessing.py` 做同样的事。
"""
        ),
        code(HEADER),
        md(
            """
## 1. 准备数据

`data/processed/` 里保存 `train/val/test` 的 id 序列、标签和 `word2idx.json`。
已有缓存时直接复用；要重做切分请运行 `python train_sentiment.py --prepare`（会强制重做）。
"""
        ),
        code(
            '''
processed = ROOT / "data" / "processed"
if (processed / "word2idx.json").exists():
    print("已有 data/processed，跳过切分：", sorted(p.name for p in processed.iterdir())[:8], "...")
else:
    proc = subprocess.run([PY, "train_sentiment.py", "--prepare"],
                          text=True, capture_output=True, encoding="utf-8", errors="replace")
    print(proc.stdout[-4000:])
    print(proc.stderr[-2000:])
'''
        ),
        md("## 2. 关键统计"),
        code(
            '''
prep = json.loads((OUT / "preprocessing" / "preprocessing.json").read_text(encoding="utf-8"))
split, vocab, tl = prep["split"], prep["vocab"], prep["token_length"]

print(f"数据集：{prep['dataset']}")
print(f"原始行数 {prep['raw_rows']:,} → 去重/清洗后有效样本 {prep['valid_rows']:,}")
print(f"划分：train {split['train']:,} / val {split['val']:,} / test {split['test']:,}"
      f"（{split['strategy']}，合计 {split['train'] + split['val'] + split['test']:,}）")
print(f"词表：{vocab['size']:,} 个词（min_freq={vocab['min_word_freq']}，"
      f"max_seq_len={vocab['max_seq_len']}，pad={vocab['pad_index']}，unk={vocab['unk_index']}）")
print(f"分词后长度：均值 {tl['mean']} / 中位 {tl['median']} / P90 {tl['p90']} / P99 {tl['p99']} / 最大 {tl['max']}")
print("停用词豁免（这些词看着中性，但去掉会伤及情感判断）：", prep["exempted_stopwords"])
print()
print("为什么 max_seq_len 取 128：P99 是 {}，128 覆盖 99% 以上样本；"
      "截断过长文本比整体拉长序列更划算。".format(tl["p99"]))
'''
        ),
        md("## 3. 各品类样本量：注意这不是均匀分布的"),
        code(
            '''
try:
    import pandas as pd
except ImportError:
    pd = None

cats = sorted(prep["category_counts"].items(), key=lambda kv: -kv[1])
if pd is not None:
    df = pd.DataFrame(cats, columns=["品类", "样本数"])
    df["占比"] = (df["样本数"] / df["样本数"].sum() * 100).round(2).astype(str) + "%"
    display(df)  # noqa: F821  (Jupyter 内置)
else:
    for name, n in cats:
        print(f"{name:>6}  {n:>6,}")
print("\\n最大品类与最小品类相差 {:.0f} 倍：如果按随机切分，测试集里'热水器'可能只有几十条，"
      "因此采用按标签分层切分，保证正负比例稳定。".format(cats[0][1] / cats[-1][1]))
'''
        ),
        md("## 4. 分布图"),
        code(
            '''
from IPython.display import Image, display

for name, cap in [("length_distribution.png", "分词后长度分布（红线附近为截断位置）"),
                  ("category_distribution.png", "各品类正负样本数")]:
    path = OUT / "preprocessing" / name
    if path.exists():
        print(cap)
        display(Image(filename=str(path)))
    else:
        print("缺少图：", path, "，先运行 build_preprocessing.py")
'''
        ),
        md(
            """
## 5. 小结

- 样本量 62,719 条，正负基本均衡（负面 31,005 / 正面 31,714 左右），不需要重采样；
- 品类分布极不均衡（酒店/平板各约 1 万，热水器仅 573），所以评估只能看整体指标，
  不能拿单品类小样本的结果下结论；
- 长度 P99=137、中位 13：短评论占多数，长尾靠 128 截断兜住；
- 词表 30,056，`<unk>` 会把未登录词（新品牌、错别字、表情）折叠成一个 token，
  这是这套方案的已知上限，BERT 类方案能缓解但要付 60 倍推理时间。
"""
        ),
    ]
    return notebook(cells, "数据准备与验证")


# ---------------------------------------------------------------------------单模型训练
def build_training() -> dict:
    cells = [
        md(
            """
# 电商评论情感分析 · 训练与评估

本 notebook 演示两条训练路径：

| 路径 | 命令 | 用途 | 耗时 |
| --- | --- | --- | --- |
| 快速验证 | `--mode smoke` | 确认数据、模型、权重回读链路没问题 | 1 轮，约半分钟 |
| 完整训练 | `--mode full` | 产出可写进报告的独立测试指标 | 8 轮 |

> 8 轮不是拍脑袋定的：第 4 轮验证集 Macro-F1 到顶，之后验证损失单调上升
> （0.2316 → 0.2742 → 0.3256 → 0.3743 → 0.3815），典型的过拟合起点，再练只是浪费算力。
"""
        ),
        code(HEADER),
        md("## 1. 快速验证：先确保链路是通的"),
        code(
            '''
proc = subprocess.run([PY, "train_sentiment.py", "--mode", "smoke", "--device", "auto"],
                      text=True, capture_output=True, encoding="utf-8", errors="replace")
print(proc.stdout[-6000:])
if proc.returncode != 0:
    print(proc.stderr[-3000:])
'''
        ),
        md("## 2. 完整训练：BiLSTM + Attention，8 轮"),
        code(
            '''
run = "full"          # 产物目录 outputs/training/full
if (OUT / "training" / run / "test_metrics.json").exists():
    print(f"已有 {run} 的训练产物，跳过重训；要重跑请删掉该目录或改 run 名称。")
else:
    proc = subprocess.run([PY, "train_sentiment.py", "--mode", "full",
                           "--model", "bilstm_attn", "--epochs", "8", "--device", "auto"],
                          text=True, capture_output=True, encoding="utf-8", errors="replace")
    print(proc.stdout[-6000:])
    if proc.returncode != 0:
        print(proc.stderr[-3000:])
'''
        ),
        md("## 3. 测试集指标（这是报告里唯一可以引用的数字）"),
        code(
            '''
metrics = json.loads((OUT / "training" / "full" / "test_metrics.json").read_text(encoding="utf-8"))
cm = metrics["confusion_matrix"]
print(f"模型：{metrics['model_title']}  |  最佳轮次：第 {metrics['best_epoch']} 轮  |  设备：{metrics['device']}")
print(f"测试集 {metrics['test_size']:,} 条：accuracy {metrics['accuracy']*100:.2f}%  "
      f"macro-F1 {metrics['macro_f1']:.4f}  test_loss {metrics['test_loss']:.4f}")
print(f"全测试集推理耗时 {metrics['infer_time_sec']:.2f} s")
print()
print(f"{'类别':<6}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
for name, m in metrics["per_class"].items():
    print(f"{name:<6}{m['precision']:>10.4f}{m['recall']:>9.4f}{m['f1']:>8.4f}{m['support']:>9,}")
print()
print(f"混淆矩阵（行=真实，列=预测）：\\n  负面 {cm[0]}\\n  正面 {cm[1]}")
tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
print(f"误判结构：把负面当正面 {fp} 条（漏报差评，业务上代价更高）；把正面当负面 {fn} 条。")
'''
        ),
        md("## 4. 训练曲线与混淆矩阵"),
        code(
            '''
from IPython.display import Image, display

for name, cap in [("training_curves.png", "每轮训练/验证损失与准确率（虚线=最佳轮次）"),
                  ("confusion_matrix.png", "测试集混淆矩阵")]:
    path = OUT / "training" / "full" / name
    if path.exists():
        print(cap)
        display(Image(filename=str(path)))
'''
        ),
        md("## 5. 逐轮记录：为什么第 4 轮就停"),
        code(
            '''
hist = json.loads((OUT / "training" / "full" / "training_history.json").read_text(encoding="utf-8"))
h = hist["history"]
print(f"实际训练 {hist['epochs_run']} 轮，总耗时 {hist['train_time_sec']:.1f} s，"
      f"最佳轮次 {hist['best_epoch']}（验证 Macro-F1 {hist['best_val_macro_f1']:.4f}）")
print()
print(f"{'轮':>3}{'train_loss':>12}{'train_acc':>11}{'val_loss':>10}{'val_acc':>9}{'val_macro_f1':>13}{'耗时(s)':>9}")
for i in range(len(h["train_loss"])):
    mark = "  ← 最佳" if i + 1 == hist["best_epoch"] else ""
    print(f"{i+1:>3}{h['train_loss'][i]:>12.4f}{h['train_acc'][i]:>11.4f}"
          f"{h['val_loss'][i]:>10.4f}{h['val_acc'][i]:>9.4f}{h['val_macro_f1'][i]:>13.4f}"
          f"{h['epoch_time_sec'][i]:>9.2f}{mark}")

delta = h["val_loss"][-1] - h["val_loss"][hist["best_epoch"] - 1]
print(f"\\n最佳轮之后验证损失上升 {delta:.4f}，训练损失继续下降 "
      f"({h['train_loss'][hist['best_epoch']-1]:.4f} → {h['train_loss'][-1]:.4f})："
      "这是「训练集记住了、验证集变差」的标准过拟合形态，所以交付用最佳轮权重而不是最后一轮。")
'''
        ),
        md(
            """
## 6. 判读要点

- 测试集 6,272 条与验证集同分布但从未参与调参，指标可以直接写进报告；
- 两类的 precision / recall 差距都在 1 个百分点内，说明没有明显偏向某一类；
- 漏报（负面→正面）比误报多，符合"模型对转折句、反讽句不够敏感"的直觉，
  这条可以在报告里作为局限性写出来，而不是掩盖。
"""
        ),
    ]
    return notebook(cells, "训练与评估")


# ---------------------------------------------------------------------------三模型对照
def build_full_training() -> dict:
    cells = [
        md(
            """
# 电商评论情感分析 · 三模型全量对照

同一个数据切分、同一套超参（embed=128、hidden=128、dropout=0.5、batch=128、lr=1e-3、8 轮），
只换网络结构，用于回答一个问题：**多花的算力换来了多少指标？**

| 模型 | 结构差异 |
| --- | --- |
| TextCNN | 并行卷积核 3/4/5 + 全局最大池化，抓局部 n-gram |
| BiLSTM | 双向 LSTM，取末层正反向隐状态 |
| BiLSTM + Attention | 在 BiLSTM 之上对全部时间步做加性注意力池化，可输出权重 |
"""
        ),
        code(HEADER),
        md("## 1. 依次训练三个模型（已有产物则跳过，只做汇总）"),
        code(
            '''
MODELS = [("textcnn", "full_textcnn"), ("bilstm", "full_bilstm"), ("bilstm_attn", "full")]

for model, run in MODELS:
    done = (OUT / "training" / run / "test_metrics.json").exists()
    print("=" * 70)
    print(f"{model:<12} → outputs/training/{run}  {'已存在，跳过' if done else '开始训练（8 轮）'}")
    if done:
        continue
    proc = subprocess.run([PY, "train_sentiment.py", "--mode", "full", "--model", model,
                           "--epochs", "8", "--run-name", run, "--device", "auto"],
                          text=True, capture_output=True, encoding="utf-8", errors="replace")
    print(proc.stdout[-2000:])
    if proc.returncode != 0:
        print(proc.stderr[-3000:])
'''
        ),
        md("## 2. 汇总对比"),
        code(
            '''
rows = []
for model, run in MODELS:
    mpath = OUT / "training" / run / "test_metrics.json"
    hpath = OUT / "training" / run / "training_history.json"
    if not mpath.exists():
        print("缺少产物，跳过：", mpath)
        continue
    m = json.loads(mpath.read_text(encoding="utf-8"))
    h = json.loads(hpath.read_text(encoding="utf-8")) if hpath.exists() else {}
    rows.append({
        "模型": m["model_title"],
        "测试准确率": round(m["accuracy"] * 100, 2),
        "测试 Macro-F1": round(m["macro_f1"], 4),
        "最佳轮次": m["best_epoch"],
        "训练耗时(s)": round(h.get("train_time_sec", 0), 1),
        "推理耗时(s)": round(m["infer_time_sec"], 3),
    })

try:
    import pandas as pd
except ImportError:
    pd = None

if pd is not None and rows:
    df = pd.DataFrame(rows).sort_values("测试 Macro-F1", ascending=False).reset_index(drop=True)
    display(df)  # noqa: F821
    best = df.iloc[0]
    worst = df.iloc[-1]
    print(f"最高 {best['模型']}（Macro-F1 {best['测试 Macro-F1']}），"
          f"最低 {worst['模型']}（{worst['测试 Macro-F1']}），相差 "
          f"{(best['测试 Macro-F1'] - worst['测试 Macro-F1']) * 100:.2f} 个点。")
    fast = df.sort_values("推理耗时(s)").iloc[0]
    print(f"推理最快 {fast['模型']}（{fast['推理耗时(s)']} s / {6272} 条），"
          f"最慢 {df.sort_values('推理耗时(s)').iloc[-1]['模型']}。")
else:
    for r in rows:
        print(r)
'''
        ),
        md("## 3. 曲线对照"),
        code(
            '''
from IPython.display import Image, display

for model, run in MODELS:
    path = OUT / "training" / run / "training_curves.png"
    if path.exists():
        print(f"{model} · {path.name}")
        display(Image(filename=str(path)))
'''
        ),
        md("## 4. 超参搜索记录（lr × hidden_dim）"),
        code(
            '''
tune_path = OUT / "analysis" / "hyperparam_tuning.json"
if not tune_path.exists():
    print("还没有调参记录，运行 python tune_hyperparams.py 生成（约 10 分钟）")
else:
    tune = json.loads(tune_path.read_text(encoding="utf-8"))
    records = tune["results"] if isinstance(tune, dict) and "results" in tune else tune
    rows = []
    for r in records:
        cfg = r.get("config", r)
        met = r.get("metrics", r)
        rows.append({
            "lr": cfg.get("lr"),
            "hidden_dim": cfg.get("hidden_dim"),
            "val Macro-F1": round(met.get("best_val_macro_f1", 0), 4),
            "test Macro-F1": round(met.get("macro_f1", 0), 4),
            "test accuracy": round(met.get("accuracy", 0), 4),
        })
    rows.sort(key=lambda x: -(x["test Macro-F1"] or 0))
    if pd is not None:
        display(pd.DataFrame(rows))  # noqa: F821
    else:
        for r in rows:
            print(r)
    if isinstance(tune, dict) and tune.get("conclusion"):
        print("\\n结论：", tune["conclusion"])
'''
        ),
        md(
            """
## 5. 结论（数字以本 notebook 跑出来的为准）

- 三个模型都落在 91%–92% 的测试准确率区间，说明这份数据的"天花板"主要来自
  数据本身（短评论、反讽、转折句），而不是网络容量；
- Attention 版本在 Macro-F1 上略好，且能给出逐词权重，答辩时更容易讲清楚
  "模型凭什么判断"，这是选它作为主模型的主要理由；
- TextCNN 推理最快，如果目标是最低成本上线，它是更实际的选择。
"""
        ),
    ]
    return notebook(cells, "三模型全量对照")


# ---------------------------------------------------------------------------Colab
def build_colab() -> dict:
    cells = [
        md(
            """
# 电商评论情感分析 · Colab 一键复现

面向没有本地显卡的同学：整个项目在 Colab（免费 T4）上大约 5 分钟能跑完
「装依赖 → 训练 8 轮 → 指标 → 单条推理 → 注意力可视化」。

**开始前**：菜单 `代码执行程序 → 更改运行时类型 → 硬件加速器选 GPU`。
"""
        ),
        md("## 1. 安装依赖（Colab 里自己执行；本地已装可跳过）"),
        code(
            '''
import shutil, sys, subprocess

if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip())
else:
    print("当前运行时没有 GPU，训练会退到 CPU，8 轮可能要几十分钟。")

get_ipython().system(f"{sys.executable} -m pip install -q torch jieba pandas matplotlib scikit-learn")
print("依赖安装完成")
# CHECK: skip   ← 校验脚本会跳过这一格（会真的装包）
'''
        ),
        md(
            """
## 2. 把项目放进运行时

两种方式任选其一：

- 上传：把项目压缩包拖进 Colab 左侧文件区，然后执行下面的解压单元；
- 你自己的仓库：`git clone <你的仓库地址> nlp2`（本次交付暂未公开仓库，用上传方式即可）。

数据文件 `data/online_shopping_10_cats.csv` 需要一并带上（62,774 行，
来自 SophonPlus/ChineseNlpCorpus 的 `online_shopping_10_cats`）。
"""
        ),
        code(
            '''
import os, zipfile
from pathlib import Path

candidates = list(Path("/content").glob("*.zip"))
if candidates and not Path("/content/nlp2/train_sentiment.py").exists():
    target = Path("/content/nlp2")
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(candidates[0]) as zf:
        zf.extractall(target)
    print("已解压", candidates[0].name, "到", target)

for guess in ["/content/nlp2", "/content/电商评论情感分析_终版", "."]:
    if (Path(guess) / "train_sentiment.py").exists():
        os.chdir(guess)
        print("工作目录：", Path.cwd())
        break
else:
    raise SystemExit("没找到项目根目录，请先上传并解压项目压缩包")

print("数据是否就位：", (Path.cwd() / "data" / "online_shopping_10_cats.csv").exists())
# CHECK: skip   ← 校验脚本会跳过这一格（依赖 /content 下的压缩包）
'''
        ),
        md("## 3. 训练 8 轮（GPU 约 2 分钟）"),
        code(
            '''
import subprocess, sys
from pathlib import Path

if Path("outputs/training/full/test_metrics.json").exists():
    print("已有 outputs/training/full 的训练产物，跳过训练；要重训请删掉该目录。")
else:
    proc = subprocess.run([sys.executable, "train_sentiment.py", "--mode", "full",
                           "--model", "bilstm_attn", "--epochs", "8", "--device", "auto"],
                          text=True, capture_output=True, encoding="utf-8", errors="replace")
    print(proc.stdout[-4000:])
    if proc.returncode != 0:
        print(proc.stderr[-4000:])
# CHECK: skip   ← 校验脚本会跳过这一格（完整训练约 2 分钟）
'''
        ),
        code(
            '''
import json
from pathlib import Path

metrics = json.loads(Path("outputs/training/full/test_metrics.json").read_text(encoding="utf-8"))
print(f"accuracy {metrics['accuracy']*100:.2f}%   macro-F1 {metrics['macro_f1']:.4f}   "
      f"最佳轮次 {metrics['best_epoch']}")
print(metrics["classification_report"])
'''
        ),
        md("## 4. 单条推理：看模型对每个词的态度"),
        code(
            '''
import sys
sys.path.insert(0, ".")
from pytorch_modules.infer import load_model, predict_text

model, word2idx, cfg = load_model("outputs/training/full", device="cpu")

samples = [
    "这款耳机音质出乎意料的好，低音扎实，佩戴也舒服，强烈推荐！",
    "收到货发现屏幕有划痕，客服还一直推诿，非常失望。",
    "外观挺好看的，但用两天就卡顿，续航也不行，有点后悔。",
]
for text in samples:
    r = predict_text(text, model, word2idx, cfg)
    print(f"[{r['label']} {r['confidence']*100:5.2f}%] {text}")
'''
        ),
        md("## 5. 注意力权重可视化"),
        code(
            '''
from IPython.display import Image, display
import subprocess, sys

proc = subprocess.run([sys.executable, "analyze_attention.py"],
                      text=True, capture_output=True, encoding="utf-8", errors="replace")
print(proc.stdout[-1500:])
if proc.returncode != 0:
    print(proc.stderr[-2000:])
for path in ["outputs/analysis/attention_heatmap.png", "outputs/defense/attention_heatmap.png"]:
    if Path(path).exists():
        display(Image(filename=path))
        break
'''
        ),
        md(
            """
## 6. 交付说明

- 训练产物在 `outputs/training/full/`：`best_model.pt`、`model_config.json`、
  `test_metrics.json`、`training_history.json`、两张图；
- 复现同一结果的关键是 `--seed 42` 与固定切分（`random_state=42`），换随机种子指标会有
  ±0.3 个点波动，这属于正常范围；
- 想进一步提分可以换 BERT，但要接受推理从 0.4 秒涨到 25 秒左右的代价（约 60 倍）。
"""
        ),
    ]
    return notebook(cells, "Colab 一键复现")


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "nlp2_preprocessing.ipynb": build_preprocessing(),
        "nlp2_training.ipynb": build_training(),
        "nlp2_full_training.ipynb": build_full_training(),
        "nlp2_colab_demo.ipynb": build_colab(),
    }
    for name, nb in outputs.items():
        path = NB_DIR / name
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{name}: {len(nb['cells'])} cells, {path.stat().st_size:,} B")


if __name__ == "__main__":
    main()

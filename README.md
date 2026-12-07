# NLP-2 电商评论情感分析

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-4.22-FF6F00?logo=tensorflow&logoColor=white)
![Notebooks](https://img.shields.io/badge/Notebooks-4-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-3DA639)
![Demo](https://img.shields.io/badge/Demo-GitHub%20Pages-2ea44f?logo=githubpages&logoColor=white)

**在线演示（免安装，浏览器直接跑）**：<https://hyq11011.github.io/nlp2-sentiment-analysis/>

**三步用起来**：① 打开上面的链接 → ② 左侧导航点「浏览器训练」→ ③ 点「开始训练」，约 13 秒出结果，还能把训练好的权重下载下来。**全程不需要 Python、不需要显卡、不需要联网下载依赖**——TensorFlow.js 与训练数据（约 1.4 MB）都随站点一起托管。

中文电商评论的正负情感二分类：从 6.2 万条真实评论出发，完成数据清洗、分词去停用词、分层切分与词表构建，训练 **TextCNN / BiLSTM / BiLSTM+Attention** 三种模型，并在本地网页工作台（左侧七项功能导航）上提供数据管理、模型配置、训练管理、模型管理、结果评估、推理预测、浏览器训练七个功能区。

全部流程离线可复现：数据、词表、权重都在项目目录内，演示服务只监听本机，不依赖任何外部 API。

- **静态展示页**：`docs/index.html`（可直接用 GitHub Pages 发布）
- **本地演示**：`python demo.py` → <http://127.0.0.1:8765/>
- **浏览器内训练**：`python demo.py` 后切到「浏览器训练」，**不装 Python、不装 CUDA**，用 TensorFlow.js 在本机浏览器里从头训练一个 TextCNN
- **一键准备**：双击 `setup_training.cmd`（建虚拟环境 → 装依赖 → 准备数据 → 小样本验证）

---

## 项目预览

<img src="outputs/demo/static_site.png" width="860" alt="本地网页工作台：左侧七项功能导航">

工作台左侧七项导航：数据管理、模型配置、训练管理、模型管理、结果评估、推理预测、浏览器训练。

| 浏览器内训练（TensorFlow.js，不装环境） | 注意力热力图（BiLSTM+Attention） |
| :---: | :---: |
| <img src="outputs/demo/browser_training_selftest.png" width="420" alt="浏览器内训练实测截图"> | <img src="outputs/analysis/attention_heatmap.png" width="420" alt="注意力热力图"> |

---

## 一、答辩三步指引

1. 双击 `start_demo.cmd`，等终端打印 `电商评论情感分析演示已启动： http://127.0.0.1:8765/`
2. 浏览器打开 <http://127.0.0.1:8765/>
3. 用左侧导航依次切换「数据管理 → 模型配置 → 训练管理 → 模型管理 → 结果评估 → 推理预测」讲解，推理页现场输入或粘贴评论；如果教室电脑没装环境，切到「浏览器训练」现场跑 3 轮

> 包里不带虚拟环境（`venv` 有几百 MB）：`start_demo.cmd` 会自己找解释器，顺序是 项目内 `.venv` → 同级目录下任意 `*\venv` → `py -3`；也可以 `start_demo.cmd 8790` 换端口。
> 换台电脑只讲「浏览器训练」：装个 Python 就行（不需要本项目依赖），在 `demo_web` 目录下 `python -m http.server 8000`，打开 <http://127.0.0.1:8000/index.html#browser>，点「开始训练」等约 13 秒。
> 静态展示页 `docs/index.html` 同样要起服务再访问：`python -m http.server 8000 --directory docs`。

现场不需要联网，也不需要重新训练：`outputs/training/full/best_model.pt` 已经在项目里，服务启动时按需加载到 CPU。

---

## 二、查看内容 / 入口

| 想看的 | 去哪里 |
| --- | --- |
| 复现训练 | `python train_sentiment.py --mode full --device auto`，产物写入 `outputs/training/full/` |
| 已完成的训练与测试 | 本文档「本地实验结果」表；网页「结果评估」页；静态站点 `docs/artifacts/` |
| 浏览器内训练 | 网页「浏览器训练」页，或直接看 `outputs/demo/browser_verification.json` 与 `outputs/demo/browser_training_selftest.png` |
| 交作业的压缩包 | `nlp2_training_code.zip`（项目根目录，代码与 notebook，不含数据与权重） |
| 答辩材料 | `outputs/defense/`：结课答辩 PPT、实验报告、90 秒录屏脚本、注意力热力图 |

---

## 三、任务与判定口径

课程题目给了 `online_shopping_10_cats`，原始标签只有 `0` / `1` 两类，**没有中性、也没有星级**。因此主任务定为**正负二分类**，而不是三分类：

- 若人工用规则法或情感词典硬造中性类，会把大量本身的极性样本错标成中性，引入标签噪声，指标不可信；
- 二分类的边界清晰、可复核，也便于做「同分布独立测试集」评估。

正负样本基本均衡（全量 31,728 正面 / 31,046 负面），所以评估用 **Macro-F1** 为主指标，同时报告 Accuracy 与各类别的精确率/召回率。

> 五星评分细粒度预测（`yf_amazon`）不在本版本范围内：该数据集需要单独手工下载，且标注与清洗口径不同，混进来会破坏「同分布测试」的前提。

---

## 四、数据来源与预处理

数据文件：`data/online_shopping_10_cats.csv`（字段 `cat` / `label` / `review`），来源 SophonPlus/ChineseNlpCorpus。
停用词表：`data/hit_stopwords.txt`（哈工大停用词表）。

| 阶段 | 样本数 | 说明 |
| --- | --- | --- |
| 原始 | 62,774 | 10 个品类 |
| 去空值 / 去重后 | 62,724 | 按 `review` 去重 |
| 过滤分词为空 | **62,719** | 整条评论分词后只剩停用词时丢弃 |
| 训练集 | **50,175** | 分层抽样 80% |
| 验证集 | **6,272** | 用于选最佳轮次 |
| 测试集 | **6,272** | 只在最后评估一次 |

其他关键参数：

- 清洗：去 HTML 标签、去 15 位以上连续字母数字串（订单号）、折叠空白
- 分词：`jieba.lcut` + 去停用词
- 词表：**30,056**（只用训练集统计词频，`min_freq=2`，`<pad>=0`、`<unk>=1`）
- 序列长度：**128**（超出截断、不足补 0）
- 分词后长度：均值 22.0 词、中位数 13 词、P90 48 词、P99 137 词、最长 980 词

**一个必须说明的细节**：哈工大停用词表把「一般」「可以」也列为停用词，但在情感分析里它们本身携带极性强度（「一般」偏弱负面、「可以」偏弱正面）。若不豁免，含这类词的短评论会在分词后变为空列表而被整条丢弃——实测会损失约 20 条样本，且模型永远学不到这些词。本项目的 `pytorch_modules/sentiment_stopwords.py` 维护了一份情感词豁免名单，加载停用词时把它们剔除，目前实际命中 2 个词：**一般、可以**（`docs/` 与网页「数据准备」页都会显示这一豁免列表）。

预处理图表（`outputs/preprocessing/`，静态站点同步到 `docs/assets/preprocessing/`）：

- `length_distribution.png`：训练集评论长度分布
- `category_distribution.png`：各品类正负样本对比
- `preprocessing.json`：数据来源、划分、词表、长度统计

---

## 五、本地复现训练

```bat
:: 1) 建环境（首次运行）
setup_training.cmd

:: 2) 只准备数据
.venv\Scripts\python.exe train_sentiment.py --prepare

:: 3) 快速验证（小样本 1 轮，约 10 秒）
.venv\Scripts\python.exe train_sentiment.py --mode smoke --device auto

:: 4) 完整训练（8 轮）
.venv\Scripts\python.exe train_sentiment.py --mode full --device auto
.venv\Scripts\python.exe train_sentiment.py --mode full --model textcnn --run-name full_textcnn --device auto
.venv\Scripts\python.exe train_sentiment.py --mode full --model bilstm  --run-name full_bilstm  --device auto
```

命令行参数：

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `--mode` | `smoke` / `full` | smoke：训练集抽 4,000 条、验证集 500 条、1 轮，只验证链路 |
| `--model` | `textcnn` / `bilstm` / `bilstm_attn` | 默认 `bilstm_attn` |
| `--epochs` | 整数 | smoke 默认 1，full 默认 8 |
| `--batch-size` | 整数 | 默认 128 |
| `--learning-rate` | 浮点 | 默认 1e-3（Adam） |
| `--device` | `auto` / `cuda` / `cpu` | auto 优先 CUDA，没有显卡自动退到 CPU |
| `--run-name` | 目录名 | 默认 `smoke` / `full` / `full_<model>` |
| `--prepare` | 开关 | **只做数据准备后退出**（不训练），生成 `data/processed/` |
| `--force-prepare` | 开关 | 训练前强制重做数据准备（覆盖已有缓存） |

### 四个 Jupyter Notebook

| 文件 | 内容 | 是否重跑训练 |
| --- | --- | --- |
| `nlp2_preprocessing.ipynb` | 数据清洗、分词、长度统计、词表构建，并生成预处理图表 | 否（只做预处理） |
| `nlp2_training.ipynb` | 三种模型的 smoke 训练，逐轮打印 loss / 验证 Macro-F1 | 是（smoke，约 20 秒） |
| `nlp2_full_training.ipynb` | 完整 8 轮训练与三个模型横向对比，汇总成表格 | 可选（已有产物时直接读 json） |
| `nlp2_colab_demo.ipynb` | 在 Colab 上一键跑通：装依赖、解压、训练、出指标与注意力图 | 是（在 Colab 上） |

这 4 个 notebook 直接放在项目根目录（与参考仓库一致），全量单元校验结果 **4/4 通过**（`python tools/check_notebooks.py`）。

### 在一台全新的电脑上运行

仓库里已经带了**原始数据 `data/online_shopping_10_cats.csv`、停用词表、词表 `word2idx.json` 和主模型权重 `outputs/training/full/best_model.pt`**，所以换机器不需要再下载数据集，也不需要重新训练就能直接推理（另外三个对照 run 只保留指标与曲线，权重未入库，需要时可重新训练）：

| 想做的事 | 需要什么 | 命令 |
| --- | --- | --- |
| 只看推理演示 | Python 3.10–3.12 + torch | `python demo.py` → 打开 `http://127.0.0.1:8765/` |
| 连 Python 都不想装 | 只要浏览器 | 打开 `docs/index.html`，切「浏览器训练」现场训练 |
| 复用现有模型做批量预测 | Python + torch | `python predict_batch.py` |
| 重新训练 | 同上 + `--prepare`（`X_*.npy` 未入库，需本机生成） | `python train_sentiment.py --prepare` 然后 `--mode full` |
| 看训练结果页 | 只要浏览器 | 直接打开 `docs/index.html` |

Windows 用 `setup_training.cmd` / `start_demo.cmd`；macOS 与 Linux 是同一套 Python 命令，只需把 `\.venv\Scripts\python.exe` 换成 `.venv/bin/python`：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv/bin/python train_sentiment.py --prepare
.venv/bin/python demo.py --port 8765
```

注意事项：Python 3.13 及以上暂时装不了 `torch>=2.5`，请用 3.10–3.12；`transformers` 只有早期 BERT 对照实验用到，不装也能跑本仓库的三模型流程；国内网络装依赖建议加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。

---

## 六、数据划分与评估方法

- **划分**：按标签分层 `8:1:1`，`random_state=42`；训练/验证/测试互不重叠，词表只用训练集统计，避免信息泄漏。
- **选模型**：每轮结束在验证集上算 Macro-F1，**取验证集最优轮**保存 `best_model.pt`，而不是取最后一轮（本数据集 3–7 轮后普遍开始过拟合）。
- **测试**：训练结束用 `best_model.pt` 在独立测试集上只评估一次，报告 Accuracy、Macro-F1、混淆矩阵、分类别精确率/召回率。
- **推理耗时**：测试集整批前向传播的墙钟时间，含数据搬运，单位为秒。
- **CPU 权重一致性**（`cpu_verification.json`）：固定 32 条样本，比较训练设备与 CPU 上的输出概率，要求预测类别完全一致、最大概率偏差 < 1e-3。GPU 与 CPU 的浮点累加顺序不同，出现 1e-4 量级差异属正常，因此容差取 1e-3 而不是 0。

---

## 七、训练产物（每个 run 目录 7 个文件）

| 文件 | 内容 |
| --- | --- |
| `best_model.pt` | 验证集最优轮的权重（PyTorch state_dict） |
| `model_config.json` | 模型结构、词表大小、序列长度、类别名、参数量，加载权重必须配套使用 |
| `training_history.json` | 每轮损失/准确率/Macro-F1、训练耗时、最佳轮次 |
| `training_curves.png` | 训练/验证损失与准确率曲线 |
| `test_metrics.json` | 独立测试集指标、混淆矩阵、分类别指标、推理耗时 |
| `confusion_matrix.png` | 混淆矩阵图 |
| `cpu_verification.json` | CPU 与训练设备的输出一致性检查 |

> 为控制仓库体积（约 36 MB），只有主模型 `outputs/training/full/best_model.pt` 保留了权重；`smoke`、`full_textcnn`、`full_bilstm` 三个对照 run 保留其余 6 个文件，指标与曲线都可用，权重可用 `train_sentiment.py --mode full --models textcnn` 重新训练得到。

---

## 八、本地实验结果（8 轮统一口径，RTX 4060 Laptop 8GB，测试集 6,272 条）

| 训练记录 | 模型 | 最佳轮次 | 测试准确率 | 测试 Macro-F1 | 训练耗时 | 全测试集推理 | 参数量 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `smoke` | BiLSTM + Attention（4,000 / 500 条，1 轮） | 1 | 74.20% | 0.7415 | 0.7s | 0.033s（500 条） | 4,112,130 |
| **`full`** | **BiLSTM + Attention** | **4** | **91.93%** | **0.9193** | 140.1s | **0.39s** | 4,112,130 |
| `full_textcnn` | TextCNN | 6 | 91.63% | 0.9163 | 20.2s | 0.098s | 4,001,670 |
| `full_bilstm` | BiLSTM | 5 | 91.45% | 0.9145 | 60.6s | 0.333s | 4,111,874 |

`full` 的混淆矩阵与分类别指标：

- 混淆矩阵 `[[2836, 265], [241, 2930]]`（行=真实，列=预测；顺序为负面、正面）
- 负面：精确率 0.9217 / 召回率 0.9145 / F1 0.9181（3,101 条）；正面：精确率 0.9171 / 召回率 0.9240 / F1 0.9205（3,171 条）

三条结论：

1. **三个模型差距很小**（91.45%–91.93%），说明这份数据的上限主要受标注与文本长度限制，换更深的结构收益有限。
2. **Attention 只比纯 BiLSTM 高 0.48 个百分点**。评论普遍很短（中位数 13 词），关键情感词密度高、位置不敏感，注意力加权池化能在短文本上带来的增益本来就小；它在长文本上通常更明显。
3. **TextCNN 训练最快、推理最快**（0.098s，比 BiLSTM 快约 3 倍），精度只低 0.3 个百分点，如果部署在纯 CPU 环境，它是更划算的选择。

超参数网格（`tools/tune_hyperparams.py`，同口径 8 轮，只改 lr 与 hidden_dim）实测：

| 组合 | 测试 Macro-F1 |
| --- | --- |
| lr=0.001 / hidden=64 | **0.9193** |
| lr=0.0005 / hidden=64 | 0.9177 |
| lr=0.0005 / hidden=128 | 0.9175 |
| lr=0.0005 / hidden=256 | 0.9116 |

结论：**学习率比隐藏层宽度更关键**，把 hidden 加到 256 反而降到 0.9116，只是多花参数量与训练时间。

早期工程（15 轮、同一份数据但切分实现略有差异）的 BERT 对照只作为「精度—成本」参照，不在本包主流程里：**bert-base-chinese 微调 94.72% / 0.9472，但全测试集推理 25.62 秒，是本地 BiLSTM 的约 63 倍**。所以本版本把三套轻量模型作为主流程（可现场复现、CPU 也能跑），BERT 只写进报告的对照分析。

---

## 九、本地演示

```bat
python demo.py                :: 默认 8765
python demo.py --port 8766    :: 换端口
start_demo.cmd                :: 一键启动并自动打开浏览器
```

服务只监听 `127.0.0.1`。七个功能区共用一套 HTTP 接口：

| 接口 | 方法 | 用途 |
| --- | --- | --- |
| `/api/state` | GET | 数据统计、已有训练记录、默认模型 |
| `/api/prepare` | POST | 重新执行数据准备 |
| `/api/train` | POST | 启动一次训练（smoke / full），返回 `job_id` |
| `/api/train/log?id=` | GET | 轮询训练进度与日志 |
| `/api/runs` | GET | 列出全部训练记录的指标 |
| `/api/predict` | POST | 单条评论推理，返回极性、置信度、逐词注意力权重 |
| `/artifact/<run>/<file>` | GET | 下载训练产物（含 `best_model.pt`） |

批量推理（不启网页，直接跑脚本）：

```bat
python predict_batch.py                 :: 用 outputs/training/full
python predict_batch.py --run full_textcnn
```

结果写到 `outputs/demo/predictions.json`。当前样例集 `demo_samples/sample_reviews.csv`（12 条：5 正 / 5 负 / 1 转折 / 1 弱正面）的结果是 **11/12 = 91.67%**，唯一错的是那条先抑后扬的转折句——模型把注意力放在句首的「太小、性价比不是很好」，没抓住句末转折，这条案例直接写进了报告的可解释性分析。

接口实测证据见 `outputs/demo/live-verification.json`：服务 4.11 秒就绪，`/api/state`、`/api/runs`、三条样例 `/api/predict` 全部 200，逐词权重 10/10/9 个。

---

## 十、答辩演示的七个功能区

左侧导航固定七项，右上角三个状态标签（服务 / 数据 / 模型）实时反映运行状态。

| 功能区 | 演示什么 | 讲解要点 |
| --- | --- | --- |
| 数据管理 | 6.2 万条原始评论 → 62,719 条有效样本；10 个品类分布；长度分布；停用词豁免；四条样例评论 | 为什么按 8:1:1 分层、为什么只用训练集建词表 |
| 模型配置 | 三选一的架构卡片；结构摘要（Embedding → 卷积/双向 LSTM → Attention → 全连接）；三种架构参数量与已有最佳指标对照 | 为什么保留三种结构做横向对比；Attention 的权重从哪来 |
| 训练管理 | 现场点一次「快速验证」跑 1 轮，或展示完整训练的参数与逐轮日志、进度条 | 每轮在验证集选最佳轮次，避免拿过拟合的最后一轮 |
| 模型管理 | 四条训练记录的权重体积、参数量、下载按钮、`model_config.json` 全文 | 权重是 `state_dict`，必须配 `model_config.json` 才能复现 |
| 结果评估 | 准确率/Macro-F1/推理耗时、训练曲线、混淆矩阵、分类别指标、CPU 一致性校验 | 精度接近时怎么比：推理成本、部署环境 |
| 推理预测 | 输入评论 → 极性 + 置信度 + 逐词注意力高亮；一键填入四条示例 | 关注词与人的判断依据是否一致；转折句为什么会错 |
| 浏览器训练 | 页面内现场训练 TextCNN：选轮数/批量/学习率/卷积核数 → 进度条、双曲线、指标卡、可下载权重 | 后端 webgl、3 轮约 13 秒；为什么它能当教室电脑没装 Python 时的兜底 |

---

## 十一、浏览器内训练（不装环境也能跑）

`demo_web/browser_trainer.js` + `vendor/tf.min.js`（TensorFlow.js 4.22.0，已随仓库提供，离线可用）在浏览器里做**真正的训练**：权重在页面里随机初始化，由 `model.fit` 做前向、反向与参数更新，不是加载预训练模型。

- 模型：`Embedding(8,002×64) → Conv1D 3/4/5 并行(128 滤波器) → 全局最大池化 → Dropout(0.3) → Dense(2, softmax)`，Adam + sparse categorical crossentropy
- 数据：`build_browser_dataset.py` 从同一份清洗结果里按标签分层抽样 **8,000 / 1,500 / 1,500**，序列 64、词表 8,002，打包成二进制（`demo_web/data/*.bin`，合计约 1.4 MB）
- 中文切词：浏览器里没有 jieba，用**词典最大匹配**（最长 6 字）近似，注释里已写明这是近似而非等价
- 训练过程：逐轮 `fit` 一轮 + 在验证集上算 Macro-F1，记录验证最优权重，轮间 `await tf.nextFrame()` 让出主线程，可随时点「停止」
- 结束：回填最优权重，在独立测试集上算 Accuracy / Macro-F1 / 混淆矩阵；`model.save('downloads://…')` 下载权重，失败则存 IndexedDB，可用「恢复上次训练」取回
- 解释：用**遮挡法**（逐词置 pad 后正面概率的下降量）当关注强度，给输入词上色
- 实测（无头 Edge + WebGL，`tools/browser_verify.py`）：3 轮 **12.8 秒**，测试 Accuracy **89.60%**、Macro-F1 **0.8959**；独立重跑三次为 0.896 / 0.902 / 0.903（TF.js 未固定随机种子，请按区间表述）

它与第 8 节的主流程结果**不是同一口径**（样本更少、序列 64、无 jieba），只作为演示与兜底，不替代主结果。页面自检与截图见 `outputs/demo/browser_verification.json`、`outputs/demo/browser_training_selftest.png`。

复现命令：

```bat
python tools/browser_verify.py --epochs 3 --screenshot
```

---

## 十二、验证证据清单

| 文件 | 内容 |
| --- | --- |
| `outputs/verification.json` | **总汇总**：数据规模、四个 run 的指标、超参网格、浏览器训练、接口实测、静态站、自检结论，一个文件看全部（`python tools/build_verification.py` 生成） |
| `outputs/demo/browser_verification.json` | 浏览器内训练实测指标、逐轮曲线数据、渲染自检（4 张指标卡 / 4 条验证记录 / 4 条预测 / 13 行日志 / 两张曲线均有墨迹） |
| `outputs/demo/browser_training_selftest.png` | 训练完成后的页面截图（97 KB） |
| `outputs/demo/live-verification.json` | 本地工作台真实起服务后的接口实测记录 |
| `outputs/demo/static-site-verification.json` | 静态站实测：11 个关键文件全 200，无头浏览器真实请求到 `vendor/tf.min.js` 与 `data/*.bin` |
| `outputs/demo/static_site.png` | 静态站首页截图（1280×1700，199 KB） |
| `outputs/training/full/{test_metrics,training_history,cpu_verification}.json` | 主模型指标、逐轮历史、CPU 一致性 |
| `outputs/analysis/hyperparam_tuning.json` | 超参网格四组结果 |
| `outputs/analysis/attention_samples.json` | 注意力可视化样本与权重 |

---

## 十三、答辩材料

- `outputs/defense/NLP-2_电商评论情感分析_结课答辩.pptx`：**16 页**汇报（任务范围 → 数据与预处理 → 三个模型 → 实测对比 → 训练曲线与最佳轮 → 混淆矩阵与分类别 → 超参调优 → 注意力可解释性 → 工程与交付 → 浏览器内训练 → 局限 → 结论），数字全部运行时从 `outputs/*.json` 读取，与本文档同一口径
- `outputs/defense/NLP-2_电商评论情感分析_实验报告.docx`：完整实验报告（153 段、14 张表，含超参调优、可解释性案例、浏览器内训练一节）
- `outputs/defense/NLP-2_90秒录屏脚本.txt`：90 秒演示录屏的分镜与剪辑要求
- `nlp2_training_code.zip`（项目根目录）：代码与 notebook 打包（37 个文件，约 463 KB，不含数据与权重）
- `outputs/analysis/attention_heatmap.png`：注意力热力图原图

**口径说明**：本版本 PPT、报告、README、静态页统一为 **8 轮**口径（BiLSTM + Attention 91.93% / Macro-F1 0.9193）。早期 15 轮与 BERT 的数字只在报告里作为对照出现，不再作为主结果。

---

## 十四、更新静态站点

```bat
python build_pages.py
```

会把 `demo_web/`（含 `browser_trainer.js`、`vendor/tf.min.js`、`data/` 小样本）与训练产物（不含权重）组装到 `docs/`：`index.html`、`app.js`、`styles.css`、`workbench.json`、`artifacts/<run>/*`、`assets/preprocessing/*`，并写入 `.nojekyll`。把 `docs/` 推到 GitHub 仓库后，在仓库 Settings → Pages 里选择「Deploy from a branch → main → /docs」即可。

静态页里训练/数据准备/推理三个按钮会置灰（没有后端），但**「浏览器训练」在静态页上照样能用**——它只依赖浏览器与同目录下的 `vendor/tf.min.js`。注意要用 `python -m http.server` 之类启动本地服务再访问（直接双击 `index.html` 时 `fetch` 读不到 `data/*.bin`，页面会给出提示）。

---

## 十五、目录结构

```
电商评论情感分析_终版/
├─ train_sentiment.py        训练入口（--prepare / --mode smoke|full / --model）
├─ demo.py                   本地演示服务（七功能区 + HTTP 接口）
├─ predict_batch.py          批量推理示例
├─ build_preprocessing.py    生成 outputs/preprocessing/ 图表与说明
├─ build_browser_dataset.py  生成浏览器训练用的小样本（demo_web/data/）
├─ analyze_attention.py      注意力可视化与案例导出
├─ tune_hyperparams.py       超参网格（lr × hidden_dim）
├─ build_pages.py            生成 docs/ 静态站点
├─ setup_training.cmd        建虚拟环境 + 装依赖 + 准备数据 + 验证
├─ start_demo.cmd            一键启动演示
├─ requirements.txt
├─ pytorch_modules/
│  ├─ data_loader.py         清洗 / 分词 / 词表 / 编码 / Dataset
│  ├─ sentiment_stopwords.py 情感词停用词豁免名单
│  ├─ model.py               TextCNN / BiLSTM / BiLSTM+Attention
│  ├─ train.py               训练循环、验证选轮、产物写出、CPU 校验
│  └─ infer.py               加载产物、单条/批量推理、注意力权重
├─ demo_web/                 index.html / app.js / styles.css / browser_trainer.js
│  ├─ vendor/                tf.min.js（TensorFlow.js 4.22.0）+ LICENSE
│  ├─ data/                  浏览器训练小样本（*.bin / vocab.json / meta.json）
│  └─ bt_selftest.html       浏览器训练自检页（自动训练并回传结果）
├─ nlp2_*.ipynb              4 个 notebook：预处理 / smoke 训练 / 完整训练 / Colab 演示
├─ tools/                    打包、校验、取证脚本（见第十二节与下方说明）
├─ tests/                    15 个单元测试
├─ demo_samples/             sample_reviews.csv（12 条带标签样例）
├─ data/                     online_shopping_10_cats.csv / hit_stopwords.txt / processed/
├─ outputs/
│  ├─ preprocessing/         两张图 + preprocessing.json
│  ├─ training/{smoke,full,full_textcnn,full_bilstm}/
│  ├─ analysis/              超参网格、注意力样本与热力图
│  ├─ demo/                  predictions.json / 浏览器与接口取证
│  ├─ legacy/bert_15epoch/   早期 BERT 对照实验证据（result json / 训练日志 / 曲线 / 脚本）
│  └─ defense/               PPT / 报告 / 录屏脚本 / 代码 zip / 热力图
└─ docs/                     静态站点（GitHub Pages 用）
```

`tools/` 下的脚本都属于「构建与取证」，不参与训练主流程：

| 脚本 | 用途 |
| --- | --- |
| `tools/build_notebooks.py` | 生成 4 个 notebook（避免手写 JSON 转义） |
| `tools/check_notebooks.py` | 逐个单元执行 notebook，验证它们真的能跑 |
| `tools/browser_verify.py` | 无头 Edge 打开自检页跑浏览器训练，回传指标与截图 |
| `tools/live_verify.py` | 真起 `demo.py`，实测接口并落盘 |
| `tools/pack_training_code.py` | 打根目录 `nlp2_training_code.zip` |

---

## 十六、测试与自检

```bat
.venv\Scripts\python.exe -m pytest tests/ -q          :: 15 个单元测试
.venv\Scripts\python.exe tools/check_notebooks.py     :: 4 个 notebook 逐单元执行
```

| 文件 | 覆盖内容 |
| --- | --- |
| `tests/test_data_loader.py` | 清洗、分词去停用词、情感词豁免回归、词表构建、定长编码 |
| `tests/test_models.py` | 三种模型输出形状、注意力权重归一化、padding 位置权重为 0、padding 行零向量 |
| `tests/test_infer.py` | 训练产物回读、单条预测、空输入保护、未登录词回落 `<unk>` |

当前全部 **15 项通过**（约 4 秒，CPU）；4 个 notebook 亦全部通过。

---

## 十七、已知限制与后续工作

1. **转折句式**：先抑后扬的评论会被句首负面线索带偏（样例集中唯一错误即为该类型）。后续可引入分句级注意力或数据增强（构造转折样本）。
2. **长评论截断**：超过 128 词的部分直接截断，追评里的关键结论可能被截掉；可改分段预测再汇总。
3. **短文本、无上下文**：中位数 13 词，缺少上下文时「一般」这类弱极性词依赖词表记忆较多。
4. **未做方面级情感**：只判整体极性，不区分「质量好但物流差」。
5. **浏览器训练与主流程不同口径**：小样本、序列 64、词典最大匹配切词，指标低约 2 个点属预期，仅作演示与兜底。
6. **五星评分任务**：`yf_amazon` 需要独立下载与清洗，未纳入本版本。

---

## 十八、环境

Python 3.10+，PyTorch 2.5+（CPU 或 CUDA 均可），其余见 `requirements.txt`：numpy / pandas / scikit-learn / matplotlib / jieba / tqdm。
本仓库实验结果在 Windows 11 + Python 3.12 + torch 2.5.1（CUDA 12.1）+ RTX 4060 Laptop 8GB 上得到；纯 CPU 也能跑完整流程（训练约慢 20–30 倍）。

浏览器训练需要 Edge / Chrome / Firefox 任一支持 WebGL 的浏览器；自检脚本默认用 `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`，可用 `--browser` 参数指定其他路径。

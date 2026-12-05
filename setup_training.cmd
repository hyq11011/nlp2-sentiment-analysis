@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ==== 电商评论情感分析 · 训练环境准备 ====
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo 未找到 python 命令。请先安装 Python 3.10-3.12 并在安装时勾选 Add to PATH。
    pause
    exit /b 1
)
echo [0/4] 检测到 Python：
python --version

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] 创建虚拟环境 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo 创建虚拟环境失败，请确认已安装 Python 3.10+ 并加入 PATH
        pause
        exit /b 1
    )
) else (
    echo [1/4] 已存在虚拟环境 .venv
)

echo [2/4] 安装依赖（清华镜像）...
".venv\Scripts\python.exe" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
".venv\Scripts\python.exe" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo 依赖安装失败，请检查网络后重试
    pause
    exit /b 1
)

echo [3/4] 准备数据（约 1-2 分钟，只做分词与切分，不训练）...
".venv\Scripts\python.exe" train_sentiment.py --prepare
if errorlevel 1 (
    echo 数据准备失败，请确认 data\online_shopping_10_cats.csv 与 data\hit_stopwords.txt 存在
    pause
    exit /b 1
)

echo [4/4] 快速验证训练（小样本 1 轮）...
".venv\Scripts\python.exe" train_sentiment.py --mode smoke --device auto

echo.
echo ==== 准备完成 ====
echo 完整训练：.venv\Scripts\python.exe train_sentiment.py --mode full --device auto
echo 启动演示：start_demo.cmd
pause

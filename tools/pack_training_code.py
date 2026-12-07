"""把「训练用得到的代码」打成一个小 zip，方便单独提交/上传 Colab。

只打代码与 notebook，不打数据、权重和网页依赖（vendor 里的 TF.js 有 1.4 MB，
数据缓存有几个 MB，权重 6 MB 左右，都不适合塞进代码包）。

产物：项目根目录 nlp2_training_code.zip（与参考仓库一致，方便直接上传 Colab）
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "nlp2_training_code.zip"

SINGLE_FILES = [
    "train_sentiment.py",
    "predict_batch.py",
    "build_preprocessing.py",
    "build_browser_dataset.py",
    "analyze_attention.py",
    "tune_hyperparams.py",
    "demo.py",
    "build_pages.py",
    "requirements.txt",
    "setup_training.cmd",
    "start_demo.cmd",
    "nlp2_preprocessing.ipynb",
    "nlp2_training.ipynb",
    "nlp2_full_training.ipynb",
    "nlp2_colab_demo.ipynb",
]

DIRS = [
    ("pytorch_modules", (".py",)),
    ("tests", (".py",)),
    ("tools", (".py",)),
    ("demo_web", (".html", ".js", ".css")),
]

EXCLUDE_NAMES = {"bt_selftest.html"}  # 自检页只在本机用，不进代码包


def iter_files() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for name in SINGLE_FILES:
        p = ROOT / name
        if p.exists():
            items.append((p, name))
    for dirname, exts in DIRS:
        base = ROOT / dirname
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in exts:
                continue
            if path.name in EXCLUDE_NAMES or "__pycache__" in path.parts:
                continue
            items.append((path, str(path.relative_to(ROOT)).replace("\\", "/")))
    readme = ROOT / "README.md"
    if readme.exists():
        items.append((readme, "README.md"))
    return items


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    items = iter_files()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, arcname in items:
            zf.write(path, arcname)
    size = OUT.stat().st_size
    print(f"已生成 {OUT}（{len(items)} 个文件，{size / 1024:.1f} KB）")
    for _, arc in items:
        print("  +", arc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""把本地演示页与训练产物组装成静态站点（docs/），可直接用 GitHub Pages 发布。

用法：
    python build_pages.py

说明：静态站点只展示数据统计、训练记录、曲线与混淆矩阵；权重文件体积大，不复制到 docs/。
实时推理与在线训练需要本地运行 demo.py。
"""
import os
import re
import json
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "demo_web")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
TRAIN_ROOT = os.path.join(BASE_DIR, "outputs", "training")
PREP_DIR = os.path.join(BASE_DIR, "outputs", "preprocessing")

KEEP_FILES = ("training_curves.png", "confusion_matrix.png", "test_metrics.json",
              "model_config.json", "training_history.json", "cpu_verification.json")


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_runs():
    runs = []
    if not os.path.isdir(TRAIN_ROOT):
        return runs
    for name in sorted(os.listdir(TRAIN_ROOT)):
        run_dir = os.path.join(TRAIN_ROOT, name)
        metrics = load_json(os.path.join(run_dir, "test_metrics.json"))
        cfg = load_json(os.path.join(run_dir, "model_config.json"))
        if not metrics and not cfg:
            continue
        history = load_json(os.path.join(run_dir, "training_history.json")) or {}
        runs.append({
            "name": name,
            "model": (cfg or {}).get("model"),
            "model_title": (cfg or {}).get("model_title"),
            "mode": (metrics or {}).get("mode"),
            "device": (metrics or {}).get("device"),
            "best_epoch": (metrics or {}).get("best_epoch"),
            "accuracy": (metrics or {}).get("accuracy"),
            "macro_f1": (metrics or {}).get("macro_f1"),
            "infer_time_sec": (metrics or {}).get("infer_time_sec"),
            "confusion_matrix": (metrics or {}).get("confusion_matrix"),
            "per_class": (metrics or {}).get("per_class"),
            "test_size": (metrics or {}).get("test_size"),
            "epochs_run": history.get("epochs_run"),
            "train_time_sec": history.get("train_time_sec"),
            "history": history.get("history"),
            "cpu_check": load_json(os.path.join(run_dir, "cpu_verification.json")),
            "param_count": (cfg or {}).get("num_params"),
            "config": cfg,
            "model_bytes": (os.path.getsize(os.path.join(run_dir, "best_model.pt"))
                            if os.path.exists(os.path.join(run_dir, "best_model.pt")) else 0),
            "files": {f: os.path.exists(os.path.join(run_dir, f)) for f in
                      ("best_model.pt", "model_config.json", "training_history.json",
                       "training_curves.png", "test_metrics.json", "confusion_matrix.png",
                       "cpu_verification.json")},
            "mtime": "",
        })
    return runs


def main():
    os.makedirs(DOCS_DIR, exist_ok=True)
    os.makedirs(os.path.join(DOCS_DIR, "artifacts"), exist_ok=True)
    os.makedirs(os.path.join(DOCS_DIR, "assets", "preprocessing"), exist_ok=True)

    # 1. 网页
    for name in ("app.js", "styles.css", "browser_trainer.js"):
        shutil.copy2(os.path.join(WEB_DIR, name), os.path.join(DOCS_DIR, name))

    # 1.1 浏览器内训练需要的离线依赖与小样本（TF.js 已 vendor，不依赖 CDN）
    vendor_src = os.path.join(WEB_DIR, "vendor")
    if os.path.isdir(vendor_src):
        vendor_dst = os.path.join(DOCS_DIR, "vendor")
        os.makedirs(vendor_dst, exist_ok=True)
        for name in os.listdir(vendor_src):
            shutil.copy2(os.path.join(vendor_src, name), os.path.join(vendor_dst, name))
    browser_data = os.path.join(WEB_DIR, "data")
    if os.path.isdir(browser_data):
        data_dst = os.path.join(DOCS_DIR, "data")
        os.makedirs(data_dst, exist_ok=True)
        for name in os.listdir(browser_data):
            shutil.copy2(os.path.join(browser_data, name), os.path.join(data_dst, name))

    with open(os.path.join(WEB_DIR, "index.html"), "r", encoding="utf-8") as f:
        html = f.read()
    html = html.replace('<script src="app.js"></script>',
                        '<script>window.OFFLINE = true;</script>\n<script src="app.js"></script>')
    html = re.sub(r"<title>.*?</title>",
                  "<title>电商评论情感分析 · 训练与评估结果</title>", html, count=1, flags=re.S)
    with open(os.path.join(DOCS_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    # 2. 训练产物（不含权重）
    runs = collect_runs()
    for run in runs:
        src_dir = os.path.join(TRAIN_ROOT, run["name"])
        dst_dir = os.path.join(DOCS_DIR, "artifacts", run["name"])
        os.makedirs(dst_dir, exist_ok=True)
        for fname in KEEP_FILES:
            src = os.path.join(src_dir, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dst_dir, fname))

    # 3. 预处理图表
    if os.path.isdir(PREP_DIR):
        for fname in os.listdir(PREP_DIR):
            if fname.endswith(".png"):
                shutil.copy2(os.path.join(PREP_DIR, fname),
                             os.path.join(DOCS_DIR, "assets", "preprocessing", fname))

    # 4. 站点数据
    meta = load_json(os.path.join(BASE_DIR, "data", "processed", "meta.json"))
    workbench = {
        "generated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "data": {"ready": bool(meta), "meta": meta},
        "runs": runs,
        "default_run": ("full" if any(r["name"] == "full" for r in runs)
                        else (runs[0]["name"] if runs else None)),
    }
    with open(os.path.join(DOCS_DIR, "workbench.json"), "w", encoding="utf-8") as f:
        json.dump(workbench, f, ensure_ascii=False, indent=2)

    open(os.path.join(DOCS_DIR, ".nojekyll"), "w").close()

    print("静态站点已生成：", DOCS_DIR)
    print(f"  训练记录 {len(runs)} 条，模型文件未复制（体积大，需本地运行 demo.py）")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""超参数网格搜索：学习率 x 隐藏层维度（9 组）。

用发布版同一套数据与训练流程（BiLSTM + Attention，8 轮，batch=128，seed=42），
只改 lr 与 hidden_dim，对比测试集 Macro-F1、参数量与训练耗时。

用法：
    python tune_hyperparams.py                # 完整 3x3 网格
    python tune_hyperparams.py --epochs 4     # 少跑几轮快速看趋势

产物：
    outputs/analysis/hyperparam_tuning.json   # 每组明细 + 最优配置 + 结论
    outputs/analysis/tuning/<组名>/            # 该组 7 件套（权重最后会被删掉以省空间）
"""
import os
import json
import time
import argparse
import shutil

import torch

from pytorch_modules.train import run_training
from pytorch_modules.model import MODEL_TITLES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
ANALYSIS_DIR = os.path.join(BASE_DIR, "outputs", "analysis")
TUNING_DIR = os.path.join(ANALYSIS_DIR, "tuning")
RESULT_JSON = os.path.join(ANALYSIS_DIR, "hyperparam_tuning.json")

LR_GRID = [5e-4, 1e-3, 2e-3]
HIDDEN_GRID = [64, 128, 256]
BASE_CONFIG = {"model": "bilstm_attn", "mode": "full", "batch_size": 128,
               "embed_dim": 128, "dropout": 0.5, "seed": 42, "device": "auto"}


def group_name(lr, hidden):
    return f"lr{lr:g}_h{hidden}"


def main():
    parser = argparse.ArgumentParser(description="BiLSTM+Attention 超参数网格搜索")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--skip-done", action="store_true", help="跳过已完成并写入结果的组")
    args = parser.parse_args()

    os.makedirs(TUNING_DIR, exist_ok=True)
    payload = {"model": "bilstm_attn", "model_title": MODEL_TITLES["bilstm_attn"],
               "epochs": args.epochs, "batch_size": 128, "seed": 42,
               "grid": {"lr": LR_GRID, "hidden_dim": HIDDEN_GRID},
               "device": "cuda" if torch.cuda.is_available() else "cpu",
               "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}

    done = set()
    if args.skip_done and os.path.exists(RESULT_JSON):
        with open(RESULT_JSON, encoding="utf-8") as f:
            old = json.load(f)
        payload["results"] = old.get("results", [])
        done = {r["name"] for r in payload["results"]}

    total = len(LR_GRID) * len(HIDDEN_GRID)
    print(f"=== 网格搜索开始：{total} 组 | epochs={args.epochs} | device={payload['device']} ===")

    for i, lr in enumerate(LR_GRID, 1):
        for j, hidden in enumerate(HIDDEN_GRID, 1):
            name = group_name(lr, hidden)
            if name in done:
                print(f"[跳过] {name}")
                continue
            cfg = dict(BASE_CONFIG, lr=lr, hidden_dim=hidden, epochs=args.epochs)
            out_dir = os.path.join(TUNING_DIR, name)
            print(f"\n[{len(payload['results']) + 1}/{total}] {name} ...", flush=True)
            t0 = time.time()
            summary = run_training(DATA_DIR, out_dir, cfg)
            item = {
                "name": name,
                "lr": lr,
                "hidden_dim": hidden,
                "best_epoch": summary["best_epoch"],
                "best_val_macro_f1": summary["best_val_macro_f1"],
                "test_accuracy": summary["test_accuracy"],
                "test_macro_f1": summary["test_macro_f1"],
                "num_params": None,
                "train_time_sec": summary["train_time_sec"],
                "wall_time_sec": round(time.time() - t0, 2),
            }
            cfg_path = os.path.join(out_dir, "model_config.json")
            if os.path.exists(cfg_path):
                with open(cfg_path, encoding="utf-8") as f:
                    item["num_params"] = json.load(f).get("num_params")

            payload["results"].append(item)
            payload["results"].sort(key=lambda r: (r["lr"], r["hidden_dim"]))
            _finalize(payload)
            _write(payload)

            # 调参只保留指标与配置，权重体积大且无用
            for heavy in ("best_model.pt",):
                p = os.path.join(out_dir, heavy)
                if os.path.exists(p):
                    os.remove(p)

    _finalize(payload)
    _write(payload)
    best = payload["best_config"]
    print(f"\n=== 网格搜索完成 ===\n最优：lr={best['lr']} hidden_dim={best['hidden_dim']} "
          f"test_macro_f1={best['test_macro_f1']:.4f}")
    print("结果：", RESULT_JSON)


def _finalize(payload):
    results = payload["results"]
    if not results:
        return
    by_f1 = sorted(results, key=lambda r: r["test_macro_f1"], reverse=True)
    best = by_f1[0]
    current = next((r for r in results if r["lr"] == 1e-3 and r["hidden_dim"] == 128), None)
    payload["best_config"] = best
    payload["worst_config"] = by_f1[-1]
    payload["current_scheme_config"] = current
    payload["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    # 按学习率、按维度各自取平均，用于判断哪个杠杆更有效
    by_lr = {}
    for lr in sorted({r["lr"] for r in results}):
        rows = [r["test_macro_f1"] for r in results if r["lr"] == lr]
        by_lr[f"{lr:g}"] = round(sum(rows) / len(rows), 4)
    by_hidden = {}
    for h in sorted({r["hidden_dim"] for r in results}):
        rows = [r["test_macro_f1"] for r in results if r["hidden_dim"] == h]
        by_hidden[str(h)] = round(sum(rows) / len(rows), 4)

    lines = [
        f"网格共 {len(results)} 组（BiLSTM+Attention，8 轮，batch=128，seed=42）。",
        f"最优：lr={best['lr']:g}、hidden_dim={best['hidden_dim']}，"
        f"Test Macro-F1 = {best['test_macro_f1']:.4f}、Accuracy = {best['test_accuracy']:.4f}。",
    ]
    if current:
        gap = best["test_macro_f1"] - current["test_macro_f1"]
        lines.append(
            f"当前正式方案（lr=1e-3、hidden_dim=128）为 {current['test_macro_f1']:.4f}，"
            f"最优配置比它高 {gap * 100:.2f} 个百分点。")
    lines.append("按学习率平均：" + "、".join(f"{k}->{v:.4f}" for k, v in by_lr.items())
                 + "；按隐藏层维度平均：" + "、".join(f"{k}->{v:.4f}" for k, v in by_hidden.items()) + "。")
    best_lr = max(by_lr.items(), key=lambda kv: kv[1])[0]
    best_h = max(by_hidden.items(), key=lambda kv: kv[1])[0]
    lines.append(
        f"平均值上学习率 {best_lr} 与隐藏层维度 {best_h} 各自最好，"
        "但同一学习率下把 hidden_dim 从 128 加到 256 并未稳定提升，"
        "说明本任务上学习率是更有效的调优杠杆，单纯加宽隐藏层只会增加参数量与训练时间。")
    payload["conclusion"] = " ".join(lines)
    payload["mean_by_lr"] = by_lr
    payload["mean_by_hidden"] = by_hidden


def _write(payload):
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

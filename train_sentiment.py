# -*- coding: utf-8 -*-
"""电商评论情感分析 · 训练入口。

用法示例：
    python train_sentiment.py --prepare          # 只做数据准备（生成 data/processed），不训练
    python train_sentiment.py --mode smoke --device cpu
    python train_sentiment.py --mode full --device auto --epochs 8 --batch-size 128
    python train_sentiment.py --force-prepare --mode full   # 重做数据准备后再训练
    python train_sentiment.py --mode full --model textcnn --run-name full_textcnn
    python train_sentiment.py --mode full --model bilstm  --run-name full_bilstm

产物写到 outputs/training/<run-name>/，包含权重、配置、曲线、指标、CPU 一致性检查。
"""
import os
import sys
import json
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from pytorch_modules.data_loader import prepare_dataset
from pytorch_modules.train import run_training
from pytorch_modules.model import MODEL_CHOICES, MODEL_TITLES

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
RAW_CSV = os.path.join(BASE_DIR, "data", "online_shopping_10_cats.csv")
STOPWORDS = os.path.join(BASE_DIR, "data", "hit_stopwords.txt")
TRAIN_ROOT = os.path.join(BASE_DIR, "outputs", "training")


def ensure_data(force=False):
    need = force or not os.path.exists(os.path.join(DATA_DIR, "X_train.npy"))
    if need:
        print("=== 准备数据 ===")
        meta = prepare_dataset(RAW_CSV, DATA_DIR, STOPWORDS)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    else:
        print("=== 复用已有特征缓存 ===", DATA_DIR)
    return DATA_DIR


def main():
    parser = argparse.ArgumentParser(description="电商评论情感分析训练入口")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full",
                        help="smoke: 小样本 1 轮快速验证；full: 完整数据训练")
    parser.add_argument("--model", choices=list(MODEL_CHOICES), default="bilstm_attn")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None,
                        help="产物子目录名，默认 smoke / full / full_<model>")
    parser.add_argument("--prepare", action="store_true",
                        help="只执行数据准备（生成 data/processed）后退出，不训练")
    parser.add_argument("--force-prepare", action="store_true",
                        help="训练前强制重做数据准备（覆盖已有缓存）")
    args = parser.parse_args()

    if args.prepare:
        data_dir = ensure_data(force=True)
        print("\n=== 数据准备完成（未训练）===")
        print("下一步：python train_sentiment.py --mode smoke --device auto")
        return None

    data_dir = ensure_data(force=args.force_prepare)

    if args.run_name:
        run_name = args.run_name
    elif args.mode == "smoke":
        run_name = "smoke"
    elif args.model == "bilstm_attn":
        run_name = "full"
    else:
        run_name = f"full_{args.model}"
    out_dir = os.path.join(TRAIN_ROOT, run_name)

    epochs = args.epochs if args.epochs is not None else (1 if args.mode == "smoke" else 8)
    config = {
        "model": args.model,
        "mode": args.mode,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "lr": args.learning_rate,
        "device": args.device,
        "seed": args.seed,
    }

    print(f"=== 开始训练：{MODEL_TITLES[args.model]} | mode={args.mode} | epochs={epochs} "
          f"| batch={args.batch_size} | lr={args.learning_rate} | device={args.device} ===")
    summary = run_training(data_dir, out_dir, config)
    print("\n=== 训练完成 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()

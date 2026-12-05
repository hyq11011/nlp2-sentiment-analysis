# -*- coding: utf-8 -*-
"""批量推理示例：读取 demo_samples/sample_reviews.csv，逐条预测并写出结果。

用法：
    python predict_batch.py
    python predict_batch.py --run full_textcnn
    python predict_batch.py --csv demo_samples/sample_reviews.csv --out outputs/demo/predictions.json
"""
import os
import sys
import json
import argparse

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from pytorch_modules.infer import load_model, predict_text

TRAIN_ROOT = os.path.join(BASE_DIR, "outputs", "training")
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")


def main():
    parser = argparse.ArgumentParser(description="批量推理示例")
    parser.add_argument("--run", default="full", help="outputs/training/ 下的训练记录名")
    parser.add_argument("--csv", default=os.path.join(BASE_DIR, "demo_samples", "sample_reviews.csv"))
    parser.add_argument("--out", default=os.path.join(BASE_DIR, "outputs", "demo", "predictions.json"))
    args = parser.parse_args()

    run_dir = os.path.join(TRAIN_ROOT, args.run)
    if not os.path.exists(os.path.join(run_dir, "best_model.pt")):
        raise SystemExit(f"未找到训练产物：{run_dir}\\best_model.pt\n先运行：python train_sentiment.py --mode full --device auto")

    model, word2idx, cfg = load_model(run_dir, device="cpu")
    df = pd.read_csv(args.csv)

    rows, correct = [], 0
    for _, row in df.iterrows():
        res = predict_text(str(row["review"]), model, word2idx, cfg)
        gold = int(row["label"])
        pred_id = res.get("label_id") if res.get("ok") else None
        hit = pred_id == gold
        correct += int(hit)
        rows.append({
            "review": row["review"],
            "gold": "正面" if gold == 1 else "负面",
            "pred": res.get("label"),
            "confidence": res.get("confidence"),
            "correct": bool(hit),
            "top_tokens": [t["token"] for t in res.get("top_tokens", [])],
        })
        print(f"[{'✓' if hit else '✗'}] gold={rows[-1]['gold']} pred={res.get('label')} "
              f"conf={res.get('confidence'):.4f} | {str(row['review'])[:22]}...")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    summary = {
        "run": args.run,
        "model": cfg.get("model_title"),
        "samples": len(rows),
        "correct": correct,
        "accuracy": round(correct / max(len(rows), 1), 4),
        "predictions": rows,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n样例集准确率：{correct}/{len(rows)} = {summary['accuracy']:.2%}")
    print("结果已写入：", args.out)


if __name__ == "__main__":
    main()

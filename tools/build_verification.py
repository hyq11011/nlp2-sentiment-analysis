"""把所有实测证据汇总成一份 outputs/verification.json。

答辩或复查时只需要看这一个文件：数据规模、四个 run 的指标、超参网格、注意力样本、
浏览器内训练、本地接口、静态站点，以及自检（单元测试 / notebook / 语法）的结论。

默认只读已落盘的产物并跑一遍单元测试；加 --with-notebooks 会把 4 个 notebook
逐个单元执行一遍（需要 torch，耗时数分钟）。

用法::

    python tools/build_verification.py
    python tools/build_verification.py --with-notebooks
    python tools/build_verification.py --no-tests
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def load(*parts: str) -> dict | None:
    path = OUT.joinpath(*parts)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def run(cmd: list[str], timeout: float = 900.0) -> dict:
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        ok = proc.returncode == 0
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()[-6:]
        return {"cmd": cmd, "ok": ok, "returncode": proc.returncode,
                "seconds": round(time.time() - started, 1), "tail": tail}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "ok": False, "error": "timeout", "seconds": round(time.time() - started, 1)}
    except Exception as exc:  # noqa: BLE001
        return {"cmd": cmd, "ok": False, "error": str(exc)}


def collect_runs() -> dict:
    runs = {}
    for run_dir in sorted((OUT / "training").glob("*")):
        if not run_dir.is_dir():
            continue
        meta = load("training", run_dir.name, "model_config.json") or {}
        metrics = load("training", run_dir.name, "test_metrics.json")
        history = load("training", run_dir.name, "training_history.json")
        cpu = load("training", run_dir.name, "cpu_verification.json")
        if not metrics:
            continue
        runs[run_dir.name] = {
            "model": metrics.get("model"),
            "num_params": meta.get("num_params"),
            "best_epoch": metrics.get("best_epoch"),
            "epochs_run": history.get("epochs_run") if history else None,
            "accuracy": metrics.get("accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "test_loss": metrics.get("test_loss"),
            "test_size": metrics.get("test_size"),
            "infer_time_sec": metrics.get("infer_time_sec"),
            "train_time_sec": history.get("train_time_sec") if history else None,
            "device": metrics.get("device"),
            "confusion_matrix": metrics.get("confusion_matrix") or metrics.get("cm"),
            "per_class": metrics.get("per_class"),
            "cpu_verified": (cpu or {}).get("ok"),
        }
    return runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-notebooks", action="store_true", help="额外逐单元执行 4 个 notebook（慢）")
    ap.add_argument("--no-tests", action="store_true", help="跳过单元测试")
    ap.add_argument("--python", type=str, default=sys.executable, help="跑测试用的解释器，默认当前解释器")
    args = ap.parse_args()

    pre = load("preprocessing", "preprocessing.json") or {}
    pre_vocab = pre.get("vocab") or {}
    pre_split = pre.get("split") or {}
    browser = load("demo", "browser_verification.json") or {}
    live = load("demo", "live-verification.json") or {}
    static = load("demo", "static-site-verification.json") or {}
    tuning = load("analysis", "hyperparam_tuning.json") or {}
    attention = load("analysis", "attention_samples.json") or {}

    checks: dict = {}
    if not args.no_tests:
        checks["unit_tests"] = run([args.python, "-m", "pytest", "tests/", "-q"], timeout=300)
    if args.with_notebooks:
        checks["notebooks"] = run([args.python, "tools/check_notebooks.py"], timeout=1800)

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project": "NLP-2 电商评论情感分析",
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
        "preprocessing": {
            "raw_rows": pre.get("raw_rows"),
            "valid_rows": pre.get("valid_rows"),
            "splits": pre_split,
            "vocab_size": pre_vocab.get("size"),
            "min_word_freq": pre_vocab.get("min_word_freq"),
            "max_seq_len": pre_vocab.get("max_seq_len"),
            "token_length": pre.get("token_length"),
            "exempted_stopwords": pre.get("exempted_stopwords"),
            "category_counts": pre.get("category_counts"),
        },
        "runs": collect_runs(),
        "tuning": tuning.get("results") or tuning,
        "tuning_best": tuning.get("best_config"),
        "attention_cases": len(attention.get("samples") or []) or None,
        "browser_training": {
            "ok": browser.get("ok"),
            "backend": browser.get("backend"),
            "seconds": browser.get("seconds"),
            "config": browser.get("config"),
            "dataset": browser.get("meta"),
            "metrics": browser.get("test"),
            "history": browser.get("history"),
            "render_check": browser.get("render_check"),
            "screenshot": (browser.get("screenshot") or {}).get("path"),
        },
        "live_api": {
            "ok": bool(live.get("all_predictions_ok")) and bool(live.get("no_error_log")),
            "base_url": live.get("base_url"),
            "startup_seconds": live.get("started_in_sec"),
            "predictions": live.get("checks"),
            "runs_listed": live.get("runs"),
        },
        "static_site": {
            "ok": (static or {}).get("ok"),
            "markup": (static or {}).get("markup"),
            "browser": (static or {}).get("browser"),
        },
        "checks": checks,
    }

    ok_all = bool(payload["runs"]) and bool(payload["browser_training"]["ok"])
    ok_all = ok_all and (payload["live_api"]["ok"] is not False) and (payload["static_site"]["ok"] is not False)
    for name, result in checks.items():
        ok_all = ok_all and bool(result.get("ok"))
    payload["ok"] = ok_all

    target = OUT / "verification.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[verify] -> {target}  ok={ok_all}")
    for run_name, info in payload["runs"].items():
        print(f"  {run_name:<14} acc={info['accuracy']:.4f} f1={info['macro_f1']:.4f} "
              f"epochs={info['epochs_run']} train={info['train_time_sec']}s")
    if browser:
        m = payload["browser_training"]["metrics"] or {}
        print(f"  browser        acc={m.get('accuracy')} f1={round(m.get('macro_f1') or 0, 4)} "
              f"seconds={payload['browser_training']['seconds']}")
    for name, result in checks.items():
        print(f"  {name:<14} ok={result.get('ok')} ({result.get('seconds')}s)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

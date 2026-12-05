"""真的把 demo.py 跑起来，逐个接口打一遍，留下可复查的证据。

浏览器内训练有 tools/browser_verify.py 负责，这个脚本负责另一半：
本地演示服务（数据准备 / 训练记录 / 单条推理）是否真的能用。
结果写到 outputs/demo/live-verification.json，并顺手截一张页面图。

用法（用带 torch 的解释器）：
    python tools/live_verify.py                # 默认 8791 端口
    python tools/live_verify.py --port 8801 --no-shot
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "outputs" / "demo" / "live-verification.json"
OUT_PNG = ROOT / "outputs" / "demo" / "console.png"

EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

SAMPLES = [
    ("先夸后贬的转折句", "外观挺好看的，但用两天就卡顿，续航也不行，有点后悔。"),
    ("明确好评", "东西收到了，质量很好，物流也快，下次还会回购。"),
    ("明确差评", "太差了，做工粗糙，用了一次就坏了，客服还不理人。"),
]


def http_json(url: str, payload: dict | None = None, timeout: float = 60.0) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


def wait_ready(base: str, timeout: float) -> float:
    start = time.time()
    while time.time() - start < timeout:
        try:
            status, _ = http_json(base + "/api/state", timeout=3)
            if status == 200:
                return time.time() - start
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"{timeout}s 内服务没有就绪")


def free_port(preferred: int) -> int:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]


def shot(url: str, png: Path) -> bool:
    if not EDGE.exists():
        print(f"[shot] 没找到 Edge：{EDGE}")
        return False
    png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            str(EDGE),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={tmp}",
            "--hide-scrollbars",
            "--window-size=1440,1500",
            "--virtual-time-budget=9000",
            f"--screenshot={png}",
            url,
        ]
        # 页面会定时轮询 /api/state，headless 有时等不到「空闲」就一直挂着，
        # 所以这里必须给超时兜底，超时也只是少一张图，不影响接口证据。
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=75)
        except subprocess.TimeoutExpired:
            print("[shot] Edge 截图超时（页面轮询导致），跳过截图")
            return png.exists() and png.stat().st_size > 5000
    ok = png.exists() and png.stat().st_size > 5000
    print(f"[shot] {'成功' if ok else '失败'} {png if ok else proc.stderr[-300:]}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--no-shot", action="store_true")
    args = ap.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError:
        print("当前解释器没有 torch，请用项目 venv 的 python 运行本脚本。")
        return 2

    port = free_port(args.port)
    base = f"http://127.0.0.1:{port}"
    log_path = ROOT / "outputs" / "demo" / "live-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, "demo.py", "--port", str(port)],
        cwd=str(ROOT), stdout=log_file, stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    report: dict = {"base_url": base, "started_in_sec": None, "checks": []}
    try:
        report["started_in_sec"] = round(wait_ready(base, args.timeout), 2)
        print(f"[serve] {base} 就绪，用时 {report['started_in_sec']}s")

        status, state = http_json(base + "/api/state")
        meta = (state or {}).get("data", {})
        report["state"] = {
            "status": status,
            "data_ready": meta.get("ready"),
            "valid_rows": (meta.get("meta") or {}).get("valid_rows"),
            "runs": [r.get("name") for r in state.get("runs", [])],
            "default_run": state.get("default_run"),
        }
        print(f"[api] /api/state -> {status} 数据就位={meta.get('ready')} 记录={report['state']['runs']}")

        status, runs = http_json(base + "/api/runs")
        listing = runs.get("runs") if isinstance(runs, dict) else runs
        report["runs"] = {
            "status": status,
            "count": len(listing or []),
            "metrics": [
                {"name": r.get("name"), "accuracy": r.get("accuracy"), "macro_f1": r.get("macro_f1")}
                for r in (listing or [])
            ],
        }
        print(f"[api] /api/runs -> {status} {report['runs']['count']} 条")

        default_run = report["state"]["default_run"]
        for title, text in SAMPLES:
            status, res = http_json(base + "/api/predict", {"text": text, "run": default_run})
            item = {
                "sample": title,
                "text": text,
                "status": status,
                "ok": bool(res.get("ok", True)) and "label" in res,
                "label": res.get("label"),
                "confidence": res.get("confidence"),
                "scores": res.get("scores"),
                "count": len(res.get("tokens") or []),
                "top_token": (res.get("top_tokens") or [{}])[0].get("token"),
            }
            report["checks"].append(item)
            print(f"[api] /api/predict [{title}] -> {status} {item['label']} "
                  f"置信度 {item['confidence']} 逐词 {item['count']} 个")

        report["all_predictions_ok"] = all(c["ok"] for c in report["checks"])
        if not args.no_shot:
            report["screenshot_ok"] = shot(base + "/", OUT_PNG)
        report["no_error_log"] = "Traceback" not in log_path.read_text(encoding="utf-8", errors="replace")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 证据写入 {OUT_JSON}")
    return 0 if report.get("all_predictions_ok") and report.get("no_error_log") else 1


if __name__ == "__main__":
    raise SystemExit(main())

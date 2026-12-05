"""浏览器内训练的自证脚本。

用途：启动一个只读静态服务托管 demo_web/，用无头 Edge 打开 bt_selftest.html，
页面自己跑完 TensorFlow.js 训练后把逐轮记录与测试集指标 POST 回来，
本脚本落盘成 outputs/demo/browser_verification.json，并顺手截一张结果图。

用法（在项目根目录）：
    python tools/browser_verify.py                     # 默认 3 轮，Edge 无头
    python tools/browser_verify.py --epochs 5 --keep   # 保留浏览器进程便于观察

没有 Edge 时可以用 --serve-only 只起服务，再手动打开
http://127.0.0.1:8799/bt_selftest.html 看结果（同一份 json 也会落盘）。
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "demo_web"
OUT_DIR = ROOT / "outputs" / "demo"

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/usr/bin/microsoft-edge",
]


def find_edge() -> str | None:
    for path in EDGE_CANDIDATES:
        if Path(path).exists():
            return path
    return shutil.which("msedge") or shutil.which("microsoft-edge")


class Handler(http.server.SimpleHTTPRequestHandler):
    report_path: Path

    def log_message(self, fmt, *args):  # 静默访问日志
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            payload = {"raw": body.decode("utf-8", "replace")}
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.send_response(204)
        self.end_headers()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve(port: int, report: Path) -> http.server.ThreadingHTTPServer:
    handler = functools.partial(Handler, directory=str(WEB_DIR))
    Handler.report_path = report
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--filters", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=900.0, help="等待训练回传的秒数上限")
    ap.add_argument("--screenshot", action="store_true", help="另起一次无头浏览器截图（重放已落盘结果）")
    ap.add_argument("--serve-only", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--no-gpu", action="store_true", help="禁用 GPU（强制 CPU 后端，便于对比耗时）")
    ap.add_argument("--browser", type=str, default=None, help="浏览器可执行文件路径，省略则自动查找 Edge/Chromium")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUT_DIR / "browser_verification.json"
    if report.exists():
        report.unlink()

    httpd = serve(args.port, report)
    base = f"http://127.0.0.1:{args.port}/bt_selftest.html"
    url = f"{base}?epochs={args.epochs}&batch={args.batch}&filters={args.filters}"
    print(f"[serve] {WEB_DIR} -> {url}")
    if args.serve_only:
        print("[serve] Ctrl+C 结束")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return 0

    edge = args.browser or find_edge()
    if not edge or not Path(edge).exists():
        print("[browser] 没找到浏览器（可用 --browser 指定路径），请手动打开：", url)
        return 2

    profile = Path(tempfile.mkdtemp(prefix="bt-edge-"))
    cmd = [
        edge,
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-features=Translate,MediaRouter",
        f"--user-data-dir={profile}",
        "--window-size=1200,1700",
        "--allow-insecure-localhost",
        url,
    ]
    if args.no_gpu:
        cmd.insert(2, "--disable-gpu")
    print("[browser] 启动无头 Edge，等待页面自动训练…")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    t0 = time.time()
    payload = None
    while time.time() - t0 < args.timeout:
        if report.exists():
            time.sleep(0.6)
            try:
                payload = json.loads(report.read_text(encoding="utf-8"))
                break
            except Exception:
                pass
        if proc.poll() is not None and not report.exists():
            print("[browser] 浏览器提前退出且没有回传结果")
            break
        time.sleep(1)

    if payload is None:
        print("[browser] 超时未收到回传；请打开页面手动看控制台")
    else:
        took = time.time() - t0
        ok = bool(payload.get("ok"))
        test = payload.get("test") or {}
        print(f"[result] ok={ok} 回传耗时 {took:.1f}s 后端={payload.get('backend')} "
              f"测试准确率={test.get('accuracy')} macro_f1={test.get('macro_f1')}")
        if payload.get("history"):
            for row in payload["history"]:
                print("         epoch {}: loss={:.4f} acc={:.4f} val_loss={:.4f} val_f1={:.4f}".format(
                    row.get("epoch"), row.get("loss") or 0, row.get("acc") or 0,
                    row.get("val_loss") or 0, row.get("val_f1") or 0))
        if payload.get("error"):
            print("[result] 页面报错：", payload["error"])
        if payload.get("render_check"):
            print("[result] 渲染自检：", json.dumps(payload["render_check"], ensure_ascii=False))

    if not args.keep and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    # 截图：页面会把上一次结果存在 localStorage，?replay=1 时直接重放渲染
    if args.screenshot and payload:
        shot = OUT_DIR / "browser_training_selftest.png"
        replay_report = OUT_DIR / "browser_replay_check.json"
        if replay_report.exists():
            replay_report.unlink()
        Handler.report_path = replay_report
        shot_cmd = [
            edge,
            "--headless=new",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-features=Translate,MediaRouter",
            f"--user-data-dir={profile}",
            "--window-size=1200,1700",
            "--virtual-time-budget=8000",
            f"--screenshot={shot}",
            base + "?replay=1",
        ]
        print("[shot] 截图 ->", shot)
        subprocess.run(shot_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        if shot.exists():
            print(f"[shot] 完成 {shot.stat().st_size} B")
        time.sleep(1)
        if replay_report.exists():
            try:
                replay = json.loads(replay_report.read_text(encoding="utf-8"))
                check = replay.get("render_check") or {}
                payload["screenshot"] = {
                    "path": shot.name,
                    "bytes": shot.stat().st_size if shot.exists() else 0,
                    "render_check": check,
                }
                payload["replay_payload"] = {k: replay.get(k) for k in ("replay", "ok", "seconds")}
                report.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                print("[shot] 渲染自检：", json.dumps(check, ensure_ascii=False))
            except Exception as exc:  # noqa: BLE001
                print("[shot] 重放结果解析失败：", exc)

    if not args.keep:
        httpd.shutdown()
        time.sleep(0.3)
        shutil.rmtree(profile, ignore_errors=True)
    return 0 if payload and payload.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())

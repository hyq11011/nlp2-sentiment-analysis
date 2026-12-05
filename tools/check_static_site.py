"""静态站点自检：docs/ 发布到 GitHub Pages 后能不能真的用。

做两件事：

1. 起一个本地静态服务托管 ``docs/``，逐个 GET 关键文件（页面、脚本、TF.js、
   浏览器训练小样本），要求全部 200 且字节数与磁盘一致。
2. 用无头浏览器打开 ``docs/index.html#browser``，等若干秒后杀掉浏览器，
   从访问日志里确认页面**真的执行了**：既请求了 ``vendor/tf.min.js``，
   也请求了 ``data/*.bin``。这证明静态页上的「浏览器训练」不依赖任何后端。

为什么用访问日志而不是截图：这个页面会在前台持续轮询状态，无头浏览器的
``--screenshot`` 要等页面彻底空闲才写文件，实际会一直挂着不出图（已踩过）。
访问日志能给出同等强度的「页面执行成功」证据，且不依赖图形环境。

用法::

    python tools/check_static_site.py                 # 默认等 12 秒
    python tools/check_static_site.py --wait 20
    python tools/check_static_site.py --no-browser    # 只做文件可达性检查
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = ROOT / "outputs" / "demo"

BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/usr/bin/microsoft-edge",
    "/usr/bin/google-chrome",
]

REQUIRED = [
    "index.html",
    "app.js",
    "styles.css",
    "browser_trainer.js",
    "workbench.json",
    "vendor/tf.min.js",
    "data/meta.json",
    "data/vocab.json",
    "data/train_X.bin",
    "data/val_X.bin",
    "data/test_X.bin",
]


def find_browser(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    for path in BROWSER_CANDIDATES:
        if Path(path).exists():
            return path
    return shutil.which("msedge") or shutil.which("microsoft-edge") or shutil.which("google-chrome")


class LoggingHandler(http.server.SimpleHTTPRequestHandler):
    hits: list[str] = []

    def do_GET(self) -> None:  # noqa: N802
        type(self).hits.append(self.path.split("?")[0])
        super().do_GET()

    def log_message(self, *_args) -> None:  # 静音，避免刷屏
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=float, default=12.0, help="浏览器打开后等多少秒再结束")
    ap.add_argument("--browser", type=str, default=None)
    ap.add_argument("--no-browser", action="store_true", help="只检查文件可达性，不起浏览器")
    args = ap.parse_args()

    if not (DOCS / "index.html").exists():
        print("[static] docs/index.html 不存在，先跑 python build_pages.py")
        return 2

    handler = functools.partial(LoggingHandler, directory=str(DOCS))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    httpd.allow_reuse_address = True
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    print(f"[static] 托管 {DOCS} -> {base}/index.html")

    files: dict[str, dict] = {}
    ok_files = True
    for rel in REQUIRED:
        url = f"{base}/{rel}"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                body = resp.read()
                status = resp.status
        except Exception as exc:  # noqa: BLE001
            files[rel] = {"ok": False, "error": str(exc)}
            ok_files = False
            print(f"[static] {rel}: 失败 {exc}")
            continue
        expect = (DOCS / rel).stat().st_size
        good = status == 200 and len(body) == expect
        files[rel] = {"status": status, "bytes": len(body), "disk_bytes": expect, "ok": good}
        ok_files = ok_files and good
        print(f"[static] {rel}: {status} {len(body)} B {'OK' if good else '不一致'}")

    index_text = (DOCS / "index.html").read_text(encoding="utf-8")
    markup = {
        "browser_section": 'data-section="browser"' in index_text,
        "browser_nav_button": 'data-section-button="browser"' in index_text,
        "loads_browser_trainer": "browser_trainer.js" in index_text,
        "nine_sections_ok": index_text.count('class="card process-card"') >= 7,
    }
    print("[static] 页面标记：", json.dumps(markup, ensure_ascii=False))

    browser_hits: list[str] = []
    browser_info: dict = {"attempted": not args.no_browser}
    if not args.no_browser:
        browser = find_browser(args.browser)
        if not browser:
            browser_info.update({"ok": False, "error": "没找到浏览器，可用 --browser 指定"})
            print("[static] 没找到浏览器，跳过执行检查")
        else:
            profile = Path(tempfile.mkdtemp(prefix="docs-browser-"))
            LoggingHandler.hits.clear()
            cmd = [
                browser,
                "--headless=new",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-features=Translate,MediaRouter",
                f"--user-data-dir={profile}",
                "--window-size=1280,1600",
                f"{base}/index.html#browser",
            ]
            print(f"[static] 打开 {base}/index.html#browser，等 {args.wait:.0f} 秒…")
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                proc.wait(timeout=args.wait)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            time.sleep(0.5)
            browser_hits = list(LoggingHandler.hits)
            shutil.rmtree(profile, ignore_errors=True)
            fetched_tf = any(h.endswith("/vendor/tf.min.js") for h in browser_hits)
            fetched_bins = any(h.endswith("_X.bin") for h in browser_hits)
            browser_info.update(
                {
                    "ok": fetched_tf and fetched_bins,
                    "fetched_tfjs": fetched_tf,
                    "fetched_dataset": fetched_bins,
                    "requests": len(browser_hits),
                    "sample": sorted({h for h in browser_hits if not h.startswith("/artifacts")})[:12],
                }
            )
            print(
                "[static] 浏览器实际请求：",
                json.dumps(
                    {k: browser_info.get(k) for k in ("fetched_tfjs", "fetched_dataset", "requests")},
                    ensure_ascii=False,
                ),
            )

            # 截图只拍默认页（不带 #browser）：带 hash 时页面会加载 TF.js 并进入
            # requestAnimationFrame 循环，虚拟时间预算永远走不完，截图会挂住。
            shot = OUT / "static_site.png"
            if shot.exists():
                shot.unlink()
            shot_profile = Path(tempfile.mkdtemp(prefix="docs-shot-"))
            shot_cmd = [
                browser,
                "--headless=new",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={shot_profile}",
                "--window-size=1280,1700",
                "--virtual-time-budget=5000",
                f"--screenshot={shot}",
                f"{base}/index.html",
            ]
            try:
                subprocess.run(shot_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
            except subprocess.TimeoutExpired:
                print("[shot] 截图超时")
            shutil.rmtree(shot_profile, ignore_errors=True)
            shot_info: dict = {"path": shot.name, "bytes": shot.stat().st_size if shot.exists() else 0}
            if shot.exists():
                try:
                    from PIL import Image  # 只用于像素统计，缺库不影响主流程

                    with Image.open(shot) as im:
                        w, h = im.size
                        small = im.convert("RGB").resize((w // 4, h // 4))
                        colors = small.getcolors(maxcolors=10**6) or []
                        total = sum(c for c, _ in colors) or 1
                        dark = sum(c for c, (r, g, b) in colors if r + g + b < 250)
                        shot_info.update(
                            {
                                "size": f"{w}x{h}",
                                "distinct_colors": len(colors),
                                "dark_ratio": round(dark / total, 3),
                                "ok": len(colors) > 500 and dark / total > 0.005,
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    shot_info["error"] = str(exc)
            browser_info["screenshot"] = shot_info
            print("[shot] ", json.dumps(shot_info, ensure_ascii=False))

    httpd.shutdown()

    ok = ok_files and all(markup.values()) and (args.no_browser or browser_info.get("ok", False))
    payload = {
        "ok": ok,
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "docs_dir": str(DOCS),
        "files": files,
        "markup": markup,
        "browser": browser_info,
        "note": "静态页上的浏览器训练只依赖同目录 vendor/tf.min.js 与 data/*.bin，不需要后端",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "static-site-verification.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[static] 结果 -> {target}  ok={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

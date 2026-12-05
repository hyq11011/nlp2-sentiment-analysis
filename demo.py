# -*- coding: utf-8 -*-
"""电商评论情感分析 · 本地演示服务。

启动：
    python demo.py                 # 默认 http://127.0.0.1:8765/
    python demo.py --port 8766

四个功能区共用一套接口：
    数据准备  GET  /api/state          读取数据统计与已有训练记录
              POST /api/prepare        准备或验证本地数据
    模型训练  POST /api/train          启动一次训练（快速验证 / 完整训练）
              GET  /api/train/log      轮询训练进度与日志
    结果评估  GET  /api/runs           列出全部训练产物的指标
    实时推理  POST /api/predict        单条评论推理 + 逐词注意力权重

服务只监听本机；模型权重与特征缓存都从项目内目录读取，不联网。
"""
import os
import sys
import json
import time
import uuid
import threading
import webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from pytorch_modules.data_loader import prepare_dataset
from pytorch_modules.train import run_training
from pytorch_modules.infer import load_model, predict_text
from pytorch_modules.model import MODEL_CHOICES, MODEL_TITLES

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
RAW_CSV = os.path.join(BASE_DIR, "data", "online_shopping_10_cats.csv")
STOPWORDS = os.path.join(BASE_DIR, "data", "hit_stopwords.txt")
TRAIN_ROOT = os.path.join(BASE_DIR, "outputs", "training")
WEB_DIR = os.path.join(BASE_DIR, "demo_web")

_lock = threading.Lock()
_JOBS = {}
_MODEL_CACHE = {"key": None, "obj": None}


# ---------------------------------------------------------------- 工具函数
def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def list_runs():
    """扫描 outputs/training/ 下的全部训练记录。"""
    runs = []
    if not os.path.isdir(TRAIN_ROOT):
        return runs
    for name in sorted(os.listdir(TRAIN_ROOT)):
        run_dir = os.path.join(TRAIN_ROOT, name)
        if not os.path.isdir(run_dir):
            continue
        metrics = read_json(os.path.join(run_dir, "test_metrics.json"))
        cfg = read_json(os.path.join(run_dir, "model_config.json"))
        history = read_json(os.path.join(run_dir, "training_history.json"))
        cpu_check = read_json(os.path.join(run_dir, "cpu_verification.json"))
        if not metrics and not cfg:
            continue
        runs.append({
            "name": name,
            "model": (cfg or {}).get("model", (metrics or {}).get("model")),
            "model_title": (cfg or {}).get("model_title", MODEL_TITLES.get((metrics or {}).get("model"), "")),
            "mode": (metrics or {}).get("mode"),
            "device": (metrics or {}).get("device"),
            "best_epoch": (metrics or {}).get("best_epoch"),
            "accuracy": (metrics or {}).get("accuracy"),
            "macro_f1": (metrics or {}).get("macro_f1"),
            "infer_time_sec": (metrics or {}).get("infer_time_sec"),
            "confusion_matrix": (metrics or {}).get("confusion_matrix"),
            "per_class": (metrics or {}).get("per_class"),
            "test_size": (metrics or {}).get("test_size"),
            "epochs_run": (history or {}).get("epochs_run"),
            "train_time_sec": (history or {}).get("train_time_sec"),
            "history": (history or {}).get("history"),
            "cpu_check": cpu_check,
            "model_bytes": (os.path.getsize(os.path.join(run_dir, "best_model.pt"))
                            if os.path.exists(os.path.join(run_dir, "best_model.pt")) else 0),
            "param_count": (cfg or {}).get("num_params"),
            "config": cfg,
            "files": {
                f: os.path.exists(os.path.join(run_dir, f))
                for f in ("best_model.pt", "model_config.json", "training_history.json",
                          "training_curves.png", "test_metrics.json", "confusion_matrix.png",
                          "cpu_verification.json")
            },
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(run_dir))),
        })
    return runs


def data_state():
    meta = read_json(os.path.join(DATA_DIR, "meta.json"))
    return {
        "ready": bool(meta) and os.path.exists(os.path.join(DATA_DIR, "X_train.npy")),
        "dir": DATA_DIR,
        "meta": meta,
        "raw_csv": os.path.exists(RAW_CSV),
    }


def get_model(run_name):
    """按需加载并缓存一个训练产物的模型。"""
    run_dir = os.path.join(TRAIN_ROOT, run_name)
    cfg_path = os.path.join(run_dir, "model_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"训练记录不存在或缺少 model_config.json: {run_name}")
    key = run_dir + "|" + str(os.path.getmtime(cfg_path))
    if _MODEL_CACHE["key"] != key:
        _MODEL_CACHE["obj"] = load_model(run_dir, device="cpu")
        _MODEL_CACHE["key"] = key
    return _MODEL_CACHE["obj"]


def default_run_name():
    """优先用完整训练的主模型，其次任意一条记录。"""
    runs = list_runs()
    for r in runs:
        if r["name"] == "full" and r["files"].get("best_model.pt"):
            return "full"
    for r in runs:
        if r["mode"] == "full" and r["files"].get("best_model.pt"):
            return r["name"]
    for r in runs:
        if r["files"].get("best_model.pt"):
            return r["name"]
    return None


# ---------------------------------------------------------------- 训练任务
def start_training(payload):
    mode = payload.get("mode", "smoke")
    model = payload.get("model", "bilstm_attn")
    if model not in MODEL_CHOICES:
        model = "bilstm_attn"
    epochs = int(payload.get("epochs") or (1 if mode == "smoke" else 8))
    batch_size = int(payload.get("batch_size") or 128)
    lr = float(payload.get("learning_rate") or 1e-3)
    device = payload.get("device", "auto")

    run_name = payload.get("run_name") or ("smoke" if mode == "smoke" else "full")
    out_dir = os.path.join(TRAIN_ROOT, run_name)

    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "status": "running",
        "run_name": run_name,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "progress": None,
        "logs": [f"启动：mode={mode} model={MODEL_TITLES.get(model, model)} epochs={epochs} "
                 f"batch={batch_size} lr={lr} device={device}"],
        "summary": None,
        "error": None,
    }
    with _lock:
        _JOBS[job_id] = job

    config = {"model": model, "mode": mode, "epochs": epochs, "batch_size": batch_size,
              "lr": lr, "device": device}

    def worker():
        try:
            def on_progress(p):
                job["progress"] = p
                job["logs"].append(
                    f"Epoch {p['epoch']:02d}/{p['total_epochs']} train_loss={p['train_loss']:.4f} "
                    f"val_acc={p['val_acc']:.4f} val_macroF1={p['val_macro_f1']:.4f} "
                    f"best_epoch={p['best_epoch']}"
                )
            summary = run_training(DATA_DIR, out_dir, config, on_progress=on_progress)
            job["summary"] = summary
            job["status"] = "done"
            job["logs"].append(f"完成：test_acc={summary['test_accuracy']:.4f} "
                               f"test_macroF1={summary['test_macro_f1']:.4f}")
        except Exception as exc:
            job["status"] = "failed"
            job["error"] = repr(exc)
            job["logs"].append("失败：" + repr(exc))

    threading.Thread(target=worker, daemon=True).start()
    return job_id


# ---------------------------------------------------------------- HTTP 处理
class Handler(SimpleHTTPRequestHandler):
    server_version = "SentimentDemo/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    # ---- 基础 ----
    def log_message(self, fmt, *args):  # 精简日志
        sys.stderr.write("[demo] " + fmt % args + "\n")

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            return {}

    def _serve_file(self, path):
        if not os.path.exists(path) or not os.path.isfile(path):
            self._send_json({"error": "文件不存在"}, 404)
            return
        ext = os.path.splitext(path)[1].lower()
        ctype = {".png": "image/png", ".json": "application/json", ".css": "text/css",
                 ".js": "application/javascript", ".html": "text/html", ".svg": "image/svg+xml",
                 ".pt": "application/octet-stream", ".md": "text/plain"}.get(ext, "application/octet-stream")
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if "text" in ctype or "json" in ctype else ""))
        self.send_header("Content-Length", str(len(body)))
        if ext == ".pt":
            self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(path)}"')
        self.end_headers()
        self.wfile.write(body)

    # ---- 路由 ----
    def do_GET(self):
        path = self.path.split("?")[0]
        query = {}
        if "?" in self.path:
            for part in self.path.split("?", 1)[1].split("&"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    query[k] = v

        if path == "/api/state":
            self._send_json({
                "data": data_state(),
                "runs": list_runs(),
                "default_run": default_run_name(),
                "models": [{"key": k, "title": v} for k, v in MODEL_TITLES.items()],
            })
            return
        if path == "/api/runs":
            self._send_json({"runs": list_runs(), "default_run": default_run_name()})
            return
        if path == "/api/train/log":
            job = _JOBS.get(query.get("id", ""))
            if not job:
                self._send_json({"error": "任务不存在"}, 404)
                return
            self._send_json(job)
            return
        if path.startswith("/artifact/"):
            rest = path[len("/artifact/"):]
            if "/" not in rest:
                self._send_json({"error": "路径格式应为 /artifact/<run>/<file>"}, 400)
                return
            run_name, filename = rest.split("/", 1)
            if ".." in run_name or ".." in filename:
                self._send_json({"error": "非法路径"}, 400)
                return
            self._serve_file(os.path.join(TRAIN_ROOT, run_name, filename))
            return
        if path.startswith("/assets/preprocessing/"):
            filename = path[len("/assets/preprocessing/"):]
            if ".." in filename:
                self._send_json({"error": "非法路径"}, 400)
                return
            self._serve_file(os.path.join(BASE_DIR, "outputs", "preprocessing", filename))
            return

        # 静态文件
        if path in ("/", ""):
            self._serve_file(os.path.join(WEB_DIR, "index.html"))
            return
        self._serve_file(os.path.join(WEB_DIR, path.lstrip("/")))

    def do_POST(self):
        path = self.path.split("?")[0]
        payload = self._read_json()

        if path == "/api/prepare":
            try:
                meta = prepare_dataset(RAW_CSV, DATA_DIR, STOPWORDS, verbose=False)
                self._send_json({"ok": True, "meta": meta})
            except Exception as exc:
                self._send_json({"ok": False, "error": repr(exc)}, 500)
            return

        if path == "/api/train":
            if not data_state()["ready"]:
                self._send_json({"ok": False, "error": "数据尚未准备，请先在「数据准备」点击准备本地数据"}, 400)
                return
            job_id = start_training(payload)
            self._send_json({"ok": True, "job_id": job_id})
            return

        if path == "/api/predict":
            text = (payload.get("text") or "").strip()
            run_name = payload.get("run") or default_run_name()
            if not text:
                self._send_json({"ok": False, "reason": "请输入一条评论"}, 400)
                return
            if not run_name:
                self._send_json({"ok": False, "reason": "没有可用的训练产物，请先训练模型"}, 400)
                return
            try:
                model, word2idx, cfg = get_model(run_name)
                top_k = int(payload.get("top_k") or 3)
                result = predict_text(text, model, word2idx, cfg, top_k=top_k)
                result["run"] = run_name
                self._send_json(result)
            except Exception as exc:
                self._send_json({"ok": False, "reason": repr(exc)}, 500)
            return

        self._send_json({"error": "未知接口"}, 404)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="电商评论情感分析本地演示")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = parser.parse_args()

    if not data_state()["ready"]:
        print("提示：尚未找到特征缓存，可在网页「数据准备」点击准备，或运行 python train_sentiment.py --prepare")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print("=" * 60)
    print("电商评论情感分析演示已启动：", url)
    print("按 Ctrl+C 停止服务")
    print("=" * 60)
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()

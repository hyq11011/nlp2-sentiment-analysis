"""逐单元执行 notebooks/*.ipynb 里的代码，确认它们真的能跑。

Notebook 是交付物的一部分，最常见的翻车方式是「单元顺序依赖」「路径写死」，
静态看代码发现不了，所以这里按顺序真的执行一遍。含 `# CHECK: skip` 标记的单元
会跳过（例如 Colab 里的 pip 安装、需要上传压缩包的单元）。

用法：
    python tools/check_notebooks.py                 # 全部 notebook
    python tools/check_notebooks.py notebooks/x.ipynb --verbose
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_MARK = "# CHECK: skip"


def _install_stubs() -> None:
    """装上 IPython 的最小替身，让 notebook 里的 display/Image 不报错。"""
    ipy = types.ModuleType("IPython")
    disp = types.ModuleType("IPython.display")

    class _Image:
        def __init__(self, filename=None, *a, **k):
            self.filename = filename

        def __repr__(self):
            return f"<Image {self.filename}>"

    calls: list[str] = []

    def display(obj=None, *a, **k):
        text = getattr(obj, "filename", None) or str(obj)
        calls.append(str(text))
        print(f"[display] {text}")

    disp.Image = _Image
    disp.display = display
    disp.calls = calls
    ipy.display = disp
    sys.modules.setdefault("IPython", ipy)
    sys.modules.setdefault("IPython.display", disp)

    def get_ipython():
        class _Sh:
            @staticmethod
            def system(cmd):
                print(f"[shell] {cmd}")

        return _Sh()

    # matplotlib 会 import IPython 并访问 get_ipython / version_info，
    # 替身模块缺这两个属性就会在画图时抛 AttributeError。
    ipy.get_ipython = get_ipython
    ipy.version_info = ("8", "0", "0", "final", 0)

    import builtins

    builtins.get_ipython = get_ipython
    builtins.display = display

    import matplotlib

    matplotlib.use("Agg")


def run_notebook(path: Path, verbose: bool) -> tuple[bool, list[str]]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__main__", "__file__": str(path)}
    problems: list[str] = []
    executed = skipped = 0

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if not src.strip():
            continue
        if SKIP_MARK in src:
            skipped += 1
            print(f"  - cell {idx}: 跳过（标记）")
            continue
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(src, f"{path.name}:cell{idx}", "exec"), ns)  # noqa: S102
        except Exception:
            problems.append(f"cell {idx} 失败：\n{traceback.format_exc(limit=3)}\n--- 输出 ---\n{buf.getvalue()[-1500:]}")
            print(f"  x cell {idx}: FAIL")
            continue
        executed += 1
        out = buf.getvalue().strip().splitlines()
        tail = out[-1][:100] if out else "(无输出)"
        print(f"  ok cell {idx}: {tail}")
        if verbose and out:
            for line in out[-6:]:
                print("      |", line[:160])

    print(f"  执行 {executed} 个单元，跳过 {skipped} 个")
    return (not problems), problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", help="默认 notebooks/ 下全部 ipynb")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    _install_stubs()
    paths = [Path(t) for t in args.targets] if args.targets else sorted((ROOT / "notebooks").glob("*.ipynb"))
    if not paths:
        print("没有找到 notebook")
        return 1

    failed = 0
    for path in paths:
        print(f"\n=== {path.name} ===")
        ok, problems = run_notebook(path, args.verbose)
        if not ok:
            failed += 1
            for p in problems:
                print("  " + p.replace("\n", "\n  "))
    print(f"\n结果：{len(paths) - failed}/{len(paths)} 个 notebook 全部单元通过")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

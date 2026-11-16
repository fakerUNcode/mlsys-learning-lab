#!/usr/bin/env python3
"""交互复习室的本机入口：start/status/stop 管理仅监听回环地址的静态服务。

职责：绕开托管域名的访问链路，提供同一 dist 内容；不改变线上受众或教材。
Python 标准库即可运行。运行目录/日志/PID 都在忽略的 .sites-runtime 内。
start 启动独立进程以便关闭命令窗口后仍能复习；stop 先核对健康标识再结束。
服务使用线程处理静态读取，不提供上传和写接口，不访问模型或 GPU。
"""
from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
import uuid

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".sites-runtime"
STATE = RUNTIME / "local-server.json"
HOST, PORT = "127.0.0.1", 4173
# 回环请求直接访问本机，避免系统代理把 localhost 请求转发到外部。
OPENER = build_opener(ProxyHandler({}))


def health() -> dict | None:
    """读取本机服务标识；网络不可达或别的程序占端口时返回 None，无副作用。"""
    try:
        with OPENER.open(f"http://{HOST}:{PORT}/__mlsys_health__", timeout=1) as response:
            value = json.load(response)
        return value if isinstance(value, dict) and value.get("app") == "mlsys-review" else None
    except (OSError, ValueError, URLError):
        return None


class Handler(SimpleHTTPRequestHandler):
    """只读静态文件；健康接口供启动/停止程序识别自己的进程，不用猜测 PID。"""
    def do_GET(self) -> None:
        if self.path == "/__mlsys_health__":
            body = json.dumps({"app": "mlsys-review", "pid": os.getpid(),
                               "instance": self.server.instance}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()


def main() -> int:
    """解析一个操作并返回退出码；同一目录不要并发启动/停止。状态不含凭据。"""
    parser = argparse.ArgumentParser(description="本机交互复习室")
    parser.add_argument("action", choices=["start", "status", "stop", "serve"])
    parser.add_argument("--instance", default="")
    args = parser.parse_args()
    if args.action == "serve":
        handler = partial(Handler, directory=str(ROOT / "dist"))
        with ThreadingHTTPServer((HOST, PORT), handler) as server:
            server.instance = args.instance
            server.serve_forever()
        return 0

    current = health()
    if args.action == "status":
        print(json.dumps({"running": bool(current), "url": f"http://localhost:{PORT}",
                          "server": current}, ensure_ascii=False))
        return 0 if current else 1
    if args.action == "stop":
        try:
            recorded = json.loads(STATE.read_text()) if STATE.exists() else {}
        except (OSError, ValueError):
            recorded = {}
        if current and current.get("instance") == recorded.get("instance") and current.get("pid") == recorded.get("pid"):
            os.kill(current["pid"], signal.SIGTERM)
            STATE.unlink(missing_ok=True)
            print("已停止本机复习室；原文和本地浏览器记录保留。")
            return 0
        print("没有匹配的本机复习室进程；不会结束其他占用端口的程序。")
        return 1

    if current:
        print(f"本机复习室已在运行：http://localhost:{PORT}")
        return 0
    if not (ROOT / "dist/index.html").is_file():
        print("缺少 dist/index.html，请先在 website 运行 npm run build。", file=sys.stderr)
        return 1
    RUNTIME.mkdir(exist_ok=True)
    instance = uuid.uuid4().hex
    # 日志句柄由父进程关闭后，子进程仍拥有自己的继承描述符；进程退出才释放。
    with (RUNTIME / "local-server.log").open("ab") as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                    "serve", "--instance", instance],
                                   cwd=ROOT, stdout=log, stderr=log,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(40):
        value = health()
        if value and value.get("instance") == instance:
            STATE.write_text(json.dumps(value))
            print(f"本机复习室已启动：http://localhost:{PORT}")
            return 0
        if process.poll() is not None:
            break
        time.sleep(.1)
    if process.poll() is None:
        process.terminate()  # 只结束本次 Popen 创建、但未通过健康检查的子进程。
    print("启动未成功；查看 .sites-runtime/local-server.log，可能有其他程序占用 4173。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

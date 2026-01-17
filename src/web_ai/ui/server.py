"""Simple HTTP server that exposes configuration, tasks, and results."""

from __future__ import annotations

import json
import threading
from urllib.parse import parse_qs, urlparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Any, Dict, List, Optional, Tuple

ARTIFACTS_DIR = Path("artifacts")
CONFIG_PATH = ARTIFACTS_DIR / "ui_config.json"


class UIState:
    def __init__(self) -> None:
        self.lock = threading.Condition()
        self.config = self._load_config()
        self.tasks: List[str] = []
        self.result: Dict[str, Any] = {}
        self.logs: List[str] = []
        self.steps: List[Dict[str, Any]] = []
        self.busy: bool = False
        self.current_task: Optional[str] = None
        self.cancel_requested: bool = False
        self.paused: bool = False
        self.pause_reason: Optional[str] = None
        self.permission_notice: Optional[str] = None
        self.assistant_request: Optional[str] = None
        self.assistant_response: Optional[str] = None
        self._max_logs = 500

    def _load_config(self) -> Dict[str, Any]:
        if CONFIG_PATH.exists():
            try:
                return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save_config(self) -> None:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(self.config), encoding="utf-8")

    def update_config(self, data: Dict[str, Any]) -> None:
        with self.lock:
            self.config.update(data)
            self.save_config()

    def add_task(self, prompt: str) -> None:
        with self.lock:
            self.tasks.append(prompt)
            self.lock.notify_all()

    def wait_for_task(self, timeout: Optional[float] = None) -> Optional[str]:
        with self.lock:
            if not self.tasks:
                self.lock.wait(timeout)
            if not self.tasks:
                return None
            return self.tasks.pop(0)

    def set_busy(self, task: Optional[str]) -> None:
        with self.lock:
            self.busy = task is not None
            self.current_task = task
            if task is None:
                self.cancel_requested = False
                self.paused = False
                self.pause_reason = None
                self.permission_notice = None
                self.assistant_request = None
                self.assistant_response = None
                self.steps = []

    def request_cancel(self) -> None:
        with self.lock:
            self.cancel_requested = True

    def should_cancel(self) -> bool:
        with self.lock:
            return self.cancel_requested

    def request_pause(self, reason: str) -> None:
        with self.lock:
            self.paused = True
            self.pause_reason = reason
            self.lock.notify_all()

    def request_resume(self) -> None:
        with self.lock:
            self.paused = False
            self.pause_reason = None
            self.lock.notify_all()

    def wait_for_resume(self, timeout: Optional[float] = None) -> bool:
        with self.lock:
            if not self.paused:
                return True
            self.lock.wait(timeout)
            return not self.paused

    def set_result(self, payload: Dict[str, Any]) -> None:
        with self.lock:
            self.result = payload

    def get_result(self) -> Dict[str, Any]:
        with self.lock:
            payload = dict(self.result)
            payload.update(
                {
                    "busy": self.busy,
                    "queue_len": len(self.tasks),
                    "current_task": self.current_task,
                    "paused": self.paused,
                    "pause_reason": self.pause_reason,
                    "permission_notice": self.permission_notice,
                    "assistant_request": self.assistant_request,
                }
            )
            return payload

    def set_permission_notice(self, origin: str) -> None:
        with self.lock:
            self.permission_notice = origin

    def append_log(self, line: str) -> None:
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > self._max_logs:
                self.logs = self.logs[-self._max_logs :]

    def get_logs(self, since: int = 0) -> Dict[str, Any]:
        with self.lock:
            since = max(0, int(since))
            lines = self.logs[since:]
            return {"lines": lines, "next": len(self.logs)}

    def append_step(self, payload: Dict[str, Any]) -> None:
        with self.lock:
            self.steps.append(payload)

    def get_steps(self, since: int = 0) -> Dict[str, Any]:
        with self.lock:
            since = max(0, int(since))
            items = self.steps[since:]
            return {"items": items, "next": len(self.steps)}

    def set_assistant_request(self, question: str) -> None:
        with self.lock:
            self.assistant_request = question
            self.assistant_response = None

    def set_assistant_response(self, response: str) -> None:
        with self.lock:
            self.assistant_response = response
            self.assistant_request = None
            self.paused = False
            self.pause_reason = None
            self.lock.notify_all()

    def wait_for_assistant_response(self, timeout: Optional[float] = None) -> Optional[str]:
        with self.lock:
            if self.assistant_response:
                return self.assistant_response
            self.lock.wait(timeout)
            return self.assistant_response


class SettingsHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory: Path, state: UIState, **kwargs):
        self.state = state
        super().__init__(*args, directory=str(directory), **kwargs)

    def do_GET(self) -> None:
        if self.path.startswith("/logs"):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query or "")
            since_raw = qs.get("since", ["0"])[0]
            try:
                since = int(since_raw)
            except Exception:
                since = 0
            self._send_json(self.state.get_logs(since=since))
            return
        if self.path.startswith("/steps"):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query or "")
            since_raw = qs.get("since", ["0"])[0]
            try:
                since = int(since_raw)
            except Exception:
                since = 0
            self._send_json(self.state.get_steps(since=since))
            return
        if self.path.startswith("/assistant"):
            self._send_json({"question": self.state.assistant_request})
            return
        if self.path.startswith("/config"):
            self._send_json(self.state.config)
            return
        if self.path.startswith("/result"):
            self._send_json(self.state.get_result())
            return
        if self.path.startswith("/artifacts/"):
            self._serve_artifact()
            return
        super().do_GET()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8") if length else ""
        data = json.loads(body) if body else {}
        if self.path.startswith("/config"):
            self.state.update_config(data)
            self._send_json({"status": "saved"})
            return
        if self.path.startswith("/task"):
            prompt = data.get("prompt")
            if prompt:
                self.state.add_task(prompt.strip())
                self._send_json({"status": "queued", "queue_len": len(self.state.tasks)})
                return
            self._send_json({"error": "no prompt"}, code=400)
            return
        if self.path.startswith("/cancel"):
            self.state.request_cancel()
            self._send_json({"status": "cancel_requested"})
            return
        if self.path.startswith("/resume"):
            self.state.request_resume()
            self._send_json({"status": "resumed"})
            return
        if self.path.startswith("/assistant/respond"):
            response = data.get("response")
            if response:
                self.state.set_assistant_response(response.strip())
                self._send_json({"status": "received"})
                return
            self._send_json({"error": "no response"}, code=400)
            return
        super().do_POST()

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def _serve_artifact(self) -> None:
        parsed = urlparse(self.path)
        rel = parsed.path.removeprefix("/").replace("/", "\\")
        if not rel.lower().startswith("artifacts\\"):
            self.send_error(404, "File not found")
            return
        repo_root = Path(__file__).resolve().parents[3]
        target = repo_root / rel
        if not target.exists() or not target.is_file():
            self.send_error(404, "File not found")
            return
        self.send_response(200)
        if target.suffix.lower() == ".png":
            self.send_header("Content-Type", "image/png")
        else:
            self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        with target.open("rb") as f:
            self.wfile.write(f.read())


class UIHttpServer(ThreadingHTTPServer, ThreadingMixIn):
    allow_reuse_address = True


def start_ui_server(host: str = "127.0.0.1", port: int = 0) -> Tuple[UIHttpServer, UIState]:
    # src/web_ai/ui/server.py -> repo root is parents[3]
    assets_dir = Path(__file__).resolve().parents[3] / "assets"
    state = UIState()
    handler = lambda *args, directory=assets_dir, **kwargs: SettingsHandler(
        *args, directory=directory, state=state, **kwargs
    )
    server = UIHttpServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.state = state  # type: ignore[attr-defined]
    server.url = f"http://{host}:{server.server_address[1]}"
    return server, state

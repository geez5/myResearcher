"""Local web GUI for readerAGENT.py.

Usage:
    python readerGUI.py
"""

import atexit
from collections import deque
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pymupdf
from openai import OpenAI

import readerAGENT

DEFAULT_BASE_URL = "http://localhost:8080/v1"
FALLBACK_BASE_URL = "http://localhost:9931/v1"
DEFAULT_LLAMA_ARGS = [
    "-hf",
    "unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
    "-c",
    "32768",
    "--no-webui",
]
HTML_PATH = Path(__file__).with_name("readerGUI.html")


class AppState:
    """Thread-safe state for the loaded paper, analysis passes, and Q&A."""

    def __init__(self):
        self.lock = threading.Lock()
        self.base_url = DEFAULT_BASE_URL
        self.pdf_path: Path | None = None
        self.filename: str = ""
        self.paper_prompt: str = ""
        self.results: dict[str, str] = {}
        self.recent_qa: list[dict[str, str]] = []
        self.cancel_event = threading.Event()
        self.llama_proc: subprocess.Popen | None = None
        self.llama_logs: deque[str] = deque(maxlen=5)

    def set_paper(self, filename: str, text: str, pdf_path: Path | None):
        with self.lock:
            self.filename = filename
            self.pdf_path = pdf_path
            self.paper_prompt = f"PAPER TEXT:\n{text}\nEND OF PAPER\n\n"
            self.results = {}
            self.recent_qa = []

    def get_client(self) -> OpenAI:
        if self.base_url == DEFAULT_BASE_URL:
            return readerAGENT.client
        return OpenAI(base_url=self.base_url, api_key="not-needed")


STATE = AppState()


def find_llama_server() -> str | None:
    """Locate llama-server on PATH or in WinGet's package directory."""
    found = shutil.which("llama-server")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        pkg_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkg_root.exists():
            for exe in pkg_root.glob("ggml.llamacpp*/**/llama-server.exe"):
                return str(exe)
    return None


def _drain_llama_output(proc: subprocess.Popen):
    """Read llama-server stdout/stderr incrementally (handles \\r progress bars)."""
    if not proc.stdout:
        return
    buf: list[str] = []
    try:
        while True:
            ch = proc.stdout.read(1)
            if not ch:
                break
            if ch in ("\r", "\n"):
                line = "".join(buf).strip()
                buf.clear()
                if line:
                    STATE.llama_logs.append(line[:140])
            else:
                buf.append(ch)
    except Exception:
        pass


def detect_active_download() -> str | None:
    """Return a status string if Qwen3.5-9B-GGUF is actively downloading."""
    blobs = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--unsloth--Qwen3.5-9B-GGUF"
        / "blobs"
    )
    if not blobs.exists():
        return None
    now = time.time()
    total_bytes = 0
    active = False
    for p in blobs.glob("*.downloadInProgress"):
        try:
            st = p.stat()
            if now - st.st_mtime < 60:
                active = True
            total_bytes += st.st_size
        except OSError:
            continue
    if not active:
        return None
    return f"Downloading model ({total_bytes / (1024 ** 3):.2f} GB downloaded)..."


def is_llama_process_running() -> bool:
    """Check if llama-server.exe is already running on Windows."""
    if sys.platform != "win32":
        return False
    try:
        res = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/NH"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        return "llama-server.exe" in res.stdout
    except Exception:
        return False


def cleanup_llama_proc():
    """Terminate a GUI-launched llama-server subprocess on exit."""
    proc = STATE.llama_proc
    if proc and proc.poll() is None:
        proc.terminate()


atexit.register(cleanup_llama_proc)


def extract_pdf(source, is_bytes: bool = False) -> dict:
    """Extract page-annotated text from a PDF path or raw bytes."""
    open_kwargs = {"stream": source, "filetype": "pdf"} if is_bytes else {}
    target = [] if is_bytes else source
    with pymupdf.open(target, **open_kwargs) as doc:
        page_count = len(doc)
        text = "\n".join(
            f"[Page {n}]\n{page.get_text()}" for n, page in enumerate(doc, 1)
        )
    if len(text.strip()) < 1000:
        raise ValueError(
            "Almost no text found. Is this a scanned PDF? It needs OCR."
        )
    total_chars = len(text)
    truncated = total_chars > readerAGENT.MAX_CHARS
    if truncated:
        text = text[: readerAGENT.MAX_CHARS]
    return {
        "text": text,
        "pages": page_count,
        "total_chars": total_chars,
        "used_chars": len(text),
        "truncated": truncated,
    }


def check_llama_health(base_url: str) -> tuple[bool, list[str]]:
    """Query the local OpenAI-compatible server for readiness."""
    models_url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(models_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id", "local") for m in payload.get("data", [])]
            return True, models
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False, []


def format_report(results: dict[str, str]) -> str:
    """Format completed passes identically to readerAGENT.py."""
    return "\n\n".join(f"===== {k} =====\n\n{v}" for k, v in results.items())


def pick_pdf_dialog() -> str | None:
    """Open a native file picker for PDFs and return the chosen path."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        path = filedialog.askopenfilename(
            title="Select Research Paper (PDF)",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
        )
        return path or None
    finally:
        root.destroy()


def stream_completion(turns: list[dict], emit):
    """Stream chat completion chunks through emit(event_dict) and return text."""
    client = STATE.get_client()
    stream = client.chat.completions.create(
        model="local",
        messages=[{"role": "system", "content": readerAGENT.SYSTEM}] + turns,
        max_tokens=3000,
        temperature=0.2,
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    parts: list[str] = []
    finish = None
    for chunk in stream:
        if STATE.cancel_event.is_set():
            break
        if not chunk.choices:
            continue
        text = chunk.choices[0].delta.content or ""
        finish = chunk.choices[0].finish_reason or finish
        if text:
            parts.append(text)
            emit({"type": "delta", "text": text})
    return "".join(parts), finish


class RequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the UI and streaming inference APIs."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        # Keep terminal output quiet unless debugging.
        return

    def _send_json(self, data: dict, status: int = HTTPStatus.OK):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _start_sse(self):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _emit_sse(self, event: dict):
        line = f"data: {json.dumps(event)}\n\n".encode("utf-8")
        self.wfile.write(line)
        self.wfile.flush()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            html = HTML_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/health":
            online, models = check_llama_health(STATE.base_url)
            if not online and STATE.base_url == DEFAULT_BASE_URL:
                fb_online, fb_models = check_llama_health(FALLBACK_BASE_URL)
                if fb_online:
                    with STATE.lock:
                        STATE.base_url = FALLBACK_BASE_URL
                    online, models = fb_online, fb_models
            managed_running = bool(
                STATE.llama_proc and STATE.llama_proc.poll() is None
            )
            dl_status = None if online else detect_active_download()
            if dl_status and not managed_running:
                managed_running = is_llama_process_running()
            server_log = dl_status or (
                STATE.llama_logs[-1] if STATE.llama_logs else ""
            )
            self._send_json(
                {
                    "server_online": online,
                    "base_url": STATE.base_url,
                    "models": models,
                    "llama_bin": find_llama_server(),
                    "managed_running": managed_running,
                    "server_log": server_log,
                    "passes": [name for name, _ in readerAGENT.PASSES],
                    "max_chars": readerAGENT.MAX_CHARS,
                }
            )
            return

        if parsed.path == "/api/download-review":
            with STATE.lock:
                results = dict(STATE.results)
                stem = Path(STATE.filename).stem if STATE.filename else "paper"
            if not results:
                self._send_json(
                    {"error": "No analysis available yet."},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            report = format_report(results).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{stem}_review.txt"',
            )
            self.send_header("Content-Length", str(len(report)))
            self.end_headers()
            self.wfile.write(report)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/config":
            body = self._read_json()
            base_url = (body.get("base_url") or DEFAULT_BASE_URL).strip()
            with STATE.lock:
                STATE.base_url = base_url
            self._send_json({"base_url": STATE.base_url})
            return

        if parsed.path in {"/api/server/start", "/api/start-server"}:
            if (
                (STATE.llama_proc and STATE.llama_proc.poll() is None)
                or check_llama_health(STATE.base_url)[0]
                or detect_active_download()
            ):
                self._send_json({"started": True, "already_running": True})
                return
            exe = find_llama_server()
            if not exe:
                self._send_json(
                    {"error": "llama-server executable not found."},
                    HTTPStatus.NOT_FOUND,
                )
                return
            parsed_url = urllib.parse.urlparse(STATE.base_url)
            port = str(parsed_url.port or 8080)
            STATE.llama_logs.clear()
            STATE.llama_proc = subprocess.Popen(
                [exe, *DEFAULT_LLAMA_ARGS, "--port", port],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            threading.Thread(
                target=_drain_llama_output,
                args=(STATE.llama_proc,),
                daemon=True,
            ).start()
            self._send_json({"started": True, "pid": STATE.llama_proc.pid})
            return

        if parsed.path == "/api/server/stop":
            cleanup_llama_proc()
            STATE.llama_proc = None
            self._send_json({"stopped": True})
            return

        if parsed.path == "/api/pick-file":
            try:
                chosen = pick_pdf_dialog()
                if not chosen:
                    self._send_json({"cancelled": True})
                    return
                self._load_pdf_from_path(Path(chosen))
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/load-pdf":
            ctype = self.headers.get("Content-Type", "")
            try:
                if "application/pdf" in ctype or "application/octet-stream" in ctype:
                    length = int(self.headers.get("Content-Length", "0"))
                    data = self.rfile.read(length)
                    raw_name = self.headers.get("X-Filename", "paper.pdf")
                    filename = urllib.parse.unquote(raw_name)
                    info = extract_pdf(data, is_bytes=True)
                    STATE.set_paper(filename, info["text"], None)
                    self._send_json(self._paper_summary(filename, None, info))
                else:
                    body = self._read_json()
                    path = Path((body.get("path") or "").strip().strip('"'))
                    self._load_pdf_from_path(path)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/analyze":
            self._handle_analyze()
            return

        if parsed.path == "/api/analyze/stop":
            STATE.cancel_event.set()
            self._send_json({"stopping": True})
            return

        if parsed.path == "/api/ask":
            self._handle_ask()
            return

        if parsed.path == "/api/qa/reset":
            with STATE.lock:
                STATE.recent_qa = []
            self._send_json({"reset": True})
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def _load_pdf_from_path(self, path: Path):
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        info = extract_pdf(path, is_bytes=False)
        STATE.set_paper(path.name, info["text"], path)
        self._send_json(self._paper_summary(path.name, path, info))

    @staticmethod
    def _paper_summary(filename: str, path: Path | None, info: dict) -> dict:
        return {
            "filename": filename,
            "path": str(path) if path else None,
            "pages": info["pages"],
            "total_chars": info["total_chars"],
            "used_chars": info["used_chars"],
            "truncated": info["truncated"],
        }

    def _handle_analyze(self):
        with STATE.lock:
            paper = STATE.paper_prompt
            pdf_path = STATE.pdf_path
            STATE.results = {}
            STATE.recent_qa = []
            STATE.cancel_event.clear()

        if not paper:
            self._send_json(
                {"error": "Load a PDF before running analysis."},
                HTTPStatus.BAD_REQUEST,
            )
            return

        self._start_sse()
        results: dict[str, str] = {}
        try:
            for name, prompt in readerAGENT.PASSES:
                if STATE.cancel_event.is_set():
                    break
                self._emit_sse({"type": "pass_start", "name": name})
                earlier = "".join(
                    f"YOUR {k.upper()}:\n{v}\n\n" for k, v in results.items()
                )
                turns = [{"role": "user", "content": paper + earlier + prompt}]
                text, finish = stream_completion(
                    turns,
                    lambda ev, n=name: self._emit_sse({**ev, "name": n}),
                )
                results[name] = text
                with STATE.lock:
                    STATE.results[name] = text
                self._emit_sse(
                    {"type": "pass_end", "name": name, "finish": finish}
                )

            if STATE.cancel_event.is_set():
                self._emit_sse({"type": "cancelled"})
                return

            output_path = None
            if pdf_path is not None:
                out = pdf_path.with_name(pdf_path.stem + "_review.txt")
                out.write_text(format_report(results), encoding="utf-8")
                output_path = str(out)
            self._emit_sse({"type": "done", "output_path": output_path})
        except Exception as exc:
            self._emit_sse({"type": "error", "message": str(exc)})

    def _handle_ask(self):
        body = self._read_json()
        question = (body.get("question") or "").strip()
        if not question:
            self._send_json(
                {"error": "Question cannot be empty."}, HTTPStatus.BAD_REQUEST
            )
            return

        with STATE.lock:
            paper = STATE.paper_prompt
            results = dict(STATE.results)
            recent = list(STATE.recent_qa)
            STATE.cancel_event.clear()

        if not paper:
            self._send_json(
                {"error": "Load a PDF before asking questions."},
                HTTPStatus.BAD_REQUEST,
            )
            return

        context = paper
        if "Critical analysis" in results:
            context += "YOUR ANALYSIS:\n" + results["Critical analysis"] + "\n\n"
        if "Summary" in results:
            context += "YOUR SUMMARY:\n" + results["Summary"]

        base = [
            {"role": "user", "content": context},
            {"role": "assistant", "content": "Ready for questions."},
        ]
        turn = {"role": "user", "content": question}

        self._start_sse()
        try:
            answer, finish = stream_completion(
                base + recent + [turn], self._emit_sse
            )
            with STATE.lock:
                STATE.recent_qa = [
                    turn,
                    {"role": "assistant", "content": answer},
                ]
            self._emit_sse({"type": "done", "finish": finish})
        except Exception as exc:
            self._emit_sse({"type": "error", "message": str(exc)})


class QuietHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that ignores normal browser connection aborts."""

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def main():
    port = 8501
    try:
        server = QuietHTTPServer(("127.0.0.1", port), RequestHandler)
    except OSError:
        server = QuietHTTPServer(("127.0.0.1", 0), RequestHandler)
        port = server.server_address[1]

    url = f"http://127.0.0.1:{port}/"
    print(f"Research Reader GUI running at {url}")
    print("Press Ctrl+C to stop.")
    threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
        cleanup_llama_proc()


if __name__ == "__main__":
    main()

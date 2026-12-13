"""Dependency-free local API and dashboard. Binds localhost unless explicitly overridden."""
from __future__ import annotations

import json
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .core import DISTRIBUTIONS, PRESETS, ROOT, environment, execute, history, timestamp
from optimizer.search import (
    ALLOWED_SIZES,
    FAMILIES,
    POLICIES,
    evaluation_history,
    get_space,
    optimization_history,
    optimize,
)

WEB = ROOT / "web"
JOBS: dict[str, dict] = {}
JOB_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()
MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


class Handler(BaseHTTPRequestHandler):
    def respond(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            return self.respond(200, {"status": "ok", "timestamp": timestamp(), "environment": environment()})
        if path == "/api/results":
            return self.respond(200, {"runs": history()})
        if path == "/api/optimizations":
            return self.respond(200, {"runs": optimization_history()})
        if path == "/api/evaluations":
            return self.respond(200, {"runs": evaluation_history()})
        if path.startswith("/api/jobs/"):
            jobid = path.rsplit("/", 1)[-1]
            with JOB_LOCK:
                obj = JOBS.get(jobid)
            return self.respond(200, obj) if obj else self.respond(404, {"error": "Job not found"})
        if path == "/":
            path = "/index.html"
        filepath = (WEB / path.lstrip("/")).resolve()
        if WEB.resolve() not in filepath.parents or not filepath.is_file():
            return self.respond(404, {"error": "Not found"})
        content = filepath.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(filepath.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        if route not in ("/api/run", "/api/optimize"):
            return self.respond(404, {"error": "Not found"})
        try:
            origin = self.headers.get("Origin")
            if origin:
                parsed = urlparse(origin)
                if parsed.hostname not in ("localhost", "127.0.0.1"):
                    return self.respond(403, {"error": "Cross-origin benchmark requests are not allowed"})
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                return self.respond(415, {"error": "Content-Type must be application/json"})
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2048:
                return self.respond(413, {"error": "Invalid request size"})
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected object")
            preset = payload.get("preset", "quick")
            iterations = payload.get("iterations", 30)
            dist = payload.get("dist", "uniform" if route == "/api/optimize" else "deterministic")
            if preset not in PRESETS or type(iterations) is not int or not 1 <= iterations <= 300:
                raise ValueError("Invalid benchmark configuration")
            if dist not in DISTRIBUTIONS:
                raise ValueError("Invalid distribution")
            if route == "/api/optimize":
                size = payload.get("size", 512)
                family = payload.get("family", "regtile")
                policy = payload.get("policy", "surrogate")
                interleaved = payload.get("interleaved", 5)
                if family not in FAMILIES or policy not in POLICIES:
                    raise ValueError("Invalid family or policy")
                max_budget = len(get_space(family))
                budget = payload.get("budget", min(12, max_budget))
                seed = payload.get("seed", 42)
                if (
                    type(size) is not int
                    or size not in ALLOWED_SIZES
                    or type(budget) is not int
                    or not 1 <= budget <= max_budget
                    or type(seed) is not int
                    or not 0 <= seed <= 2**32 - 1
                    or type(interleaved) is not int
                    or not 0 <= interleaved <= 15
                ):
                    raise ValueError("Invalid optimization configuration")
        except (ValueError, UnicodeDecodeError):
            return self.respond(400, {"error": "Invalid JSON or configuration"})

        if not RUN_LOCK.acquire(blocking=False):
            return self.respond(409, {"error": "Benchmark already running"})
        jobid = uuid.uuid4().hex[:12]
        kind = "optimization" if route == "/api/optimize" else "benchmark"
        with JOB_LOCK:
            JOBS[jobid] = {
                "id": jobid,
                "status": "running",
                "started_at": timestamp(),
                "kind": kind,
                "progress": 0,
            }

        def worker() -> None:
            try:
                if route == "/api/optimize":
                    def progress(done: int, total: int, item: dict) -> None:
                        with JOB_LOCK:
                            JOBS[jobid].update(progress=done, total=total, last=item)

                    result = optimize(
                        size=size,
                        budget=budget,
                        seed=seed,
                        iterations=iterations,
                        family=family,
                        policy=policy,
                        dist=dist,
                        interleaved=interleaved,
                        progress=progress,
                    )
                else:
                    result = execute(preset, iterations, dist=dist)
                update = {
                    "id": jobid,
                    "status": "complete",
                    "kind": kind,
                    "result_id": result["id"],
                    "finished_at": timestamp(),
                }
            except Exception as e:
                update = {
                    "id": jobid,
                    "status": "error",
                    "error": str(e)[:500],
                    "finished_at": timestamp(),
                }
            finally:
                with JOB_LOCK:
                    JOBS[jobid] = update
                RUN_LOCK.release()

        threading.Thread(target=worker, daemon=True).start()
        return self.respond(202, {"id": jobid, "status": "running"})

    def log_message(self, fmt: str, *args) -> None:
        if not self.path.startswith("/api/jobs/"):
            super().log_message(fmt, *args)


def main() -> None:
    host = os.environ.get("KERNELFORGE_HOST", "127.0.0.1")
    port = int(os.environ.get("KERNELFORGE_PORT", "8765"))
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"KernelForge running at http://{host}:{port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()

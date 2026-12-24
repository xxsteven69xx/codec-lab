"""Loopback-only demo. The default worker uses Tower; --reference uses NumPy."""
import argparse
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

import tower
import av1_tile
from story_models import STORIES, limits
from templates import FILTERS

ROOT = tower.ROOT
WEB = ROOT/"web"
RESULTS = ROOT/"results"
ASSETS = {"/": WEB/"index.html", "/tokens.css": ROOT/"tokens.css",
          "/app.css": WEB/"app.css", "/app.js": WEB/"app.js"}
ASSETS.update({"/fonts/"+f.name: f for f in (WEB/"fonts").glob("*.woff2")})


def examples():
    with np.load(ROOT/"fixtures/sample-digits.npz", allow_pickle=False) as f:
        return [dict(index=int(i), label=int(y), pixels=x.ravel().tolist())
                 for i, y, x in zip(f["indices"], f["labels"], f["images"], strict=True)]


def library():
    path = ROOT/"models/stories.json"
    return json.loads(path.read_text()) if path.is_file() else dict(default=None, models={})


def evidence():
    """Serve recorded runs separately from current, on-demand inference."""
    out = {}
    for key in ("caps", "mnist-test", "robust-test", "filters", "hevc-direct", "lm-test-hardware",
                "lm-check", "benchmark", "overlap", "learned-test", "video-test", "video-verify",
                "video-train", "lesson", "novel-test", "novel-check", "novel-video-check",
                "full-step", "novel-quant", "tricodec-test", "hevc-arithmetic", "tile-check",
                "bench-learning", "tricodec-verify", "tricodec-train", "parallel-digits",
                "bench-folio", "novel-heldout", "folio-heldout", "folio-test"):
        path = RESULTS/(key+".jsonl")
        if path.is_file():
            out[key] = [json.loads(line) for line in path.read_text().splitlines() if line]
    # The full sampling record is linked separately. Keep long samples out
    # of the page's initial response and the per-request GPU control path.
    for key in ("conditional-2048-sampling-video", "folio-conditional-sampling-video"):
        path = RESULTS/(key+".jsonl")
        if path.is_file():
            out[key] = [r for r in map(json.loads, path.read_text().splitlines()) if r.get("summary")]
    return out


def validate(req):
    if type(req) is not dict:
        raise ValueError("Send one request object.")
    if "_stream" in req:
        raise ValueError("Use the streaming endpoint for incremental text.")
    seed = req.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Seed must be a nonnegative 31-bit integer.")
    if req.get("action") == "digit":
        pixels = req.get("pixels")
        if type(pixels) is not list or len(pixels) != 784 or not all(
                type(x) is int and 0 <= x <= 255 for x in pixels):
            raise ValueError("Send one 28 × 28 grayscale digit.")
        if type(req.get("drawing", False)) is not bool:
            raise ValueError("Invalid drawing flag.")
        if req.get("model") not in ("mnist", "robust", "video", "learned", "tricodec"):
            raise ValueError("Select a digit model.")
        if "taps" in req:
            if type(req["taps"]) is not list or any(type(t) is not int for t in req["taps"]):
                raise ValueError("The six AV1 filter taps must be integers.")
            av1_tile.validate(req["taps"])
        if type(req.get("noise")) is not int or not 0 <= req["noise"] <= 150:
            raise ValueError("Noise must be between 0 and 150 percent.")
    elif req.get("action") == "generate":
        mode = req.get("model", "text")
        if type(mode) is not str or mode != "text" and mode not in STORIES:
            raise ValueError("Unknown text model")
        memory = req.get("memory", False)
        if type(memory) is not bool or memory and mode == "text":
            raise ValueError("Memory is available on subword models only.")
        avoid = req.get("avoid_repeat", False)
        if type(avoid) is not bool or avoid and mode == "text":
            raise ValueError("Phrase controls require a subword model.")
        prompt_limit, limit = limits(mode, memory)
        t = req.get("temperature")
        if type(t) not in (int, float) or not math.isfinite(t) or not 0 <= t <= 1.5:
            raise ValueError("Temperature must be between 0 and 1.5.")
        if type(req.get("prompt")) is not str or not 1 <= len(req["prompt"]) <= prompt_limit:
            raise ValueError(f"Use a prompt of 1 to {prompt_limit} characters.")
        if type(req.get("length")) is not int or not 1 <= req["length"] <= limit:
            raise ValueError(f"Choose a length between 1 and {limit}.")
    elif req.get("action") == "train":
        if type(req.get("steps")) is not int or req["steps"] not in (1, 8, 32, 128):
            raise ValueError("Choose 1, 8, 32 or 128 training steps.")
    else:
        raise ValueError("Select a digit or text experiment.")
    return req


class Remote:
    """One serialized JSON stream over SSH; no server or exposed port on Tower."""
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = self.timer = None

    def stop(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.proc is not None:
            p, self.proc = self.proc, None
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(timeout=5)
            p.stdout.close()

    def close(self):
        with self.lock:
            self.stop()

    def __call__(self, req, emit=None):
        with self.lock:
            if self.timer:
                self.timer.cancel()
            if self.proc is None or self.proc.poll() is not None:
                self.stop()
                cmd = tower.container_command("python3", "-u", "worker.py", timeout=3600, interactive=True)
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                self.proc.stdin.write(json.dumps(dict(req, _stream=emit is not None)).encode()+b"\n")
                self.proc.stdin.flush()
                timeout = 300 if req.get("model", "").endswith("dense") else 90
                data = b""
                while True:
                    while b"\n" not in data:
                        if not select.select([self.proc.stdout], [], [], timeout)[0]:
                            raise TimeoutError(f"Tower did not answer within {timeout} seconds.")
                        buf = os.read(self.proc.stdout.fileno(), 65536)
                        if not buf:
                            raise RuntimeError("Tower worker stopped. Check GPU memory and the terminal, then retry.")
                        data += buf
                        if len(data) > 256*1024:
                            raise ValueError("Worker message too large")
                    line, data = data.split(b"\n", 1)
                    answer = json.loads(line)
                    if "error" in answer:
                        raise RuntimeError(answer["error"])
                    if emit is not None and answer.get("event") == "partial":
                        emit(answer)
                    else:
                        if data:
                            raise ValueError("Unexpected data after response")
                        break
            except Exception:
                self.stop()
                raise
            # Release video sessions and CUDA allocations between visits.
            self.timer = threading.Timer(180, self.close)
            self.timer.daemon = True
            self.timer.start()
            return answer


class Handler(BaseHTTPRequestHandler):
    def send(self, code, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; base-uri 'none'; "
                         "object-src 'none'; frame-ancestors 'self'; form-action 'none'; img-src 'self' data:")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def allowed(self):
        host = self.headers.get("Host")
        if host not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
            return False
        return self.headers.get("Origin") in (None, "http://"+host)

    def do_GET(self):
        if not self.allowed():
            return self.send(403, {"error": "Use the local demo URL."})
        key = urlsplit(self.path).path
        if key == "/info":
            models = library()
            return self.send(200, dict(backend=self.server.backend, examples=self.server.samples,
                                       filters=dict(**FILTERS, learned=json.loads(
                                           (ROOT/"models/learned.json").read_text())["taps"]),
                                       hevc=(ROOT/"models/tricodec.npz").is_file(),
                                       stories=models, story=self.server.backend == "nvenc" and "novel" in models["models"],
                                       folio=self.server.backend == "nvenc" and "folio" in models["models"],
                                       evidence=evidence()))
        if re.fullmatch(r"/results/[a-z0-9-]+\.jsonl", key):
            path = RESULTS/key[9:]
            if path.is_file() and not path.is_symlink():
                return self.send(200, path.read_bytes(), "text/plain; charset=utf-8")
        if key not in ASSETS:
            return self.send(404, {"error": "Unknown resource."})
        f = ASSETS[key]
        mime = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        return self.send(200, f.read_bytes(), mime)

    def do_POST(self):
        if not self.allowed() or self.path not in ("/infer", "/stream") or self.headers.get_content_type() != "application/json":
            return self.send(403, {"error": "Use the demo to run inference."})
        try:
            size = int(self.headers.get("Content-Length", -1))
            if not 1 <= size <= 65536:
                raise ValueError("Unexpected input size.")
            req = validate(json.loads(self.rfile.read(size)))
            if self.path == "/stream" and (req["action"] != "generate" or req.get("model", "text") == "text"):
                raise ValueError("Streaming requires a subword language model")
            if req["action"] == "generate" and req.get("model") in STORIES:
                name = STORIES[req["model"]][0]
                meta = library()["models"].get(name)
                if not meta or not (ROOT/"models"/(name+".npz")).is_file():
                    raise ValueError("This checkpoint is unavailable.")
                if req.get("memory") and not meta["memory"]:
                    raise ValueError("This checkpoint has no qualified memory.")
            if self.server.backend == "numpy" and (req["action"] == "train" or
                    req["action"] == "generate" and req.get("model", "text") != "text"):
                raise ValueError("This experiment requires the Tower GPU worker")
        except (ValueError, RecursionError) as exc:
            return self.send(400, {"error": str(exc)})
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            disconnected = False
            def emit(value):
                nonlocal disconnected
                if not disconnected:
                    try:
                        self.wfile.write(json.dumps(value, allow_nan=False).encode()+b"\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        # Drain the running request even when the browser closes.
                        disconnected = True
            try:
                emit(dict(event="complete", **self.server.worker(req, emit)))
            except Exception as exc:
                print(f"Inference error: {exc}", file=sys.stderr)
                emit(dict(event="error", error=str(exc)))
            return
        try:
            self.send(200, self.server.worker(req))
        except Exception as exc:
            print(f"Inference error: {exc}", file=sys.stderr)
            self.send(503, {"error": str(exc)})

    def log_message(self, fmt, *args):
        if int(args[1]) >= 400:
            super().log_message(fmt, *args)


def smoke(worker):
    data = examples()
    for i in (0, 1):
        s = data[i]
        out = worker(validate(dict(action="digit", pixels=s["pixels"], seed=8191, noise=0, model="robust")))
        pred = np.argmax(out["scores"], axis=1)
        if not np.all(pred == s["label"]):
            raise ArithmeticError("Unexpected clean digit prediction")
        print(json.dumps(dict(backend=out["backend"], sample=s["index"], label=s["label"],
                              predictions=pred.tolist(), ms=out["ms"], nvenc_dots=out["nvenc_dots"])))
    out = worker(validate(dict(action="generate", prompt="the old man opened the door, and ",
                               seed=1729, length=24, temperature=0)))
    print(json.dumps(out))
    if out["sample"] != "then the so street that ":
        raise ArithmeticError("The greedy sample changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7866)
    parser.add_argument("--staged", action="store_true", help="Skip building and staging this revision")
    parser.add_argument("--reference", action="store_true", help="Offline NumPy mode. Never connects to Tower.")
    parser.add_argument("--smoke", action="store_true", help="Run two digits and a text prompt, then exit")
    args = parser.parse_args()
    if args.reference:
        from reference import Offline
        worker, name = Offline(), "numpy"
    else:
        if not args.staged:
            import stage
            stage.stage()
        worker, name = Remote(), "nvenc"
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        if args.smoke:
            smoke(worker)
            return
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.worker, server.backend, server.samples = worker, name, examples()
            print(f"Codec Lab · {name} · http://127.0.0.1:{server.server_port}/   (Ctrl+C to stop)", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        worker.close()


if __name__ == "__main__":
    main()

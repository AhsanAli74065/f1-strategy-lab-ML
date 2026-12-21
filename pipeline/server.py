"""
server.py - serves the dashboard AND the refresh API with nothing but the Python standard library.

Run:  python pipeline/server.py          ->  http://localhost:8000
      (PORT=... changes the port; REFRESH_KEY=... requires a password for the Refresh button)

Endpoints
---------
GET  /                    the dashboard (public/)
GET  /data/...            the JSON files written by the pipeline (always fresh, never cached)
GET  /api/status          {state, message, done, total, last_result, ...}
GET  /api/ml/status       which of the four models are trained (and when)
POST /api/predict/<model> predict with a saved model: podium | stops | pit_soon | degradation (JSON body)
                          200 prediction, 404 model not trained, 422 invalid input, 503 scikit-learn missing
POST /api/refresh         start a refresh in the BACKGROUND (returns at once)
                          401 wrong/missing key, 409 already running, 429 cooldown

Why a background job? Downloading even one race takes a minute or more because OpenF1 limits
requests to roughly 27 a minute, far longer than a web request may last. The button starts the
job and the page polls /api/status to show progress.

Protection: only one refresh runs at a time, there is a cooldown between refreshes
(config.REFRESH_COOLDOWN_S) and each click loads at most config.MAX_PER_REFRESH races, so nobody
can use the button to hammer OpenF1. Set REFRESH_KEY to restrict it to people who know the key.
"""
import json
import os
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import config
import run

ML_NAMES = ("podium", "stops", "pit_soon", "degradation")
MAX_BODY = 20_000                                  # bytes: a prediction request is tiny
LOCK = threading.Lock()
STATE = {"state": "idle", "message": "", "done": 0, "total": 0, "started": None, "finished": None,
         "last_result": None, "error": None}


def snapshot():
    with LOCK:
        s = dict(STATE)
    s["requires_key"] = bool(os.environ.get("REFRESH_KEY"))
    s["cooldown_s"] = config.REFRESH_COOLDOWN_S
    s["server_time"] = time.time()
    return s


def _progress(message, done=None, total=None):
    with LOCK:
        STATE["message"] = message
        if done is not None:
            STATE["done"], STATE["total"] = done, total


def _job():
    try:
        result = run.refresh(progress=_progress, limit=config.MAX_PER_REFRESH)
        with LOCK:
            STATE.update(state="done", last_result=result, error=None, message="Finished")
    except Exception as exc:                                  # show the problem in the page
        with LOCK:
            STATE.update(state="error", error=str(exc), message="Refresh failed")
    finally:
        with LOCK:
            STATE["finished"] = time.time()


def start_refresh(key=None):
    """Returns (http_status, payload). Starts the background job when allowed."""
    need = os.environ.get("REFRESH_KEY")
    if need and key != need:
        return 401, {"error": "Refresh key required or wrong."}
    with LOCK:
        if STATE["state"] == "running":
            return 409, {"error": "A refresh is already running."}
        wait = (STATE["finished"] or 0) + config.REFRESH_COOLDOWN_S - time.time()
        if wait > 0:
            return 429, {"error": f"Please wait {int(wait)} s before refreshing again.", "retry_after": int(wait)}
        STATE.update(state="running", message="Starting…", done=0, total=0, started=time.time(),
                     error=None, last_result=None)
    threading.Thread(target=_job, daemon=True).start()
    return 202, {"started": True}


def ml_status():
    """Which models exist (read from their small metadata files; scikit-learn is not needed for this)."""
    out = {}
    for name in ML_NAMES:
        meta = config.MODELS_DIR / f"{name}.meta.json"
        out[name] = ({k: json.loads(meta.read_text()).get(k) for k in ("trained_at", "rows")} if meta.exists() else None)
    return {"models": out}


def predict_api(name, payload):
    """Returns (http_status, payload). scikit-learn is imported only here, so refreshing works without it."""
    try:
        import predict
    except ImportError as exc:
        return 503, {"error": f"scikit-learn is not installed on the server ({exc})."}
    try:
        return 200, predict.predict(name, payload)
    except predict.ModelMissing as exc:
        return 404, {"error": str(exc)}
    except predict.ValidationError as exc:
        details = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"].replace("Value error, ", "")}
                   for e in exc.errors()]
        return 422, {"error": "invalid input", "details": details}


class Handler(SimpleHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def translate_path(self, path):
        """/data/* is served from config.OUT_DIR (which can live on a persistent disk); the rest from public/."""
        p = unquote(urlparse(path).path)
        if p.startswith("/data/"):
            # drop '.', '..' and anything path-like so a request can never escape the data folder
            parts = [x for x in p[len("/data/"):].split("/") if x not in ("", ".", "..") and "\\" not in x and ":" not in x]
            return os.path.join(str(config.OUT_DIR), *parts)
        return super().translate_path(path)

    def end_headers(self):
        if urlparse(self.path).path.startswith("/data/"):
            self.send_header("Cache-Control", "no-cache")          # always revalidate: new data shows at once
        super().end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            return self._json(200, snapshot())
        if path == "/api/ml/status":
            return self._json(200, ml_status())
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path == "/api/refresh":
            code, payload = start_refresh(self.headers.get("X-Refresh-Key"))
            return self._json(code, payload)
        path = urlparse(self.path).path
        if path.startswith("/api/predict/"):
            name = path.rsplit("/", 1)[1]
            if name not in ML_NAMES:
                return self._json(404, {"error": f"unknown model '{name}'"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._json(413, {"error": "request too large"})
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError
            except ValueError:
                return self._json(400, {"error": "the body must be a JSON object"})
            code, body = predict_api(name, payload)
            return self._json(code, body)
        self._json(404, {"error": "not found"})

    def log_message(self, fmt, *args):                              # quieter console
        if "/api/" in (str(args[0]) if args else ""):
            super().log_message(fmt, *args)


def make_server(port=0, host="127.0.0.1"):
    return ThreadingHTTPServer((host, port), partial(Handler, directory=str(config.PUBLIC_DIR)))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"      # hosting platforms set PORT
    print(f"Serving on http://{'localhost' if host == '127.0.0.1' else host}:{port}")
    make_server(port, host).serve_forever()

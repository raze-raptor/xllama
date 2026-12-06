#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""xllama appliance gateway: the one door to the console from the LAN/WireGuard.

Runs on Citadel (Docker) or Bastion. Clients talk OpenAI/Ollama to this gateway
with GATEWAY_TOKEN; it forwards to the console's LAN API with the console's own
token (api-token.txt), falls back to a second OpenAI-compatible server (the
Vega56 box) for inference when the console is down, and runs the watchdog:
/health polls, and a bounded number of app relaunches through Device Portal.
It also serves the dashboard (static/index.html). Stdlib only.

Environment:
  GATEWAY_TOKEN        required, >= 16 chars; clients send Authorization: Bearer
  XBOX_API             console LAN API base, e.g. http://192.168.1.50:11434
  XBOX_API_TOKEN       contents of the console's LocalState\\api-token.txt
  FALLBACK_API         optional OpenAI-compatible base (llama-server on Vega56)
  FALLBACK_API_TOKEN   optional bearer for it
  XBOX_IP, XBOX_USER, XBOX_PASS   optional Device Portal, enables relaunch/logs
  LISTEN               host:port, default 0.0.0.0:8088
  MAX_INFLIGHT         concurrent inference requests forwarded, default 1
  MAX_QUEUE            waiting requests before 503, default 4
  POLL_S               health poll interval, default 15
  FAIL_THRESHOLD       consecutive failed polls before a relaunch, default 3
  MAX_RESTARTS_PER_HOUR  default 3
"""

import base64
import collections
import hmac
import http.client
import http.server
import json
import os
import re
import socketserver
import ssl
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))

# Inference routes that may go to the fallback. Everything else (pull, delete,
# preferences, catalogue, training) concerns the console and never falls back.
FALLBACK_ROUTES = {"/v1/chat/completions", "/v1/models", "/v1/embeddings"}
INFERENCE_ROUTES = {
    "/v1/chat/completions",
    "/v1/embeddings",
    "/v1/images/generations",
    "/v1/audio/transcriptions",
    "/v1/rerank",
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
}
FORWARD_PREFIXES = ("/v1/", "/api/")
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade",
               "proxy-authorization", "proxy-authenticate", "host", "authorization",
               "content-length"}


class Config:
    def __init__(self, env):
        self.token = env.get("GATEWAY_TOKEN", "")
        if len(self.token) < 16:
            raise SystemExit("GATEWAY_TOKEN must be set (16+ characters)")
        self.xbox_api = env.get("XBOX_API", "").rstrip("/")
        self.xbox_token = env.get("XBOX_API_TOKEN", "")
        self.fallback_api = env.get("FALLBACK_API", "").rstrip("/")
        self.fallback_token = env.get("FALLBACK_API_TOKEN", "")
        self.xbox_ip = env.get("XBOX_IP", "")
        self.xbox_user = env.get("XBOX_USER", "")
        self.xbox_pass = env.get("XBOX_PASS", "")
        self.wdp_port = int(env.get("WDP_PORT", "11443"))
        host, _, port = env.get("LISTEN", "0.0.0.0:8088").rpartition(":")
        self.listen = (host or "0.0.0.0", int(port))
        self.max_inflight = int(env.get("MAX_INFLIGHT", "1"))
        self.max_queue = int(env.get("MAX_QUEUE", "4"))
        self.poll_s = float(env.get("POLL_S", "15"))
        self.fail_threshold = int(env.get("FAIL_THRESHOLD", "3"))
        self.max_restarts = int(env.get("MAX_RESTARTS_PER_HOUR", "3"))
        self.timeout = float(env.get("UPSTREAM_TIMEOUT_S", "600"))


class State:
    """Everything the dashboard shows. One lock; it is a few small fields."""

    def __init__(self):
        self.lock = threading.Lock()
        self.xbox_up = None  # None until the first poll
        self.fails = 0
        self.health = {}
        self.samples = collections.deque(maxlen=720)  # (t, ok, latency_ms)
        self.events = collections.deque(maxlen=200)
        self.restarts = collections.deque()  # timestamps, for the hourly bound
        self.counters = collections.Counter()
        self.inflight = 0
        self.waiting = 0
        self.last_request = {}

    def event(self, text):
        with self.lock:
            self.events.append((time.time(), text))
        print(time.strftime("%H:%M:%S"), text, flush=True)


def _conn(base, timeout):
    u = urllib.parse.urlsplit(base)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    return cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout), u.path


def upstream_request(base, token, method, path, body=None, headers=None, timeout=10):
    conn, prefix = _conn(base, timeout)
    h = dict(headers or {})
    if token:
        h["Authorization"] = "Bearer " + token
    if body is not None:
        h["Content-Length"] = str(len(body))
    conn.request(method, prefix + path, body=body, headers=h)
    return conn, conn.getresponse()


class DevicePortal:
    """The few Device Portal calls the watchdog and dashboard need, as in
    scripts/deploy.sh: basic auth, the CSRF cookie, a self-signed certificate."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = bool(cfg.xbox_ip and cfg.xbox_user)
        # The portal's certificate is self-signed per console; the LAN/WireGuard
        # path is the trust boundary, as for deploy.sh's curl -k.
        self.ctx = ssl._create_unverified_context()

    def _call(self, method, path, body=b""):
        auth = base64.b64encode(f"{self.cfg.xbox_user}:{self.cfg.xbox_pass}".encode()).decode()
        conn = http.client.HTTPSConnection(self.cfg.xbox_ip, self.cfg.wdp_port, timeout=30,
                                           context=self.ctx)
        conn.request("GET", "/", headers={"Authorization": "Basic " + auth})
        r = conn.getresponse()
        r.read()
        cookie = r.getheader("Set-Cookie") or ""
        m = re.search(r"CSRF-Token=([^;\s]+)", cookie, re.I)
        h = {"Authorization": "Basic " + auth}
        if m:
            h["X-CSRF-Token"] = m.group(1)
            h["Cookie"] = "CSRF-Token=" + m.group(1)
        conn.request(method, path, body=body if method != "GET" else None, headers=h)
        r = conn.getresponse()
        return r.status, r.read()

    def pfn(self):
        status, body = self._call("GET", "/api/app/packagemanager/packages")
        if status != 200:
            return None
        for p in json.loads(body).get("InstalledPackages", []):
            if p.get("PackageFamilyName", "").startswith("GianlucaMazza.xllama_"):
                return p.get("PackageFullName")
        return None

    def relaunch(self):
        pfn = self.pfn()
        if not pfn:
            return False, "xllama package not found on the console"
        pkg64 = base64.b64encode(pfn.encode()).decode()
        self._call("DELETE", "/api/taskmanager/app?package=" + urllib.parse.quote(pkg64))
        family = re.sub(r"_[0-9][0-9.]*_[^_]*__", "_", pfn)
        aumid = base64.b64encode((family + "!xllama").encode()).decode()
        status, body = self._call("POST", "/api/taskmanager/app?appid=" + urllib.parse.quote(aumid))
        return status == 200, f"launch HTTP {status} {body[:200]!r}"

    def log_tail(self, max_bytes=64 * 1024):
        pfn = self.pfn()
        if not pfn:
            return "xllama package not found on the console"
        q = urllib.parse.urlencode({"knownfolderid": "LocalAppData", "packagefullname": pfn,
                                    "path": "\\LocalState", "filename": "xllama.log"})
        status, body = self._call("GET", "/api/filesystem/apps/file?" + q)
        if status != 200:
            return f"Device Portal answered HTTP {status}"
        return body[-max_bytes:].decode("utf-8", "replace")


def restart_allowed(restarts, now, max_per_hour):
    """Bounded recovery: drop stamps older than an hour, then compare."""
    while restarts and now - restarts[0] > 3600:
        restarts.popleft()
    return len(restarts) < max_per_hour


def watchdog(cfg, state, wdp, stop):
    while not stop.is_set():
        ok, latency, health = False, None, {}
        if cfg.xbox_api:
            t0 = time.monotonic()
            try:
                conn, r = upstream_request(cfg.xbox_api, cfg.xbox_token, "GET", "/health",
                                           timeout=10)
                data = r.read()
                conn.close()
                ok = r.status == 200
                latency = (time.monotonic() - t0) * 1000
                health = json.loads(data) if ok else {}
            except (OSError, ValueError, http.client.HTTPException):
                ok = False
        now = time.time()
        relaunch = False
        with state.lock:
            was = state.xbox_up
            state.xbox_up = ok
            state.fails = 0 if ok else state.fails + 1
            state.samples.append((now, ok, latency))
            if ok:
                state.health = health
            if (not ok and state.fails >= cfg.fail_threshold and wdp.enabled
                    and restart_allowed(state.restarts, now, cfg.max_restarts)):
                state.restarts.append(now)
                state.fails = 0
                relaunch = True
        if was is not ok:
            state.event("console API " + ("up" if ok else "DOWN"))
        if relaunch:
            try:
                done, detail = wdp.relaunch()
                state.event(f"watchdog relaunch: {'ok' if done else 'failed'} ({detail})")
            except (OSError, ValueError, http.client.HTTPException) as e:
                state.event(f"watchdog relaunch failed: {e}")
        stop.wait(cfg.poll_s)


def prometheus(state, cfg):
    with state.lock:
        lines = [
            f"xllama_gateway_console_up {1 if state.xbox_up else 0}",
            f"xllama_gateway_inflight {state.inflight}",
            f"xllama_gateway_waiting {state.waiting}",
            f"xllama_gateway_restarts_last_hour {len(state.restarts)}",
        ]
        if state.samples and state.samples[-1][2] is not None:
            lines.append(f"xllama_gateway_health_latency_ms {state.samples[-1][2]:.1f}")
        for k, v in sorted(state.counters.items()):
            lines.append(f'xllama_gateway_requests_total{{{k}}} {v}')
    return "\n".join(lines) + "\n"


class Gate:
    """Bounded queue in front of the console: MAX_INFLIGHT run, MAX_QUEUE wait,
    the rest get 503 at once rather than piling onto a 10 GB console."""

    def __init__(self, cfg, state):
        self.cfg, self.state = cfg, state
        self.cv = threading.Condition(state.lock)

    def enter(self, timeout):
        with self.cv:
            if self.state.inflight >= self.cfg.max_inflight and self.state.waiting >= self.cfg.max_queue:
                return False
            self.state.waiting += 1
            try:
                if not self.cv.wait_for(lambda: self.state.inflight < self.cfg.max_inflight, timeout):
                    return False
                self.state.inflight += 1
                return True
            finally:
                self.state.waiting -= 1

    def leave(self):
        with self.cv:
            self.state.inflight -= 1
            self.cv.notify()


def make_handler(cfg, state, gate, wdp):
    index = os.path.join(HERE, "static", "index.html")

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "xllama-gateway"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self):
            h = self.headers.get("Authorization", "")
            if h[:7].lower() != "bearer ":
                return False
            return hmac.compare_digest(h[7:].strip().encode(), cfg.token.encode())

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 64 * 1024 * 1024:
                raise ValueError("body too large")
            return self.rfile.read(n) if n else None

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_DELETE(self):
            self._dispatch("DELETE")

        def _dispatch(self, method):
            path = urllib.parse.urlsplit(self.path).path
            if method == "GET" and path in ("/", "/index.html"):
                with open(index, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if method == "GET" and path == "/healthz":
                return self._send(200, {"ok": True})
            if not self._authorised():
                with state.lock:
                    state.counters['result="unauthorised"'] += 1
                return self._send(401, {"error": {"message": "missing or invalid bearer token"}})
            try:
                body = self._body() if method != "GET" else None
            except ValueError as e:
                return self._send(413, {"error": {"message": str(e)}})
            if path == "/admin/status" and method == "GET":
                return self._send(200, status_json(cfg, state, wdp))
            if path == "/admin/restart" and method == "POST":
                return self._admin_restart()
            if path == "/admin/log" and method == "GET":
                if not wdp.enabled:
                    return self._send(409, {"error": {"message": "Device Portal not configured"}})
                try:
                    return self._send(200, wdp.log_tail(), "text/plain; charset=utf-8")
                except (OSError, ValueError, http.client.HTTPException) as e:
                    return self._send(502, {"error": {"message": str(e)}})
            if path == "/metrics" and method == "GET":
                return self._send(200, prometheus(state, cfg), "text/plain; version=0.0.4")
            if path.startswith(FORWARD_PREFIXES):
                return self._forward(method, path, body)
            return self._send(404, {"error": {"message": "no such route"}})

        def _admin_restart(self):
            if not wdp.enabled:
                return self._send(409, {"error": {"message": "Device Portal not configured"}})
            now = time.time()
            with state.lock:
                if not restart_allowed(state.restarts, now, cfg.max_restarts):
                    return self._send(429, {"error": {"message": "restart limit for this hour reached"}})
                state.restarts.append(now)
            try:
                done, detail = wdp.relaunch()
            except (OSError, ValueError, http.client.HTTPException) as e:
                done, detail = False, str(e)
            state.event(f"manual relaunch: {'ok' if done else 'failed'} ({detail})")
            return self._send(200 if done else 502, {"ok": done, "detail": detail})

        def _forward(self, method, path, body):
            with state.lock:
                xbox_up = state.xbox_up is not False
            targets = []
            if cfg.xbox_api and xbox_up:
                targets.append(("xbox", cfg.xbox_api, cfg.xbox_token))
            if cfg.fallback_api and path in FALLBACK_ROUTES:
                targets.append(("fallback", cfg.fallback_api, cfg.fallback_token))
            if cfg.xbox_api and not xbox_up and not targets:
                targets.append(("xbox", cfg.xbox_api, cfg.xbox_token))  # try anyway
            if not targets:
                return self._send(503, {"error": {"message": "no backend available"}})
            gated = path in INFERENCE_ROUTES
            if gated and not gate.enter(timeout=cfg.timeout):
                with state.lock:
                    state.counters['result="queue_full"'] += 1
                return self._send(503, {"error": {"message": "gateway queue full, retry later",
                                                  "type": "busy"}})
            try:
                self._try_targets(method, path, body, targets)
            finally:
                if gated:
                    gate.leave()

        def _try_targets(self, method, path, body, targets):
            query = urllib.parse.urlsplit(self.path).query
            full = path + ("?" + query if query else "")
            fwd = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS}
            fwd.pop("Origin", None)  # the gateway is the client the console sees
            t0 = time.monotonic()
            for i, (name, base, token) in enumerate(targets):
                try:
                    conn, r = upstream_request(base, token, method, full, body, fwd, cfg.timeout)
                except (OSError, http.client.HTTPException) as e:
                    state.event(f"{name} unreachable for {path}: {e}")
                    continue
                # A console 503 (busy, admission) falls back too, when there is one.
                if r.status == 503 and i + 1 < len(targets):
                    r.read()
                    conn.close()
                    continue
                self._relay(r, name)
                conn.close()
                with state.lock:
                    state.counters[f'backend="{name}",status="{r.status}"'] += 1
                    state.last_request = {"path": path, "backend": name, "status": r.status,
                                          "seconds": round(time.monotonic() - t0, 2),
                                          "at": time.time()}
                return
            with state.lock:
                state.counters['result="all_backends_failed"'] += 1
            self._send(502, {"error": {"message": "every backend failed"}})

        def _relay(self, r, name):
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in HOP_HEADERS:
                    self.send_header(k, v)
            self.send_header("X-Xllama-Backend", name)
            length = r.getheader("Content-Length")
            if length is not None:
                self.send_header("Content-Length", length)
                self.end_headers()
                self.wfile.write(r.read())
                return
            # Stream (SSE / NDJSON): re-chunk as it arrives so tokens are not held.
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")

    return Handler


def status_json(cfg, state, wdp):
    with state.lock:
        return {
            "console": {"api": cfg.xbox_api, "up": state.xbox_up, "consecutive_failures": state.fails,
                        "health": state.health},
            "fallback": cfg.fallback_api or None,
            "device_portal": wdp.enabled,
            "queue": {"inflight": state.inflight, "waiting": state.waiting,
                      "max_inflight": cfg.max_inflight, "max_queue": cfg.max_queue},
            "restarts_last_hour": len(state.restarts),
            "max_restarts_per_hour": cfg.max_restarts,
            "samples": list(state.samples)[-240:],
            "events": list(state.events)[-50:],
            "last_request": state.last_request,
            "counters": dict(state.counters),
        }


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def main():
    cfg = Config(os.environ)
    state = State()
    wdp = DevicePortal(cfg)
    stop = threading.Event()
    threading.Thread(target=watchdog, args=(cfg, state, wdp, stop), daemon=True).start()
    srv = Server(cfg.listen, make_handler(cfg, state, Gate(cfg, state), wdp))
    state.event(f"gateway listening on {cfg.listen[0]}:{cfg.listen[1]}; console {cfg.xbox_api or 'unset'}"
                f"; fallback {cfg.fallback_api or 'none'}; device portal {'on' if wdp.enabled else 'off'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())

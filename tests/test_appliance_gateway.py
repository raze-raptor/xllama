# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""appliance/gateway/gateway.py against fake console and fallback servers."""

import http.client
import http.server
import json
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "appliance" / "gateway"))
import gateway  # noqa: E402

TOKEN = "gateway-token-0123456789"
CONSOLE_TOKEN = "console-token-0123456789"


def fake(name, *, token=None, status=200, stream=False, delay=0.0):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _reply(self, code, body):
            body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if token and self.headers.get("Authorization") != "Bearer " + token:
                return self._reply(401, {"error": "token"})
            if self.path == "/health":
                return self._reply(200, {"ok": True, "model": name})
            self._reply(status, {"data": [{"id": name}]})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            if token and self.headers.get("Authorization") != "Bearer " + token:
                return self._reply(401, {"error": "token"})
            time.sleep(delay)
            if not stream or not req.get("stream"):
                return self._reply(status, {"backend": name, "choices": [
                    {"message": {"content": "hi from " + name}}]})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for piece in (b'data: {"x":1}\n\n', b"data: [DONE]\n\n"):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
            self.wfile.write(b"0\r\n\r\n")

    srv = gateway.Server(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class GatewayTest(unittest.TestCase):
    def start(self, **env):
        base = {"GATEWAY_TOKEN": TOKEN, "LISTEN": "127.0.0.1:0", "POLL_S": "0.05"}
        base.update(env)
        cfg = gateway.Config(base)
        state = gateway.State()
        wdp = gateway.DevicePortal(cfg)
        stop = threading.Event()
        threading.Thread(target=gateway.watchdog, args=(cfg, state, wdp, stop), daemon=True).start()
        srv = gateway.Server(cfg.listen, gateway.make_handler(cfg, state, gateway.Gate(cfg, state), wdp))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(stop.set)
        time.sleep(0.2)
        return srv.server_address[1], state

    def call(self, port, method, path, body=None, token=TOKEN):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        h = {"Content-Type": "application/json"}
        if token:
            h["Authorization"] = "Bearer " + token
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
        r = c.getresponse()
        return r.status, r.getheader("X-Xllama-Backend"), r.read()

    def test_refuses_a_short_gateway_token(self):
        with self.assertRaises(SystemExit):
            gateway.Config({"GATEWAY_TOKEN": "short"})

    def test_auth_required_except_page_and_healthz(self):
        port, _ = self.start()
        self.assertEqual(self.call(port, "GET", "/v1/models", token=None)[0], 401)
        self.assertEqual(self.call(port, "GET", "/v1/models", token="wrong-token-0123456789")[0], 401)
        self.assertEqual(self.call(port, "GET", "/healthz", token=None)[0], 200)
        self.assertEqual(self.call(port, "GET", "/", token=None)[0], 200)

    def test_forwards_with_the_console_token(self):
        srv, url = fake("xbox", token=CONSOLE_TOKEN)
        self.addCleanup(srv.shutdown)
        port, state = self.start(XBOX_API=url, XBOX_API_TOKEN=CONSOLE_TOKEN)
        code, backend, body = self.call(port, "POST", "/v1/chat/completions", {"messages": []})
        self.assertEqual((code, backend), (200, "xbox"))
        self.assertEqual(json.loads(body)["backend"], "xbox")
        self.assertTrue(state.xbox_up)

    def test_falls_back_when_the_console_is_down_but_not_for_admin_routes(self):
        fb, fb_url = fake("vega")
        self.addCleanup(fb.shutdown)
        port, state = self.start(XBOX_API="http://127.0.0.1:9", FALLBACK_API=fb_url)
        time.sleep(0.2)
        self.assertFalse(state.xbox_up)
        code, backend, _ = self.call(port, "POST", "/v1/chat/completions", {"messages": []})
        self.assertEqual((code, backend), (200, "fallback"))
        # Pull concerns the console only: never sent to the fallback.
        code, backend, _ = self.call(port, "POST", "/api/pull", {"name": "x"})
        self.assertEqual(code, 502)

    def test_console_busy_falls_back(self):
        x, x_url = fake("xbox", status=503)
        fb, fb_url = fake("vega")
        self.addCleanup(x.shutdown)
        self.addCleanup(fb.shutdown)
        port, _ = self.start(XBOX_API=x_url, FALLBACK_API=fb_url)
        self.assertEqual(self.call(port, "POST", "/v1/chat/completions", {})[1], "fallback")

    def test_streams_are_relayed(self):
        x, x_url = fake("xbox", stream=True)
        self.addCleanup(x.shutdown)
        port, _ = self.start(XBOX_API=x_url)
        code, _, body = self.call(port, "POST", "/v1/chat/completions", {"stream": True})
        self.assertEqual(code, 200)
        self.assertIn(b"data: [DONE]", body)

    def test_bounded_queue_answers_503(self):
        x, x_url = fake("xbox", delay=0.6)
        self.addCleanup(x.shutdown)
        port, state = self.start(XBOX_API=x_url, MAX_INFLIGHT="1", MAX_QUEUE="0")
        results = []
        t = threading.Thread(target=lambda: results.append(self.call(port, "POST", "/v1/chat/completions", {})))
        t.start()
        time.sleep(0.2)
        self.assertEqual(self.call(port, "POST", "/v1/chat/completions", {})[0], 503)
        t.join()
        self.assertEqual(results[0][0], 200)
        self.assertIn(b"xllama_gateway_console_up 1", self.call(port, "GET", "/metrics")[2])

    def test_restart_bound(self):
        from collections import deque
        now = 10_000.0
        stamps = deque([now - 4000, now - 100, now - 50])
        self.assertFalse(gateway.restart_allowed(stamps, now, 2))
        self.assertEqual(len(stamps), 2)  # the stamp older than an hour was dropped
        self.assertTrue(gateway.restart_allowed(stamps, now, 3))

    def test_admin_restart_needs_device_portal(self):
        port, _ = self.start()
        self.assertEqual(self.call(port, "POST", "/admin/restart", {})[0], 409)


if __name__ == "__main__":
    unittest.main()

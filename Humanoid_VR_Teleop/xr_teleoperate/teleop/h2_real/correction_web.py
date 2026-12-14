"""Loopback controls for a single-owner policy/PICO correction runner."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import threading
from urllib.parse import urlsplit

from act_web import get_token


def start_correction_web(gate, host="127.0.0.1", port=8093):
    token = get_token()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, code, value):
            data = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            return hmac.compare_digest(self.headers.get("X-Act-Token", ""), token)

        def do_GET(self):
            if not self.authorized():
                return self.respond(403, {"error": "invalid token"})
            if urlsplit(self.path).path != "/api/status":
                return self.respond(404, {"error": "not found"})
            self.respond(200, gate.status())

        def do_POST(self):
            if not self.authorized():
                return self.respond(403, {"error": "invalid token"})
            name = urlsplit(self.path).path.removeprefix("/api/")
            callbacks = {"prepare": gate.request_prepare, "start": gate.request_start,
                         "reset": gate.request_reset,
                         "intervene": lambda: gate.request_intervene("web button"),
                         "begin_human": gate.request_begin_human,
                         "activate_human": gate.request_activate_human,
                         "resume": gate.request_resume,
                         "hold": lambda: gate.latch("web button") or True,
                         "success": lambda: gate.request_label("success"),
                         "failure": lambda: gate.request_label("fail"),
                         "discard": lambda: gate.request_label("discard"),
                         "park": gate.request_park}
            if name not in callbacks:
                return self.respond(404, {"error": "not found"})
            if not callbacks[name]():
                return self.respond(409, {"error": "Command unavailable in the current correction phase"})
            self.respond(200, gate.status())

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

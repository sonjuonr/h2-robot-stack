"""Local web controls for the H2 policy runner. Reach through an SSH tunnel only."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, urlsplit


TOKEN_FILE = Path.home() / ".config/h2_act/web_token"


def get_token():
    TOKEN_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        token = TOKEN_FILE.read_text().strip()
        if not token:
            raise RuntimeError(f"empty ACT web token: {TOKEN_FILE}")
        return token
    token = secrets.token_urlsafe(32)
    with os.fdopen(fd, "w") as out:
        out.write(token + "\n")
    return token


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H2 Policy Controls</title>
<style>
  :root { font-family: system-ui, sans-serif; color-scheme: dark; }
  body { margin: 0; background: #111827; color: #f3f4f6; }
  main { max-width: 560px; margin: auto; padding: 28px 18px 40px; }
  h1 { font-size: 1.6rem; margin: 0 0 20px; }
  #state { padding: 16px; border: 1px solid #4b5563; border-radius: 12px; margin-bottom: 18px;
           font-size: 1.3rem; font-weight: 700; background: #1f2937; }
  #detail { font-size: .9rem; font-weight: 400; color: #d1d5db; margin-top: 6px; }
  button { display: block; width: 100%; min-height: 70px; margin: 12px 0; border: 0; border-radius: 12px;
           font-size: 1.22rem; font-weight: 700; color: white; cursor: pointer; touch-action: manipulation; }
  button:disabled { opacity: .38; cursor: default; }
  #prepare { background: #2563eb; } #start { background: #16803d; }
  #hold { background: #dc2626; } #park { background: #475569; }
  #message { min-height: 1.5em; color: #facc15; }
  p { line-height: 1.5; color: #d1d5db; }
</style>
<main>
  <h1>H2 Policy Controls</h1>
  <div id="state">Connecting…<div id="detail"></div></div>
  <button id="prepare" disabled>Move arms slowly to A pose (p)</button>
  <button id="start" disabled>Start policy and record (r)</button>
  <button id="hold" disabled>HOLD arms and hands (Space / s)</button>
  <button id="park" disabled>Park arms and release control (x)</button>
  <div id="message" role="status"></div>
  <p>HOLD is latched and does not resume automatically. Park and reconnect to return to A pose. An on-site operator must keep the physical E-stop ready.</p>
</main>
<script>
const token = new URLSearchParams(location.search).get('t') || '';
const labels = {waiting_fsm:'Waiting for standing mode', initializing:'Initializing',
                waiting_prepare:'Arms at sides · Ready to prepare',
                preparing:'Moving to A pose', ready:'A pose ready',
                running:'Policy running', hold:'HOLD · Holding position', parking:'Parking arms'};
const state = document.getElementById('state');
const detail = document.getElementById('detail');
const message = document.getElementById('message');
const buttons = ['prepare','start','hold','park'].map(id => document.getElementById(id));
let last = null;
async function request(path, method='GET') {
  const response = await fetch(path, {method, headers:{'X-Act-Token':token}, cache:'no-store'});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}
async function poll() {
  try {
    last = await request('/api/status');
    state.firstChild.textContent = labels[last.phase] || last.phase;
    detail.textContent = `${(last.model||'act').toUpperCase()} · `+(last.hold_reason ? `Reason: ${last.hold_reason}` :
                         (last.record_dir ? 'Trial recording enabled' : 'Connected'));
    buttons[0].disabled = last.phase !== 'waiting_prepare';
    buttons[1].disabled = last.phase !== 'ready';
    buttons[2].disabled = !['initializing','waiting_prepare','preparing','ready','running'].includes(last.phase);
    buttons[3].disabled = last.phase !== 'hold';
  } catch (error) {
    state.firstChild.textContent = 'Control page disconnected';
    detail.textContent = 'Check the robot on-site; use the physical E-stop if needed.';
    buttons.forEach(b => b.disabled = true);
  }
}
async function act(name) {
  message.textContent = '';
  if (name === 'park' && !confirm('Arms will move slowly to the side pose and release arm control. Continue?')) return;
  try {
    await request(`/api/${name}`, 'POST');
    if (name === 'park') message.textContent = 'Park requested; watch both arms on-site until they stop.';
    await poll();
  } catch (error) { message.textContent = `Action failed: ${error.message}`; }
}
buttons.forEach(b => b.addEventListener('click', () => act(b.id)));
poll(); setInterval(poll, 500);
</script>
</html>"""


def start_web(gate, host="127.0.0.1", port=8091):
    token = get_token()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # the token may appear in the page URL

        def reply(self, code, body, content_type="application/json; charset=utf-8"):
            data = json.dumps(body).encode() if isinstance(body, dict) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def authorized(self, page=False):
            given = (parse_qs(urlsplit(self.path).query).get("t", [""])[0]
                     if page else self.headers.get("X-Act-Token", ""))
            return hmac.compare_digest(given, token)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                if not self.authorized(page=True):
                    return self.reply(403, {"error": "invalid token"})
                return self.reply(200, PAGE, "text/html; charset=utf-8")
            if path == "/api/status":
                if not self.authorized():
                    return self.reply(403, {"error": "invalid token"})
                return self.reply(200, gate.status())
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            if not self.authorized():
                return self.reply(403, {"error": "invalid token"})
            path = urlsplit(self.path).path
            if path == "/api/prepare":
                if not gate.request_prepare():
                    return self.reply(409, {"error": "Cannot move to A pose in the current state"})
            elif path == "/api/start":
                if not gate.request_start():
                    return self.reply(409, {"error": "A pose is not ready or HOLD is latched"})
            elif path == "/api/hold":
                gate.latch("web button")
            elif path == "/api/park":
                if not gate.request_park():
                    return self.reply(409, {"error": "Latch HOLD before parking"})
            else:
                return self.reply(404, {"error": "not found"})
            self.reply(200, gate.status())

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Policy web controls: http://{host}:{server.server_port}/ (token in {TOKEN_FILE})", flush=True)
    return server

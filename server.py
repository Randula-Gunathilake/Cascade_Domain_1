"""
Junk Jam simulation server.

    python server.py            ->  http://localhost:8000

Serves the Three.js viewer (viz/) and a small JSON API backed by the PyTorch
simulation in sim/.  Standard library only (no Flask needed).

API
  GET  /api/schema                      parameter definitions for the UI
  GET  /api/summary                     dataset overview & compliance findings
  POST /api/environment   {params}      fleet risk, CAM trade-off, ADR list, density
  POST /api/projection    {params}      25-year debris evolution, baseline vs solution
  POST /api/object        {id, params}  orbit, uncertainty cloud, conjunctions
  POST /api/encounter     {id, size, lead_h, miss_m, angle_deg, params}
  GET  /api/launch-options               launch sites and target orbits
  POST /api/launch        {launch:{target, site, ...}, params}  launch window + trajectory + survival
  GET  /api/beam-defaults                default settings of the plasma-beam network
  POST /api/beam          {beam:{stations_total, layers, untracked_multiple, ...}}  start a beam network run
                          over every LEO debris object and dead satellite; returns {status, key, base, progress}
  GET  /api/beam-status?key=...          progress of a running beam job; when done, base = folder of its files
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
VIZ = ROOT / "viz"
sys.path.insert(0, str(ROOT))

from sim.config import SimParams  # noqa: E402
from sim.service import SimService  # noqa: E402

SERVICE: SimService | None = None
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/octet-stream", ".bin")


class Handler(BaseHTTPRequestHandler):
    server_version = "JunkJam/1.0"

    def log_message(self, fmt, *args):
        # args[0] is the request line for normal requests, but an HTTPStatus for errors (e.g. unsupported methods)
        first = str(args[0]) if args else ""
        if "/api/" in first or (args and not isinstance(args[0], str)):
            sys.stderr.write("[http] " + (fmt % args) + "\n")

    # ------------------------------------------------------------------
    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, allow_nan=False).encode("utf-8"))

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n == 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    # ------------------------------------------------------------------
    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/schema":
                return self._json(SERVICE.schema())
            if path == "/api/summary":
                return self._json(SERVICE.get_summary())
            if path == "/api/launch-options":
                return self._json(SERVICE.launch_options())
            if path == "/api/beam-defaults":
                return self._json(SERVICE.beam_defaults())
            if path == "/api/beam-status":
                key = (parse_qs(urlparse(self.path).query).get("key") or [""])[0]
                return self._json(SERVICE.beam_status(key))
            if path == "/api/health":
                return self._json(dict(ok=True))
            return self._static(path)
        except Exception as e:  # pragma: no cover
            traceback.print_exc()
            return self._json(dict(error=str(e)), 500)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._body()
            p = SimParams(body.get("params") or {})
            t = time.time()
            if path == "/api/environment":
                out = SERVICE.environment(p)
            elif path == "/api/projection":
                out = SERVICE.projection(p)
            elif path == "/api/object":
                out = SERVICE.object_info(body.get("id"), p, screen=body.get("screen", True))
            elif path == "/api/encounter":
                out = SERVICE.encounter(body.get("id"), body.get("size", "medium"), p,
                                        float(body.get("lead_h", 24)), float(body.get("miss_m", 120)),
                                        float(body.get("angle_deg", 85)), body.get("tracked"), body.get("shielded"))
            elif path == "/api/launch":
                out = SERVICE.launch(p, body.get("launch") or {})
            elif path == "/api/beam":
                out = SERVICE.beam(body.get("beam") or {})
            else:
                return self._json(dict(error="unknown endpoint"), 404)
            out = dict(out)
            out["_compute_s"] = round(time.time() - t, 3)
            return self._json(out)
        except KeyError as e:
            return self._json(dict(error=f"not found: {e}"), 404)
        except Exception as e:
            traceback.print_exc()
            return self._json(dict(error=str(e)), 500)

    def _static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        target = (VIZ / path.lstrip("/")).resolve()
        if VIZ.resolve() not in target.parents and target != VIZ.resolve():
            return self._send(403, b"forbidden", "text/plain")
        if not target.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        return self._send(200, target.read_bytes(), ctype)


def main():
    global SERVICE
    ap = argparse.ArgumentParser(description="Junk Jam orbital debris simulator")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    SERVICE = SimService()
    SERVICE.export_objects()
    SERVICE.warm_up()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://localhost:{args.port}/"
    print(f"[server] Junk Jam viewer on {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] stopped")


if __name__ == "__main__":
    main()

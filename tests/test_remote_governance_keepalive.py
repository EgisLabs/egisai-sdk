"""The decision client reuses one pooled connection across a think-time gap.

Agent traffic is bursty: a call, a few seconds of model/think time, then
another call. If the pooled HTTP client dropped its connection in that
gap, every decision would pay a fresh TCP+TLS handshake (+1 RTT) — the
exact waste a latency probe against the deployed gateway is meant to
catch. This pins the *client* side of that contract with a real socket:
with the SDK's limits (``keepalive_expiry = 60 s``), two requests
separated by a pause ride a single TCP connection. If the deployed probe
ever shows a new connection, the cause is server/LB side (idle keep-alive
being closed), not the SDK.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from egisai._remote_governance import _HTTP2, _HTTP_LIMITS


class _ConnCountingServer(ThreadingHTTPServer):
    daemon_threads = True
    accepted = 0

    def get_request(self):  # called once per accepted TCP connection
        conn = super().get_request()
        type(self).accepted += 1
        return conn


class _Handler(BaseHTTPRequestHandler):
    # HTTP/1.1 + Content-Length ⇒ the connection stays open for reuse.
    protocol_version = "HTTP/1.1"

    def _reply(self) -> None:
        body = json.dumps({"verdict": "allow"}).encode()
        # Drain the request body so the connection can be reused.
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        self._reply()

    def log_message(self, *_args) -> None:  # silence the test server
        pass


def test_pooled_client_reuses_connection_across_a_gap() -> None:
    _ConnCountingServer.accepted = 0
    server = _ConnCountingServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/v1/sdk/decision"
        # The SDK's exact pool settings — the whole point is to prove the
        # real posture reuses, not a hand-rolled client.
        with httpx.Client(limits=_HTTP_LIMITS, http2=_HTTP2, timeout=5.0) as c:
            local_addrs = []
            for i in range(2):
                if i == 1:
                    # A pause well under keepalive_expiry (60 s) — the
                    # connection must survive an agent's think time.
                    time.sleep(0.5)
                r = c.post(url, json={"n": i})
                assert r.status_code == 200
                stream = r.extensions.get("network_stream")
                sock = stream.get_extra_info("socket") if stream else None
                local_addrs.append(sock.getsockname() if sock else None)
    finally:
        server.shutdown()
        server.server_close()

    # One TCP connection served both requests across the gap.
    assert _ConnCountingServer.accepted == 1, (
        f"expected 1 connection, server accepted {_ConnCountingServer.accepted}"
    )
    # And the client agrees: same local socket address both times.
    assert local_addrs[0] is not None and local_addrs[0] == local_addrs[1]

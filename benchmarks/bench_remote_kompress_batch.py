"""Run PYTHONPATH=. python benchmarks/bench_remote_kompress_batch.py.

A loopback HTTP server serializes requests with 20 ms fixed service overhead.
Models a single occupied serving slot, not ML throughput or WAN latency. Check
every router output against a deterministic reference on fresh inputs.
"""

import json
import os
import statistics
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from headroom.transforms.content_router import ContentRouter, ContentRouterConfig


class Handler(BaseHTTPRequestHandler):
    calls = 0

    def log_message(self, *args):
        pass

    def do_POST(self):
        Handler.calls += 1
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(0.020)

        def compress(content):
            return {"compressed": " ".join(content.split()[:50])}

        if self.path == "/compress_batch":
            result = {"results": [compress(c) for c in body["contents"]]}
        else:
            result = compress(body["content"])
        encoded = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class Tokenizer:
    def count_text(self, text):
        return len(text.split())


def run(port, mode, workers, batch_path, mixed=False):
    with patch.dict(
        os.environ,
        {
            "HEADROOM_KOMPRESS_ENDPOINT": f"http://127.0.0.1:{port}",
            "HEADROOM_KOMPRESS_ENDPOINT_TOKEN": "",
            "HEADROOM_KOMPRESS_ENDPOINT_HEADERS": "",
            "HEADROOM_KOMPRESS_ENDPOINT_PATH": "/compress",
            "HEADROOM_KOMPRESS_ENDPOINT_BATCH_PATH": batch_path,
            "HEADROOM_COMPRESS_WORKERS": str(workers),
            "NO_PROXY": "127.0.0.1",
        },
    ):
        router = ContentRouter(ContentRouterConfig(ccr_inject_marker=False))
        client = router._get_remote_kompress()
        timings = []
        requests = []
        try:
            for trial in range(8):
                nonce = time.monotonic_ns()
                texts = [
                    " ".join(
                        f"example{nonce}item{i}text{j}" for j in range(20 if mixed and i else 200)
                    )
                    for i in range(4)
                ]
                messages = [{"role": "tool", "content": text} for text in texts]
                Handler.calls = 0
                start = time.perf_counter()
                result = router.apply(
                    messages,
                    Tokenizer(),
                    force_kompress=True,
                    min_tokens_to_compress=10,
                    target_ratio=0.25,
                )
                elapsed = time.perf_counter() - start
                assert [m["content"] for m in result.messages] == [
                    " ".join(t.split()[:50]) for t in texts
                ]
                if trial:
                    timings.append(elapsed * 1000)
                    requests.append(Handler.calls)
        finally:
            client.close()
        print(
            f"{mode}: median {statistics.median(timings):.2f} ms, POSTs {requests}, {sum(len(t.split()) for t in texts)} -> {sum(len(t.split()[:50]) for t in texts)} words"
        )


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            run(server.server_port, "sequential", 1, "")
            run(server.server_port, "parallel", 4, "")
            run(server.server_port, "batched", 4, "/compress_batch")
            run(server.server_port, "mixed parallel", 4, "", mixed=True)
            run(server.server_port, "mixed batched", 4, "/compress_batch", mixed=True)
        finally:
            server.shutdown()

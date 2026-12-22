import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
from pydantic import ValidationError

from ferrix_search import FerrixEngine, Settings
from ferrix_search.logging import configure_logging, new_request_id
from ferrix_search.server import make_handler


def test_settings_validation() -> None:
    s = Settings(dim=128, hnsw_m=16, quantization="sq8")
    assert s.dim == 128
    with pytest.raises(ValidationError):
        Settings(dim=0)
    with pytest.raises(ValidationError):
        Settings(bm25_b=1.5)


def test_http_health_stats_and_search() -> None:
    logger = configure_logging("INFO")
    assert len(new_request_id()) == 12

    eng = FerrixEngine.build_bulk(
        doc_ids=["d1", "d2"],
        texts=["rust zero dependency search", "python bindings"],
        vectors_flat=[1.0, 0.0, 0.0, 1.0],
        dim=2,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(eng, logger))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["num_docs"] == 2

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/search",
            data=json.dumps({"query": "rust", "vector": [1.0, 0.0], "top_k": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            assert body["hits"][0]["doc_id"] == "d1"
    finally:
        server.shutdown()
        server.server_close()

"""Minimal zero-extra-dependency HTTP server exposing /health, /stats, and /search."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ferrix_search._core import FerrixEngine
from ferrix_search.config import Settings
from ferrix_search.logging import configure_logging, new_request_id


def make_handler(engine: FerrixEngine, logger: Any) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            logger.info(format % args)

        def do_GET(self) -> None:
            rid = new_request_id()
            if self.path == "/health":
                stats = engine.stats()
                self._send_json(
                    200,
                    {"status": "ok", "request_id": rid, "num_docs": stats["num_docs"]},
                )
            elif self.path == "/stats":
                self._send_json(200, {"request_id": rid, **engine.stats()})
            else:
                self._send_json(404, {"error": "not found", "request_id": rid})

        def do_POST(self) -> None:
            rid = new_request_id()
            if self.path != "/search":
                self._send_json(404, {"error": "not found", "request_id": rid})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                query = str(body.get("query", ""))
                vector = body.get("vector")
                top_k = int(body.get("top_k", 10))
                if vector is not None:
                    hits = engine.search_hybrid(query, [float(x) for x in vector], top_k=top_k)
                else:
                    hits = engine.search_bm25(query, top_k=top_k)
                self._send_json(
                    200,
                    {
                        "request_id": rid,
                        "hits": [{"doc_id": doc_id, "score": score} for doc_id, score in hits],
                    },
                )
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc), "request_id": rid})

    return Handler


def main() -> None:
    settings = Settings()
    logger = configure_logging(settings.log_level)
    engine = FerrixEngine.open(
        path=settings.index_dir,
        dim=settings.dim,
        bm25_k1=settings.bm25_k1,
        bm25_b=settings.bm25_b,
        hnsw_m=settings.hnsw_m,
        ef_construction=settings.hnsw_ef_construction,
        ef_search=settings.hnsw_ef_search,
        quantization=settings.quantization,
        rrf_k=settings.rrf_k,
    )
    server = ThreadingHTTPServer((settings.host, settings.port), make_handler(engine, logger))
    logger.info(f"ferrix-search listening on {settings.host}:{settings.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

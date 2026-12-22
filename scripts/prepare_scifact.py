"""Download BEIR SciFact from HuggingFace parquet mirror and compute fastembed CPU embeddings."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq
from fastembed import TextEmbedding

SCIFACT_FILES = {
    "corpus.parquet": "https://huggingface.co/datasets/BeIR/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "queries.parquet": "https://huggingface.co/datasets/BeIR/scifact/resolve/main/queries/queries-00000-of-00001.parquet",
    "qrels_test.tsv": "https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/main/test.tsv",
}
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DATA_DIR = Path("data/scifact_cache")


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"Downloading {dest.name} ...")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)


def download_scifact(target_dir: Path) -> Path:
    raw_dir = target_dir / "scifact"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SCIFACT_FILES.items():
        download_file(url, raw_dir / name)
    return raw_dir


def load_scifact(
    raw_dir: Path,
) -> tuple[list[str], list[str], list[str], list[str], dict[str, set[str]]]:
    corpus = pq.read_table(raw_dir / "corpus.parquet").to_pylist()
    doc_ids = [str(row["_id"]) for row in corpus]
    doc_texts = [f"{row.get('title', '')} {row.get('text', '')}".strip() for row in corpus]

    queries = pq.read_table(raw_dir / "queries.parquet").to_pylist()
    queries_map = {str(row["_id"]): str(row["text"]) for row in queries}

    qrels: dict[str, set[str]] = {}
    with (raw_dir / "qrels_test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if int(row["score"]) > 0:
                qid = str(row["query-id"])
                qrels.setdefault(qid, set()).add(str(row["corpus-id"]))

    query_ids = sorted(qrels.keys())
    query_texts = [queries_map[qid] for qid in query_ids]
    return doc_ids, doc_texts, query_ids, query_texts, qrels


def main() -> None:
    raw_dir = download_scifact(DATA_DIR)
    doc_ids, doc_texts, query_ids, query_texts, qrels = load_scifact(raw_dir)
    print(f"Loaded SciFact: {len(doc_ids)} docs, {len(query_ids)} test queries.")

    doc_emb_path = DATA_DIR / "doc_emb.npy"
    q_emb_path = DATA_DIR / "query_emb.npy"
    meta_path = DATA_DIR / "meta.json"

    if not doc_emb_path.exists() or not q_emb_path.exists():
        print(f"Computing embeddings with {EMBED_MODEL} (ONNX CPU) ...")
        model = TextEmbedding(model_name=EMBED_MODEL)
        doc_embs = np.asarray(list(model.embed(doc_texts, batch_size=64)), dtype=np.float32)
        q_embs = np.asarray(list(model.embed(query_texts, batch_size=64)), dtype=np.float32)
        doc_embs /= np.maximum(np.linalg.norm(doc_embs, axis=1, keepdims=True), 1e-12)
        q_embs /= np.maximum(np.linalg.norm(q_embs, axis=1, keepdims=True), 1e-12)
        np.save(doc_emb_path, doc_embs)
        np.save(q_emb_path, q_embs)
        meta_path.write_text(
            json.dumps(
                {
                    "dataset": "BEIR SciFact",
                    "model": EMBED_MODEL,
                    "num_docs": len(doc_ids),
                    "num_queries": len(query_ids),
                    "dim": int(doc_embs.shape[1]),
                    "doc_ids": doc_ids,
                    "doc_texts": doc_texts,
                    "query_ids": query_ids,
                    "query_texts": query_texts,
                    "qrels": {k: sorted(v) for k, v in qrels.items()},
                }
            ),
            encoding="utf-8",
        )
        print(f"Saved embeddings: docs={doc_embs.shape}, queries={q_embs.shape}")
    else:
        print("Cached embeddings already present.")


if __name__ == "__main__":
    main()

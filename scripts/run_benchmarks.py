"""Reproducible CPU benchmark suite on BEIR SciFact: ferrix-search vs faiss-cpu & rank_bm25."""

from __future__ import annotations

import gc
import json
import math
import os
import platform
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import matplotlib.pyplot as plt
import numpy as np
import psutil
from rank_bm25 import BM25Okapi

from ferrix_search import FerrixEngine, cpu_has_avx2_fma

DATA_DIR = Path("data/scifact_cache")
EVAL_OUT = Path("eval/results.json")
PLOT_OUT = Path("docs/benchmarks/scifact_pareto.png")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, _, value = line.partition(":")
                if value.strip():
                    return value.strip()
    return platform.processor() or "unknown"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def recall_at_k(ranked_ids: list[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant)
    return hits / len(relevant)


def ndcg_at_k(ranked_ids: list[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for i, doc_id in enumerate(ranked_ids[:k]):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked_ids: list[str], relevant: set[str], k: int = 10) -> float:
    for i, doc_id in enumerate(ranked_ids[:k]):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ann_recall_at_k(approx: list[str], exact: list[str], k: int = 10) -> float:
    return len(set(approx[:k]) & set(exact[:k])) / k


def eval_ir(
    results: list[list[str]],
    query_ids: list[str],
    qrels: dict[str, set[str]],
    k: int = 10,
) -> dict[str, float]:
    recs = [recall_at_k(r, qrels[qid], k) for r, qid in zip(results, query_ids)]
    ndcgs = [ndcg_at_k(r, qrels[qid], k) for r, qid in zip(results, query_ids)]
    mrrs = [mrr_at_k(r, qrels[qid], k) for r, qid in zip(results, query_ids)]
    return {
        "recall@10": round(float(np.mean(recs)), 4),
        "ndcg@10": round(float(np.mean(ndcgs)), 4),
        "mrr@10": round(float(np.mean(mrrs)), 4),
    }


def main() -> None:
    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    doc_embs = np.load(DATA_DIR / "doc_emb.npy").astype(np.float32)
    q_embs = np.load(DATA_DIR / "query_emb.npy").astype(np.float32)
    doc_ids: list[str] = meta["doc_ids"]
    doc_texts: list[str] = meta["doc_texts"]
    query_ids: list[str] = meta["query_ids"]
    query_texts: list[str] = meta["query_texts"]
    qrels: dict[str, set[str]] = {k: set(v) for k, v in meta["qrels"].items()}
    dim = int(doc_embs.shape[1])
    doc_flat = doc_embs.reshape(-1).tolist()
    q_flat = q_embs.reshape(-1).tolist()

    # Apples-to-apples single-thread CPU benchmark against ferrix-search.
    faiss.omp_set_num_threads(1)

    # Exact ground-truth top-10 (FAISS IndexFlatIP)
    flat_idx = faiss.IndexFlatIP(dim)
    flat_idx.add(doc_embs)
    _, gt_indices = flat_idx.search(q_embs, 10)
    gt_doc_ids = [[doc_ids[int(j)] for j in row] for row in gt_indices]
    flat_ir = eval_ir(gt_doc_ids, query_ids, qrels)

    # ---- BM25: rank_bm25 baseline ----
    gc.collect()
    rss_before = rss_mb()
    t0 = time.perf_counter()
    tokenized_docs = [tokenize(t) for t in doc_texts]
    rank_bm25 = BM25Okapi(tokenized_docs, k1=1.2, b=0.75)
    bm25_py_build_ms = (time.perf_counter() - t0) * 1000.0
    bm25_py_rss_delta_mb = max(0.0, rss_mb() - rss_before)

    tokenized_qs = [tokenize(q) for q in query_texts]
    t0 = time.perf_counter()
    rank_bm25_hits: list[list[str]] = []
    for qt in tokenized_qs:
        scores = rank_bm25.get_scores(qt)
        top = np.argpartition(scores, -10)[-10:]
        top = top[np.argsort(-scores[top])]
        rank_bm25_hits.append([doc_ids[int(i)] for i in top])
    bm25_py_elapsed = time.perf_counter() - t0
    bm25_py_qps = len(query_ids) / bm25_py_elapsed
    bm25_py_ir = eval_ir(rank_bm25_hits, query_ids, qrels)

    # ---- Build & persist ferrix F32 and SQ8 ----
    tmp_dir = Path(tempfile.mkdtemp(prefix="ferrix_bench_"))
    ferrix_results: dict[str, Any] = {}
    ef_grid = [16, 32, 64, 128, 256]
    repeats = 5  # smooth timing noise on 300 queries

    for mode in ["f32", "sq8"]:
        gc.collect()
        rss_b = rss_mb()
        t0 = time.perf_counter()
        eng = FerrixEngine.build_bulk(
            doc_ids=doc_ids,
            texts=doc_texts,
            vectors_flat=doc_flat,
            dim=dim,
            bm25_k1=1.2,
            bm25_b=0.75,
            hnsw_m=16,
            ef_construction=200,
            ef_search=64,
            seed=42,
            quantization=mode,
        )
        build_ms = (time.perf_counter() - t0) * 1000.0
        rss_delta = max(0.0, rss_mb() - rss_b)
        seg_path = tmp_dir / f"scifact_{mode}.frxs"
        seg_bytes = eng.save_segment(str(seg_path))
        stats = eng.stats()
        del eng
        gc.collect()

        # Cold-start mmap load timing (median of 5 loads)
        cold_loads = []
        for _ in range(5):
            t0 = time.perf_counter()
            loaded = FerrixEngine.load_segment(str(seg_path))
            cold_loads.append((time.perf_counter() - t0) * 1000.0)
            if _ < 4:
                del loaded
        cold_load_ms = float(np.median(cold_loads))

        # BM25 timing (once, using f32 run stats)
        bm25_ferrix_ir: dict[str, float] = {}
        bm25_ferrix_qps = 0.0
        if mode == "f32":
            _ = loaded.search_bm25_batch(query_texts[:10], top_k=10)
            t0 = time.perf_counter()
            for _ in range(repeats):
                bh = loaded.search_bm25_batch(query_texts, top_k=10)
            elapsed = (time.perf_counter() - t0) / repeats
            bm25_ferrix_qps = len(query_ids) / elapsed
            bm25_ferrix_ir = eval_ir([[d for d, _ in row] for row in bh], query_ids, qrels)

        # HNSW Pareto curve vs FAISS Flat ground truth
        curve = []
        for ef in ef_grid:
            _ = loaded.search_vector_batch(q_flat[: dim * 10], dim=dim, top_k=10, ef_search=ef)
            t0 = time.perf_counter()
            for _ in range(repeats):
                vh = loaded.search_vector_batch(q_flat, dim=dim, top_k=10, ef_search=ef)
            elapsed = (time.perf_counter() - t0) / repeats
            qps = len(query_ids) / elapsed
            ranked = [[d for d, _ in row] for row in vh]
            ann_rec = float(
                np.mean([ann_recall_at_k(r, g, 10) for r, g in zip(ranked, gt_doc_ids)])
            )
            ir_m = eval_ir(ranked, query_ids, qrels)
            curve.append(
                {
                    "ef_search": ef,
                    "ann_recall@10": round(ann_rec, 4),
                    "qps": round(qps, 1),
                    **ir_m,
                }
            )

        # Hybrid (BM25 + HNSW RRF) at ef_search=128
        hybrid_ranked = [
            [
                d
                for d, _ in loaded.search_hybrid(
                    qt, qv.tolist(), top_k=10, ef_search=128, rrf_k=60.0
                )
            ]
            for qt, qv in zip(query_texts, q_embs)
        ]
        hybrid_ir = eval_ir(hybrid_ranked, query_ids, qrels)

        ferrix_results[mode] = {
            "build_time_ms": round(build_ms, 1),
            "peak_rss_delta_mb": round(rss_delta, 2),
            "cold_load_ms": round(cold_load_ms, 2),
            "segment_mb": round(seg_bytes / (1024.0 * 1024.0), 2),
            "compressed_posting_bytes": stats["compressed_posting_bytes"],
            "raw_posting_bytes_est": stats["raw_posting_bytes_est"],
            "compression_ratio": round(
                stats["raw_posting_bytes_est"] / max(1, stats["compressed_posting_bytes"]), 2
            ),
            "hnsw_curve": curve,
            "hybrid_ef128": hybrid_ir,
        }
        if mode == "f32":
            ferrix_results["bm25"] = {
                "qps": round(bm25_ferrix_qps, 1),
                **bm25_ferrix_ir,
            }
        del loaded

    # ---- FAISS HNSW baseline ----
    gc.collect()
    rss_b = rss_mb()
    t0 = time.perf_counter()
    faiss_hnsw = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
    faiss_hnsw.hnsw.efConstruction = 200
    faiss_hnsw.add(doc_embs)
    faiss_build_ms = (time.perf_counter() - t0) * 1000.0
    faiss_rss_delta = max(0.0, rss_mb() - rss_b)
    faiss_path = tmp_dir / "faiss_hnsw.index"
    faiss.write_index(faiss_hnsw, str(faiss_path))
    faiss_bytes = faiss_path.stat().st_size

    faiss_cold_loads = []
    for _ in range(5):
        t0 = time.perf_counter()
        fi = faiss.read_index(str(faiss_path))
        faiss_cold_loads.append((time.perf_counter() - t0) * 1000.0)
    faiss_cold_load_ms = float(np.median(faiss_cold_loads))

    faiss_curve = []
    for ef in ef_grid:
        fi.hnsw.efSearch = ef
        _, _ = fi.search(q_embs[:10], 10)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _, idxs = fi.search(q_embs, 10)
        elapsed = (time.perf_counter() - t0) / repeats
        qps = len(query_ids) / elapsed
        ranked = [[doc_ids[int(j)] for j in row] for row in idxs]
        ann_rec = float(np.mean([ann_recall_at_k(r, g, 10) for r, g in zip(ranked, gt_doc_ids)]))
        ir_m = eval_ir(ranked, query_ids, qrels)
        faiss_curve.append(
            {
                "ef_search": ef,
                "ann_recall@10": round(ann_rec, 4),
                "qps": round(qps, 1),
                **ir_m,
            }
        )

    # Save JSON
    payload: dict[str, Any] = {
        "meta": {
            "dataset": meta["dataset"],
            "model": meta["model"],
            "num_docs": meta["num_docs"],
            "num_queries": meta["num_queries"],
            "dim": dim,
            "seed": 42,
            "git_commit": git_commit(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "os": platform.platform(),
            "cpu": cpu_model(),
            "ram_gb": round(psutil.virtual_memory().total / (1024.0**3), 1),
            "avx2_fma": cpu_has_avx2_fma(),
            "faiss_threads": 1,
            "repeats": repeats,
        },
        "ground_truth_flat_ip": flat_ir,
        "bm25": {
            "rank_bm25": {
                "build_time_ms": round(bm25_py_build_ms, 1),
                "peak_rss_delta_mb": round(bm25_py_rss_delta_mb, 2),
                "qps": round(bm25_py_qps, 1),
                **bm25_py_ir,
            },
            "ferrix_vbyte": ferrix_results["bm25"],
        },
        "vector": {
            "faiss_hnsw_flat": {
                "build_time_ms": round(faiss_build_ms, 1),
                "peak_rss_delta_mb": round(faiss_rss_delta, 2),
                "cold_load_ms": round(faiss_cold_load_ms, 2),
                "index_mb": round(faiss_bytes / (1024.0 * 1024.0), 2),
                "curve": faiss_curve,
            },
            "ferrix_hnsw_f32": {
                k: v for k, v in ferrix_results["f32"].items() if k != "hybrid_ef128"
            },
            "ferrix_hnsw_sq8": {
                k: v for k, v in ferrix_results["sq8"].items() if k != "hybrid_ef128"
            },
        },
        "hybrid_rrf_ef128": {
            "ferrix_f32": ferrix_results["f32"]["hybrid_ef128"],
            "ferrix_sq8": ferrix_results["sq8"]["hybrid_ef128"],
        },
    }

    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Render Pareto plot
    PLOT_OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for label, curve, marker in [
        ("FAISS IndexHNSWFlat (C++)", faiss_curve, "s"),
        ("ferrix HNSW f32 (Rust AVX2)", ferrix_results["f32"]["hnsw_curve"], "o"),
        ("ferrix HNSW SQ8 (Rust AVX2)", ferrix_results["sq8"]["hnsw_curve"], "^"),
    ]:
        xs = [p["ann_recall@10"] for p in curve]
        ys = [p["qps"] for p in curve]
        plt.plot(xs, ys, marker=marker, linewidth=2, label=label)
        for p in curve:
            plt.annotate(
                f"ef={p['ef_search']}",
                (p["ann_recall@10"], p["qps"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
            )

    plt.yscale("log")
    plt.xlabel("ANN Recall@10 (vs FAISS IndexFlatIP)")
    plt.ylabel("Queries / sec (log scale, single-thread CPU)")
    plt.title("BEIR SciFact (5,183 docs, 384d): Recall@10 vs QPS Pareto Curve")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=150)
    plt.close()

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
